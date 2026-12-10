"""Deepgram STT through real bundled discovery, YAML configuration, and HTTP preparation."""

import json
from urllib.parse import parse_qs, urlsplit

import pytest
import requests
import yaml

from speech.transcription.transcriber import transcribe_audio


@pytest.fixture
def deepgram_config(monkeypatch, tmp_path):
    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    (home / "config.yaml").write_text(yaml.safe_dump({
        "stt": {
            "enabled": True,
            "provider": "deepgram",
            "deepgram": {
                "model": "nova-3", "language": "ru", "smart_format": True,
                "paragraphs": True, "utterances": True, "numerals": True,
            },
        },
    }))
    return home


@pytest.mark.parametrize(("extension", "mime", "paragraphs", "utterances", "expected"), [
    ("ogg", "audio/ogg", " First.\n\nSecond. ", ["Utterance."], "First.\n\nSecond."),
    ("mp3", "audio/mpeg", " ", [" First. ", " ", "Second."], "First.\nSecond."),
    ("wav", "audio/wav", None, [], "Channel transcript."),
])
def test_configured_deepgram_upload(
    deepgram_config, monkeypatch, tmp_path, extension, mime, paragraphs, utterances, expected,
):
    if extension == "ogg":
        (deepgram_config / ".env").write_text("DEEPGRAM_API_KEY=mock-deepgram-key\n")
    else:
        monkeypatch.setenv("DEEPGRAM_API_KEY", "mock-deepgram-key")

    params = {
        "model": ["nova-3"], "language": ["ru"], "smart_format": ["true"],
        "paragraphs": ["true"], "utterances": ["true"], "numerals": ["true"],
    }
    if extension == "mp3":
        config_path = deepgram_config / "config.yaml"
        config = yaml.safe_load(config_path.read_text())
        config["stt"]["deepgram"].update(
            model="nova-2", language="en", smart_format=False, paragraphs=False,
            utterances="on", numerals="false", punctuate=True,
        )
        config_path.write_text(yaml.safe_dump(config))
        params.update(model=["nova-2"], language=["en"], smart_format=["false"],
                      paragraphs=["false"], numerals=["false"], punctuate=["true"])

    audio = tmp_path / f"note.{extension}"
    audio.write_bytes(b"sample audio")
    alternative = {"transcript": "Channel transcript."}
    if paragraphs is not None:
        alternative["paragraphs"] = {"transcript": paragraphs}

    def send(session, request, **kwargs):
        url = urlsplit(request.url)
        assert f"{url.scheme}://{url.netloc}{url.path}" == "https://api.deepgram.com/v1/listen"
        assert request.method == "POST"
        assert parse_qs(url.query) == params
        assert request.headers["Authorization"] == "Token mock-deepgram-key"
        assert request.headers["Content-Type"] == mime
        assert request.body.read() == b"sample audio"
        assert kwargs["timeout"] == 120
        return _response(200, {
            "results": {
                "channels": [{"alternatives": [alternative]}],
                "utterances": [{"transcript": text} for text in utterances],
            },
        })

    monkeypatch.setattr(requests.Session, "send", send)
    assert transcribe_audio(str(audio)) == {
        "success": True, "provider": "deepgram", "transcript": expected,
    }


@pytest.mark.parametrize(("status", "body", "error"), [
    (None, None, "DEEPGRAM_API_KEY"),
    (401, {"err_msg": "Unauthorized"}, "HTTP 401"),
    (200, {"results": {"channels": []}}, "empty transcript"),
    (200, None, "invalid response"),
    ("timeout", None, "timed out"),
])
def test_deepgram_errors(deepgram_config, monkeypatch, tmp_path, status, body, error):
    if status is not None:
        monkeypatch.setenv("DEEPGRAM_API_KEY", "mock-deepgram-key")
    audio = tmp_path / "note.ogg"
    audio.write_bytes(b"sample audio")

    def send(session, request, **kwargs):
        assert status is not None, "Missing credentials must stop the request"
        if status == "timeout":
            raise requests.Timeout("mock timeout")
        return _response(status, body)

    monkeypatch.setattr(requests.Session, "send", send)
    result = transcribe_audio(str(audio))
    assert result["success"] is False
    assert result["provider"] == "deepgram"
    assert result["transcript"] == ""
    assert error in result["error"]


def _response(status, body):
    response = requests.Response()
    response.status_code = status
    response._content = json.dumps(body).encode() if body is not None else b"invalid JSON"
    return response
