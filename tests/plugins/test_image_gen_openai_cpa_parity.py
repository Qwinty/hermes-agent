"""CPA image requests through the configured OpenAI provider and real SDK."""

from __future__ import annotations

import base64
import json
from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest

import hermes_yaml as yaml
from plugins.image_gen.openai import OpenAIImageGenProvider


PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c4"
    "890000000d49444154789c6300010000000500010d0a2db40000000049454e44ae426082"
)
PNG_B64 = base64.b64encode(PNG).decode()
DATA_URL = f"data:image/png;base64,{PNG_B64}"
CPA_URL = "https://cpa.example/v1"
PROMPT = "Paint a blue square"


@pytest.fixture
def cpa(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TEST_CPA_API_KEY", "cpa-test-key")
    monkeypatch.delenv("OPENAI_IMAGE_MODEL", raising=False)

    @contextmanager
    def connect(handler, **settings):
        config = {
            "providers": {"cliproxyapi": {"base_url": CPA_URL, "key_env": "TEST_CPA_API_KEY"}},
            "image_gen": {
                "provider": "openai",
                "model": "gpt-image-2-medium",
                "openai": {"provider": "cliproxyapi", "max_reference_images": 16, **settings},
            },
        }
        (tmp_path / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            monkeypatch.setattr("agent.process_bootstrap.build_keepalive_http_client", lambda _: client)
            provider = OpenAIImageGenProvider()
            assert provider.is_available()
            yield provider

    return connect


@pytest.mark.parametrize("response_format", [None, "b64_json", "url"])
def test_cpa_generation(cpa, monkeypatch, tmp_path, response_format):
    response_url = "https://images.example/generated.png"
    saved = tmp_path / "download.png"

    def save_url(url, *, prefix):
        assert url == response_url
        saved.write_bytes(PNG)
        return saved

    monkeypatch.setattr("plugins.image_gen._common.save_url_image", save_url)
    requests = []

    def respond(request):
        requests.append(request)
        item = {"url": response_url} if response_format == "url" else {"b64_json": PNG_B64}
        return httpx.Response(200, json={"data": [item]})

    settings = {}
    if response_format:
        settings = {"response_format": response_format, "size": "1024x1024", "output_format": "png",
                    "background": "opaque", "moderation": "auto", "input_fidelity": "high",
                    "aspect_ratio": "1:1", "resolution": "1k", "output_compression": 90, "partial_images": 1}
    with cpa(respond, **settings) as provider:
        result = provider.generate(PROMPT, aspect_ratio="landscape")
    request, = requests
    assert str(request.url) == f"{CPA_URL}/images/generations"
    assert request.headers["authorization"] == "Bearer cpa-test-key"
    expected = {"model": "gpt-image-2", "prompt": PROMPT, "quality": "medium", "size": "1536x1024", "n": 1}
    expected.update(settings)
    assert json.loads(request.content) == expected
    assert result["success"] and result["model"] == "gpt-image-2-medium"
    assert Path(result["image"]).read_bytes() == PNG


@pytest.mark.parametrize(("mixed", "limit"), [(False, 16), (True, 16), (False, 2)],
                         ids=["multipart", "mixed-json", "configured-limit"])
def test_cpa_edits_respect_reference_limit(cpa, tmp_path, monkeypatch, mixed, limit):
    refs = []
    for index in range(17):
        image = tmp_path / f"reference-{index}.png"
        image.write_bytes(PNG)
        refs.append(str(image))
    remote = "https://93.184.216.34/reference.png"
    if mixed:
        refs[1] = remote

    def download(request):
        assert str(request.url) == remote
        return httpx.Response(200, content=PNG)

    remote_transport = httpx.MockTransport(download)
    monkeypatch.setattr("utils.url_safety.create_ssrf_safe_client",
                        lambda **_: httpx.Client(transport=remote_transport))
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(200, json={"data": [{"b64_json": PNG_B64}]})

    with cpa(respond, max_reference_images=limit) as provider:
        assert provider.capabilities()["max_reference_images"] == limit
        result = provider.generate(PROMPT, aspect_ratio="square", image_url=refs[0], reference_image_urls=refs[1:])
    request, = requests
    assert str(request.url) == f"{CPA_URL}/images/edits"
    assert request.headers["authorization"] == "Bearer cpa-test-key"
    if mixed:
        assert request.headers["content-type"] == "application/json"
        assert json.loads(request.content) == {
            "model": "gpt-image-2", "prompt": PROMPT, "quality": "medium", "size": "1024x1024", "n": 1,
            "images": [{"image_url": ref} for ref in [DATA_URL] * limit],
        }
    else:
        body = request.content
        assert request.headers["content-type"].startswith("multipart/form-data;")
        assert body.count(b'name="image[]"') == limit
        assert b'filename="reference-0.png"' in body
        assert f'filename="reference-{limit - 1}.png"'.encode() in body
        assert f'filename="reference-{limit}.png"'.encode() not in body
        assert b'name="model"\r\n\r\ngpt-image-2\r\n' in body
        assert b'name="quality"\r\n\r\nmedium\r\n' in body
    assert result["success"] and result["model"] == "gpt-image-2-medium"
    assert Path(result["image"]).read_bytes() == PNG
