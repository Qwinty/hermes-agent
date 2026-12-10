"""Deepgram prerecorded speech-to-text backend."""

from __future__ import annotations

import mimetypes
from pathlib import Path
from typing import Any

import requests

from agent.transcription_provider import TranscriptionProvider
from hermes_cli.config import cfg_get, get_env_value, load_config_readonly

_DEFAULT_BASE_URL = "https://api.deepgram.com/v1"
_DEFAULT_MODEL = "nova-3"
_DEFAULT_FLAGS = ("smart_format", "paragraphs", "utterances", "numerals")
_OPTIONAL_FLAGS = ("dictation", "diarize", "detect_language", "punctuate")
_AUDIO_TYPES = {".ogg": "audio/ogg", ".wav": "audio/wav"}


def _query_flag(value: Any, default: bool) -> str:
    if value is None:
        value = default
    if isinstance(value, str):
        value = value.strip().lower() in {"1", "true", "yes", "on"}
    return "true" if value else "false"


def _extract_transcript(body: dict[str, Any]) -> str:
    results = body.get("results") or {}
    channels = results.get("channels") or []
    channel = channels[0] if channels else {}
    alternatives = channel.get("alternatives") or []
    alternative = alternatives[0] if alternatives else {}

    paragraphs = (alternative.get("paragraphs") or {}).get("transcript") or ""
    if paragraphs.strip():
        return paragraphs.strip()

    utterances = (
        (utterance.get("transcript") or "").strip()
        for utterance in results.get("utterances") or []
    )
    return "\n".join(filter(None, utterances)) or (alternative.get("transcript") or "").strip()


def _failure(error: str) -> dict[str, Any]:
    return {"success": False, "transcript": "", "provider": "deepgram", "error": error}


class DeepgramProvider(TranscriptionProvider):
    name = "deepgram"
    display_name = "Deepgram Nova"

    def get_setup_schema(self) -> dict[str, Any]:
        return {
            "name": self.display_name,
            "badge": "paid",
            "tag": "Prerecorded speech-to-text",
            "env_vars": [{
                "key": "DEEPGRAM_API_KEY",
                "prompt": "Deepgram API key",
                "url": "https://console.deepgram.com/",
            }],
        }

    def list_models(self) -> list[dict[str, Any]]:
        return [{"id": _DEFAULT_MODEL, "display": "Nova-3"}, {"id": "nova-2", "display": "Nova-2"}]

    def transcribe(
        self, file_path: str, *, model: str | None = None, language: str | None = None, **extra: Any,
    ) -> dict[str, Any]:
        # Resolve the key per call so the error can name the missing setting in the active profile.
        api_key = (get_env_value("DEEPGRAM_API_KEY") or "").strip()
        if not api_key:
            return _failure("DEEPGRAM_API_KEY not set")

        config = cfg_get(load_config_readonly(), "stt", self.name)
        config = config if isinstance(config, dict) else {}
        base_url = str(config.get("base_url") or _DEFAULT_BASE_URL).strip().rstrip("/")
        params = {"model": model or config.get("model") or _DEFAULT_MODEL}
        if language := language or config.get("language"):
            params["language"] = language
        params.update({flag: _query_flag(config.get(flag), True) for flag in _DEFAULT_FLAGS})
        params.update({flag: _query_flag(config[flag], False) for flag in _OPTIONAL_FLAGS if flag in config})

        audio_path = Path(file_path)
        content_type = (_AUDIO_TYPES.get(audio_path.suffix.lower())
                        or mimetypes.guess_type(file_path)[0] or "application/octet-stream")
        try:
            with audio_path.open("rb") as audio_file:
                response = requests.post(
                    f"{base_url}/listen",
                    headers={"Authorization": f"Token {api_key}", "Content-Type": content_type},
                    params=params,
                    data=audio_file,
                    timeout=120,
                )
        except requests.Timeout:
            return _failure("Deepgram STT request timed out")
        except requests.RequestException:
            return _failure("Deepgram STT request failed")
        except OSError:
            return _failure("Deepgram STT could not read the audio file")

        if response.status_code != 200:
            return _failure(f"Deepgram STT API error (HTTP {response.status_code})")
        try:
            transcript = _extract_transcript(response.json())
        except (AttributeError, KeyError, TypeError, ValueError):
            return _failure("Deepgram STT returned an invalid response")
        if not transcript:
            return _failure("Deepgram STT returned an empty transcript")
        return {"success": True, "transcript": transcript, "provider": self.name}


def register(ctx) -> None:
    ctx.register_transcription_provider(DeepgramProvider())
