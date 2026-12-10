"""CLIProxyAPI reasoning and cache affinity for a user-configured relay."""

from __future__ import annotations

import re
from typing import Any

from providers import register_provider
from providers.base import ProviderProfile


_GPT_PREFIXES = ("gpt-", "chatgpt-", "codex-", "o1", "o3", "o4", "openai/")
_CLAUDE_FAMILIES = {"claude", "sonnet", "opus", "fable", "haiku", "mythos"}
_GROK_EFFORT_PREFIXES = ("grok-3-mini", "grok-4.3", "grok-4.5", "grok-4.6", "grok-4.7")
_STANDARD_EFFORTS = ("low", "medium", "high")
_CODEX_EFFORTS = (*_STANDARD_EFFORTS, "xhigh")
_CLAUDE_EFFORTS = (*_CODEX_EFFORTS, "max")
_QWEN_MAX_PREFIXES = ("qwen3.7-max", "qwen3-7-max", "qwen3.7max", "qwen3.8-max")
_GLM_52_ALIASES = ("glm-5.2", "glm-5-2", "glm-5p2")


def _claude_segments(model: str) -> set[str]:
    return set(re.split(r"[/:\s._()\[\]-]+", model))


def _until_high(effort: str) -> str | None:
    mapped = "high" if effort in {"xhigh", "max"} else effort
    return mapped if mapped in _STANDARD_EFFORTS else None


def _chat_effort(model: str, effort: str) -> str | None:
    slug = model.rsplit("/", 1)[-1]
    claude = _claude_segments(model) & _CLAUDE_FAMILIES
    if "haiku" in claude:
        return None
    if claude or slug.startswith(_QWEN_MAX_PREFIXES):
        return effort if effort in (*_CLAUDE_EFFORTS, "none") else None
    if model.startswith(_GPT_PREFIXES):
        mapped = "xhigh" if effort == "max" else effort
        return mapped if mapped in _CODEX_EFFORTS else None
    if slug.startswith("grok-4.20-multi-agent"):
        mapped = "xhigh" if effort == "max" else effort
        return mapped if mapped in _CODEX_EFFORTS else None
    if slug.startswith((*_GROK_EFFORT_PREFIXES, "kimi-k2", "deepseek-v4")):
        return _until_high(effort)
    if not effort or effort == "none":
        return None
    if slug.startswith("kimi-k3"):
        return "max"
    if any(alias in slug for alias in _GLM_52_ALIASES):
        if slug in {"glm-5.2(max)", "glm-5.2-max"}:
            return "max"
        if slug in {"glm-5.2(high)", "glm-5.2-high"}:
            return "high"
        return "max" if effort in {"xhigh", "max"} else "high"
    # Chat-wire Gemini uses the proxy's default thinking configuration.
    return None


class CLIProxyAPIProfile(ProviderProfile):
    def supported_reasoning_efforts(self, model: str | None) -> tuple[str, ...] | None:
        model_id = (model or "").strip().lower()
        if "haiku" in _claude_segments(model_id):
            return ()
        if model_id.startswith(_GPT_PREFIXES):
            return _CODEX_EFFORTS
        return None

    def build_api_kwargs_extras(
        self, *, reasoning_config: dict | None = None, model: str | None = None,
        session_id: str | None = None, **context: Any,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        extra_body: dict[str, Any] = {}
        top_level: dict[str, Any] = {}
        model_id = (model or "").strip().lower()

        sid = (session_id or "").strip()
        if sid and model_id.rsplit("/", 1)[-1].startswith("grok-"):
            top_level["extra_headers"] = {"X-Session-ID": sid, "x-grok-conv-id": sid}
            extra_body["prompt_cache_key"] = sid

        if reasoning_config:
            effort = str(reasoning_config.get("effort") or "").strip().lower()
            if reasoning_config.get("enabled") is False:
                effort = "none"
            if mapped := _chat_effort(model_id, "low" if effort == "minimal" else effort):
                top_level["reasoning_effort"] = mapped
        return extra_body, top_level


register_provider(CLIProxyAPIProfile(
    name="cliproxyapi",
    aliases=("cli-proxy-api", "cli_proxy_api", "cliproxy", "cpa"),
    display_name="CLIProxyAPI",
    description="Local relay for CLI subscription providers",
    env_vars=(),
    base_url="",
))
