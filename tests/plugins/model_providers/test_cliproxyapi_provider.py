"""CPA chat and Responses payload contracts through the transport builders."""

import pytest

from agent.transports.chat_completions import ChatCompletionsTransport
from agent.transports.codex import ResponsesApiTransport
from hermes_constants import parse_reasoning_effort
from providers import get_provider_profile


@pytest.mark.parametrize(("model", "effort", "expected"), [
    ("gpt-6.2-sol", "max", "xhigh"),
    ("neko-opus-5.5", "max", "max"),
    ("claude-sonnet-5-5", "none", "none"),
    ("claude-haiku-5-5", "high", None),
    ("claude-haiku-5-5", "none", None),
    ("gemini-4-neon", "xhigh", None),
    ("deepseek-v4-pro", "xhigh", "high"),
    ("grok-4.7", "xhigh", "high"),
    ("grok-4.20-multi-agent", "max", "xhigh"),
    ("qwen3.8-max-preview", "none", "none"),
    ("kimi-k3", "low", "max"),
    ("kimi-k2.7-code", "max", "high"),
    ("glm-5.2-high", "max", "high"),
])
def test_chat_wire_reasoning_effort(model, effort, expected):
    profile = get_provider_profile("cliproxyapi")
    assert profile is not None
    kwargs = ChatCompletionsTransport().build_kwargs(
        model, [{"role": "user", "content": "hi"}], provider_profile=profile,
        reasoning_config=parse_reasoning_effort(effort), base_url="http://127.0.0.1:8317/v1",
        session_id="test-session",
    )

    assert kwargs.get("reasoning_effort") == expected
    assert "reasoning" not in (kwargs.get("extra_body") or {})
    if model.startswith("grok-"):
        assert kwargs["extra_body"]["prompt_cache_key"] == "test-session"
        assert kwargs["extra_headers"] == {"X-Session-ID": "test-session", "x-grok-conv-id": "test-session"}


def test_codex_wire_clamps_cpa_effort():
    kwargs = ResponsesApiTransport().build_kwargs(
        "gpt-6.2-sol", [{"role": "user", "content": "hi"}], provider="cliproxyapi",
        reasoning_config=parse_reasoning_effort("max"), base_url="http://127.0.0.1:8317/v1",
    )

    assert kwargs["reasoning"]["effort"] == "xhigh"
