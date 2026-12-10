"""Model-specific wires on one configured endpoint."""

import json
from types import SimpleNamespace

import pytest
import yaml
from openai import OpenAI

from agent.auxiliary_client import AnthropicAuxiliaryClient, CodexAuxiliaryClient, resolve_provider_client
from agent.model_metadata import get_model_context_length
from hermes_cli import runtime_provider as rp
from hermes_cli.cli_agent_setup_mixin import CLIAgentSetupMixin
from hermes_cli.config import get_compatible_custom_providers
from hermes_cli.model_switch import switch_model
from hermes_cli.runtime_provider_custom import named_custom_auxiliary_transport


CPA_URL = "http://127.0.0.1:8317/v1"


@pytest.fixture
def cpa_config(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    config = {
        "model": {"provider": "cliproxyapi", "default": "gpt-6.2-sol"},
        "providers": {"cliproxyapi": {
            "base_url": CPA_URL,
            "api_key": "test-key",
            "transport": "openai_chat",
            "default_model": "gemini-4-neon",
            "models": {
                "gpt-6.2-sol": {"transport": "codex_responses", "context_length": 900_000},
                "gpt-6.1-terra": {"transport": "codex_responses"},
                "claude-opus-5-5": {"transport": "anthropic_messages", "supports_vision": True},
                "claude-sonnet-5-5": {"transport": "anthropic_messages"},
                "gemini-4-neon": {"supports_vision": True},
                "gemini-4-argon": {},
            },
        }},
    }
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    return config


@pytest.mark.parametrize(("model", "mode"), [
    ("claude-opus-5-5", "anthropic_messages"),
    ("gpt-6.2-sol", "codex_responses"),
    ("gemini-4-neon", "chat_completions"),
])
def test_named_route_selects_transport(cpa_config, model, mode):
    runtime = rp.resolve_runtime_provider(requested="cliproxyapi", target_model=model)

    assert runtime["api_mode"] == mode
    assert runtime["provider"] == "cliproxyapi"
    assert runtime["model"] == model
    assert runtime["base_url"] == CPA_URL


def test_default_route_uses_main_model_and_its_context(cpa_config):
    runtime = rp.resolve_runtime_provider()

    assert (runtime["model"], runtime["api_mode"]) == ("gpt-6.2-sol", "codex_responses")
    assert get_model_context_length(
        runtime["model"], base_url=runtime["base_url"], provider=runtime["provider"],
    ) == 900_000


def test_pooled_named_route_uses_model_wire_and_capabilities(cpa_config, tmp_path):
    del cpa_config["providers"]["cliproxyapi"]["api_key"]
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cpa_config), encoding="utf-8")
    (tmp_path / "auth.json").write_text(json.dumps({
        "version": 1,
        "providers": {},
        "credential_pool": {"cliproxyapi": [{
            "id": "proxy", "label": "proxy", "auth_type": "api_key", "priority": 0,
            "source": "manual", "access_token": "pooled-test-key",
        }]},
    }), encoding="utf-8")

    runtime = rp.resolve_runtime_provider(requested="cliproxyapi", target_model="claude-opus-5-5")

    assert runtime["credential_pool"].has_credentials()
    assert runtime["api_key"] == "pooled-test-key"
    assert runtime["provider"] == "cliproxyapi"
    assert runtime["api_mode"] == "anthropic_messages"
    assert runtime["capabilities"]["supports_vision"] is True


def test_same_provider_switch_uses_each_models_wire(cpa_config, monkeypatch):
    monkeypatch.setattr("hermes_cli.models.fetch_api_models", lambda *args, **kwargs: None)
    model = "gpt-6.1-terra"
    for target, mode in [
        ("claude-sonnet-5-5", "anthropic_messages"),
        ("gemini-4-argon", "chat_completions"),
        ("gpt-6.1-terra", "codex_responses"),
    ]:
        result = switch_model(
            target, "cliproxyapi", model, current_base_url=CPA_URL, current_api_key="test-key",
            user_providers=cpa_config["providers"], custom_providers=get_compatible_custom_providers(cpa_config),
        )
        assert result.success, result.error_message
        assert (result.new_model, result.api_mode, result.base_url) == (target, mode, CPA_URL)
        model = result.new_model


def test_cli_refresh_resolves_wire_for_current_model(cpa_config):
    shell = SimpleNamespace(
        model="claude-sonnet-5-5", requested_provider="cliproxyapi", provider="cliproxyapi",
        api_mode="codex_responses", api_key="test-key", base_url=CPA_URL, acp_command=None, acp_args=[],
        agent=None, _explicit_api_key=None, _explicit_base_url=None, _normalize_model_for_provider=lambda _: False,
    )

    assert CLIAgentSetupMixin._ensure_runtime_credentials(shell)
    assert shell.api_mode == "anthropic_messages"


@pytest.mark.parametrize(("model", "client_type"), [
    ("claude-opus-5-5", AnthropicAuxiliaryClient),
    ("gpt-6.2-sol", CodexAuxiliaryClient),
    ("gemini-4-neon", OpenAI),
])
def test_named_auxiliary_route_builds_model_client(cpa_config, model, client_type):
    client, resolved = resolve_provider_client("cliproxyapi", model)

    assert isinstance(client, client_type)
    assert resolved == model


def test_explicit_chat_model_overrides_messages_default_for_any_named_provider(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("""
providers:
  hybrid:
    base_url: http://127.0.0.1:8000/v1
    transport: anthropic_messages
    default_model: primary
    models:
      chat:
        transport: openai_chat
""", encoding="utf-8")

    assert rp.resolve_runtime_provider(requested="hybrid")["api_mode"] == "anthropic_messages"
    assert rp.resolve_runtime_provider(requested="hybrid", target_model="chat")["api_mode"] == "chat_completions"


def test_auxiliary_auto_rederives_the_fast_models_wire(cpa_config, monkeypatch):
    # The catalog and the task's fast-mode preference pick a different model on the same relay.
    monkeypatch.setattr("agent.auxiliary_client._task_prefers_fast_model", lambda task: task == "title")
    monkeypatch.setattr(
        "agent.auxiliary_client._get_aux_model_for_provider",
        lambda provider, *, prefer_fast: "gemini-4-neon" if prefer_fast else None,
    )
    runtime = rp.resolve_runtime_provider(target_model="gpt-6.2-sol")
    assert runtime["api_mode"] == "codex_responses"

    client, model = resolve_provider_client("auto", main_runtime=runtime, task="title")

    assert model == "gemini-4-neon"
    assert isinstance(client, OpenAI)


def test_auxiliary_explicit_endpoint_keeps_its_transport(cpa_config):
    client, resolved = resolve_provider_client(
        "cliproxyapi", "gpt-6.2-sol", explicit_base_url="http://127.0.0.1:9999/v1",
        explicit_api_key="alternative-test-key", api_mode="chat_completions",
    )

    assert isinstance(client, OpenAI)
    assert str(client.base_url).rstrip("/") == "http://127.0.0.1:9999/v1"
    assert resolved == "gpt-6.2-sol"


def test_named_responses_route_can_return_the_raw_client(cpa_config):
    client, model = resolve_provider_client("cliproxyapi", "gpt-6.2-sol", raw_codex=True)

    assert model == "gpt-6.2-sol"
    assert isinstance(client, OpenAI)
    assert callable(client.responses.stream)


@pytest.mark.parametrize("raw_codex", [False, True])
def test_named_auxiliary_transport_respects_raw_codex(raw_codex):
    mode, endpoint, adapt_client = named_custom_auxiliary_transport(
        {"base_url": CPA_URL, "models": {"gpt-6.2-sol": {"transport": "codex_responses"}}},
        "cliproxyapi", "gpt-6.2-sol", CPA_URL, requested_mode=None, actual=False, raw_codex=raw_codex,
    )

    assert (mode, endpoint, adapt_client) == ("codex_responses", CPA_URL, not raw_codex)


def test_named_auxiliary_transport_forces_actual_chat():
    endpoint = "https://api.actual.inc"
    mode, base_url, adapt_client = named_custom_auxiliary_transport(
        {"base_url": endpoint, "models": {"claude-opus-5-5": {"transport": "anthropic_messages"}}},
        "actual", "claude-opus-5-5", endpoint, requested_mode="codex_responses", actual=True, raw_codex=False,
    )

    assert (mode, base_url, adapt_client) == ("chat_completions", endpoint + "/v1", False)


@pytest.mark.parametrize(("models", "expected"), [
    ({}, ("anthropic_messages", "https://opencode.ai/zen", True)),
    ({"claude-opus-5-5": {"transport": "openai_chat"}}, ("chat_completions", "https://opencode.ai/zen/v1", False)),
])
def test_named_auxiliary_transport_uses_opencode_only_without_a_model_wire(models, expected):
    endpoint = "https://opencode.ai/zen/v1"

    assert named_custom_auxiliary_transport(
        {"base_url": endpoint, "models": models}, "opencode-zen-bridge", "claude-opus-5-5", endpoint,
        requested_mode=None, actual=False, raw_codex=False,
    ) == expected
