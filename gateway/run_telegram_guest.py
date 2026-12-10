"""Model and privacy policy for Telegram's public guest turns."""

from __future__ import annotations

import logging

from agent.skill_utils import parse_config_string_list
from gateway.authz_mixin import _coerce_allow_set
from gateway.config import Platform, _coerce_bool
from hermes_constants import parse_reasoning_effort

logger = logging.getLogger(__name__)
_GUEST_PRIVATE_TOOLSETS = frozenset({"session_search", "memory"})


def is_telegram_guest_source(source) -> bool:
    return (
        getattr(source, "platform", None) == Platform.TELEGRAM
        and getattr(source, "guest_mode_invocation", False) is True
    )


def guest_private_context_allowed(extra: dict, caller_id: str | None) -> bool:
    """An explicit user ID is required, even when guest admission allows everyone."""
    configured = extra.get("guest_mode_private_context")
    if configured is None:
        configured = extra.get("guest_private_context")
    return bool(caller_id and _coerce_bool(configured, default=False)
                and caller_id in _coerce_allow_set(extra.get("allow_from")))


def telegram_guest_native_snapshot(event) -> dict | None:
    """Keep the trusted lane in the native admission, outside the wire source."""
    if not is_telegram_guest_source(event.source):
        return None
    replied = set(event.reply_to_media_urls)
    return {
        "lane": event.source.session_key_override,
        "reply_media_indices": [i for i, url in enumerate(event.media_urls) if url in replied],
    }


def guest_turn_toolsets(runner, user_config: dict, source, platform_key: str, disabled):
    """``(enabled, disabled)`` toolsets: a guest turn uses ``guest_mode_toolsets`` minus owner-private ones."""
    if not is_telegram_guest_source(source):
        return runner._resolve_enabled_toolsets_for_source(user_config, source, platform_key), disabled
    return (runner._resolve_telegram_guest_toolsets(user_config, source),
            runner._telegram_guest_disabled_toolsets(source, disabled))


def telegram_guest_route(runner, *, source, override, user_config, model: str, runtime_kwargs: dict,
                         record_notice: bool) -> tuple[str, dict]:
    """Guest turns without a session ``/model`` run on ``telegram.guest_mode_model`` when configured."""
    if override or not is_telegram_guest_source(source):
        return model, runtime_kwargs
    guest_model, guest_runtime = runner._apply_telegram_guest_mode_model_override(
        user_config=user_config, model=model, runtime_kwargs=runtime_kwargs)
    if guest_runtime is not runtime_kwargs and record_notice:
        runner._pre_agent_fallback_notice = None  # the guest route replaced the default it fell back from
    return guest_model, guest_runtime


def guest_footer_text(adapter, source, footer: str) -> str:
    """Footer send for a streamed turn: a guest reply keeps its final text in the same inline bubble."""
    return adapter.guest_footer_text(source.chat_id, footer) if is_telegram_guest_source(source) else footer


def restore_telegram_guest_native_source(source, snapshot: dict | None) -> None:
    if snapshot is not None:
        source.restore_telegram_guest_lane(snapshot["lane"])


def restore_telegram_guest_native_event(event, snapshot: dict | None) -> None:
    if snapshot is not None and is_telegram_guest_source(event.source):
        event.guest_mode_invocation = True
        event.reply_to_media_urls = [event.media_urls[i] for i in snapshot["reply_media_indices"]]


class GatewayTelegramGuestMixin:
    @staticmethod
    def _telegram_guest_config(user_config: dict | None) -> dict:
        config = (user_config or {}).get("telegram")
        return config if isinstance(config, dict) else {}

    def _telegram_guest_private_context_enabled(self, source) -> bool:
        if not is_telegram_guest_source(source):
            return False
        # The bot that received the summon owns this grant. A routed profile's
        # settings (or a restored source lacking transport provenance) cannot grant it.
        adapter = self._intake_adapter_for(source)
        return adapter is not None and guest_private_context_allowed(adapter.config.extra, source.user_id)

    def _resolve_telegram_guest_toolsets(self, user_config: dict, source) -> list[str]:
        config = self._telegram_guest_config(user_config)
        raw = (
            config.get("guest_mode_toolsets") or config.get("guest_tools")
            or (user_config.get("platform_toolsets") or {}).get("telegram_guest") or []
        )
        if isinstance(raw, str) and not raw.lstrip().startswith("["):
            raw = raw.split(",")
        enabled = {item.strip() for item in parse_config_string_list(raw) if item.strip()}
        if not self._telegram_guest_private_context_enabled(source):
            enabled -= _GUEST_PRIVATE_TOOLSETS
        return sorted(enabled)

    def _telegram_guest_disabled_toolsets(self, source, disabled) -> list[str] | None:
        # Composite toolsets such as hermes-telegram also include these tools.
        if is_telegram_guest_source(source) and not self._telegram_guest_private_context_enabled(source):
            return sorted(set(disabled or ()) | _GUEST_PRIVATE_TOOLSETS)
        return disabled

    def _parse_telegram_guest_mode_reasoning_config(self, user_config: dict | None) -> dict | None:
        config = self._telegram_guest_config(user_config)
        model = config.get("guest_mode_model") or config.get("guest_model")
        options = [config.get(key) for key in ("guest_mode_reasoning_effort", "guest_reasoning_effort", "guest_reasoning")]
        if isinstance(model, dict):
            options.extend((model.get("reasoning_effort"), model.get("reasoning")))
        for value in options:
            if value is not None and value != "":
                return parse_reasoning_effort(value)
        return None

    def _apply_telegram_guest_mode_model_override(
        self, *, user_config: dict | None, model: str, runtime_kwargs: dict,
    ) -> tuple[str, dict]:
        config = self._telegram_guest_config(user_config)
        raw = config.get("guest_mode_model") or config.get("guest_model")
        if isinstance(raw, str):
            value = raw.strip()
            provider, target = value.rsplit("/", 1) if value.lower().startswith("custom:") and "/" in value else ("", value)
            raw = {"model": target, "provider": provider}
        if not isinstance(raw, dict):
            return model, runtime_kwargs

        target = str(raw.get("model") or raw.get("default") or raw.get("name") or "").strip()
        provider = str(raw.get("provider") or raw.get("provider_slug") or "").strip()
        base_url = str(raw.get("base_url") or raw.get("api") or raw.get("url") or "").strip()
        api_key = str(raw.get("api_key") or "").strip()
        api_mode = str(raw.get("api_mode") or raw.get("transport") or "").strip()
        if not any((target, provider, base_url, api_key, api_mode)):
            return model, runtime_kwargs

        from gateway.run import _runtime_agent_kwargs
        from hermes_cli.runtime_provider import resolve_runtime_provider

        # Provider plugins can raise outside AuthError; keep the resolved default route on failure.
        try:
            runtime = resolve_runtime_provider(
                requested=provider or runtime_kwargs.get("requested_provider") or runtime_kwargs.get("provider"),
                explicit_base_url=base_url or None,
                explicit_api_key=api_key or None,
                target_model=target or model or None,
            )
        except Exception as exc:  # health: allow BLE001 -- provider errors may carry credentials
            logger.warning("Telegram guest model override unavailable (%s)", type(exc).__name__)
            return model, runtime_kwargs
        resolved = _runtime_agent_kwargs(runtime)
        resolved["api_mode"] = api_mode or resolved.get("api_mode")
        for key in ("request_overrides", "capabilities"):
            resolved[key] = dict(runtime.get(key) or {})
        resolved["max_tokens"] = runtime.get("max_tokens")
        return target or runtime.get("model") or model, resolved
