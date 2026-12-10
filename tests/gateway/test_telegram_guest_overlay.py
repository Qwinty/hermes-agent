"""Guest ingress, native admission context and tool policy on the v1 gateway."""

from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from telegram import Bot, Update

from gateway.config import Platform, PlatformConfig
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run_config_loaders import GatewayConfigLoadersMixin
from gateway.run_inbound import GatewayInboundMixin
from gateway.run_telegram_guest import (
    GatewayTelegramGuestMixin,
    restore_telegram_guest_native_event,
    restore_telegram_guest_native_source,
    telegram_guest_native_snapshot,
)
from gateway.session import SessionEntry, SessionSource, build_session_key
from plugins.platforms.telegram.adapter import TelegramAdapter
from plugins.platforms.telegram.telegram_guest import TelegramGuestMixin
from plugins.platforms.telegram.telegram_intake import effective_update_message


class GuestAdapter(TelegramGuestMixin, TelegramAdapter):
    def __init__(self, **extra):
        super().__init__(PlatformConfig(enabled=True, extra={"guest_mode": True, **extra}))
        self._init_telegram_guest()


def raw_summon(query="summon-a", *, user=101, chat=-1001, message_id=1, **fields):
    return {
        "message_id": message_id, "guest_query_id": query, "date": 1700000000,
        "from": {"id": user, "first_name": f"Caller {user}", "is_bot": False},
        "chat": {"id": chat, "type": "supergroup", "title": "Origin group"},
        "text": "Summon Hermes",
        **fields,
    }


def raw_update(**fields):
    return SimpleNamespace(update_id=123, api_kwargs={"guest_message": raw_summon(**fields)})


def test_ptb_native_and_raw_guest_updates_never_enter_normal_intake():
    bot = Bot("123:test")
    normal = Update.de_json({"update_id": 1, "message": raw_summon()}, bot)
    guest = Update.de_json({"update_id": 2, "guest_message": raw_summon()}, bot)
    assert guest.effective_message is guest.guest_message
    assert effective_update_message(guest) is None
    assert effective_update_message(raw_update()) is None
    assert effective_update_message(normal) is normal.message
    assert GuestAdapter._allowed_update_types().count("guest_message") == 1


@pytest.mark.asyncio
async def test_guest_lanes_isolate_callers_chats_and_reply_roots():
    adapter = GuestAdapter(allow_from=["101", "202"], guest_mode_thinking_text="")
    adapter.handle_message = AsyncMock()
    parent = raw_summon(message_id=11)
    await adapter._handle_guest_update(raw_update(message_id=11), None)
    await adapter._handle_guest_update(raw_update(query="reply-a", message_id=12, reply_to_message=parent), None)
    await adapter._handle_guest_update(raw_update(query="reply-b", message_id=13, user=202, reply_to_message=parent), None)
    await adapter._handle_guest_update(raw_update(query="reply-c", message_id=14, chat=-1002, reply_to_message=parent), None)
    await adapter._handle_guest_update(raw_update(query="reply-d", message_id=15, reply_to_message=raw_summon(
        query="another-root", message_id=40)), None)
    events = [entry.args[0] for entry in adapter.handle_message.await_args_list]
    keys = [build_session_key(event.source) for event in events]
    assert keys[0] == keys[1]
    assert len(set(keys)) == 4
    assert all(key.startswith("agent:main:telegram:guest-session:") for key in keys)
    assert build_session_key(events[0].source, profile="work").startswith("agent:work:telegram:guest-session:")
    assert events[0].source.chat_id == "guest:summon-a"


@pytest.mark.asyncio
@pytest.mark.parametrize(("extra", "owner"), [
    ({"guest_mode_private_context": True, "allow_from": [101]}, True),
    ({"guest_private_context": " yes ", "allow_from": "101"}, True),
    ({"guest_mode_private_context": False, "allow_from": [101]}, False),
    ({"guest_mode_private_context": True, "allow_from": [202]}, False),
    ({"guest_mode_private_context": True, "allow_from": "*"}, False),
])
async def test_private_context_requires_the_summoning_caller_in_allow_from(extra, owner):
    adapter = GuestAdapter(guest_mode_thinking_text="", **extra)
    adapter.set_authorization_check(lambda *_: True)  # guest access is independent of private access
    adapter.handle_message = AsyncMock()
    await adapter._handle_guest_update(raw_update(), None)
    event = adapter.handle_message.await_args.args[0]
    assert "Caller: Caller 101" in event.channel_prompt
    assert "Origin chat: Origin group" in event.channel_prompt
    assert ("Owner-private context is enabled" in event.channel_prompt) is owner
    assert ("ask for a private DM" in event.channel_prompt) is not owner

    class Runner(GatewayTelegramGuestMixin):
        def _intake_adapter_for(self, _source):
            return adapter

    runner = Runner()
    config = {"telegram": {"guest_mode_toolsets": "memory,session_search,web,hermes-telegram"}}
    disabled = runner._telegram_guest_disabled_toolsets(event.source, ["terminal"])
    assert ("memory" in disabled) is not owner
    assert ("session_search" in disabled) is not owner
    expected = ["hermes-telegram", "memory", "session_search", "web"] if owner else ["hermes-telegram", "web"]
    assert runner._resolve_telegram_guest_toolsets(config, event.source) == expected
    assert not runner._telegram_guest_private_context_enabled(SessionSource(Platform.TELEGRAM, "101", user_id="101"))


@pytest.mark.asyncio
async def test_unauthorized_summon_has_no_reply_download_or_dispatch():
    adapter = GuestAdapter()
    adapter.set_authorization_check(lambda *_: False)
    adapter._bot = SimpleNamespace(_post=AsyncMock(), get_file=AsyncMock())
    adapter.handle_message = AsyncMock()
    await adapter._handle_guest_update(raw_update(photo=[{"file_id": "photo"}]), None)
    adapter._bot._post.assert_not_called()
    adapter._bot.get_file.assert_not_called()
    adapter.handle_message.assert_not_called()


@pytest.mark.asyncio
async def test_guest_reply_quote_budget_and_normal_reply_budget_in_guest_mode():
    adapter = GuestAdapter(allow_from=["101"], guest_mode_thinking_text="")
    adapter.handle_message = AsyncMock()
    quoted = "x" * 4000 + "end"
    update = raw_update(reply_to_message=raw_summon(message_id=44, text=quoted))
    await adapter._handle_guest_update(update, None)
    guest = adapter.handle_message.await_args.args[0]
    message = Bot("123:test")
    ordinary = adapter._build_message_event(Update.de_json({
        "update_id": 50, "message": update.api_kwargs["guest_message"],
    }, message).message, MessageType.TEXT)
    for event, limit in ((guest, 4000), (ordinary, 500)):
        result = GatewayInboundMixin._prepend_inbound_reply_context(event, event.source, "ask")
        assert "x" * limit + f"…[quote truncated: showing {limit} of 4003 chars]" in result
        assert result.endswith("\n\nask")


def test_native_guest_snapshot_restores_source_event_and_reply_media():
    source = SessionSource(Platform.TELEGRAM, "guest:query", user_id="101")
    source.restore_telegram_guest_lane("telegram:guest-session:" + "a" * 64)
    event = MessageEvent(text="ask", source=source, media_urls=["/files/own", "/files/reply"],
                         reply_to_media_urls=["/files/reply"], guest_mode_invocation=True)
    wire_source = SessionSource.from_dict(source.to_dict())
    assert not wire_source.guest_mode_invocation
    snapshot = telegram_guest_native_snapshot(event)
    restore_telegram_guest_native_source(wire_source, snapshot)
    restored = MessageEvent(text="ask", source=wire_source, media_urls=["/cas/own", "/cas/reply"])
    restore_telegram_guest_native_event(restored, snapshot)
    assert restored.guest_mode_invocation
    assert restored.reply_to_media_urls == ["/cas/reply"]
    assert build_session_key(restored.source) == build_session_key(source)
    entry = SessionEntry(build_session_key(source), "session", datetime.now(), datetime.now(), origin=source)
    assert build_session_key(SessionEntry.from_dict(entry.to_dict()).origin) == entry.session_key


def test_guest_route_and_reasoning_apply_provider_options_and_session_reasoning_precedence(monkeypatch):
    class Runner(GatewayTelegramGuestMixin, GatewayConfigLoadersMixin):
        def _resolve_session_key_or_none(self, _source, key):
            return key

        def _peek_session_state(self, _key):
            return SimpleNamespace(conversation=SimpleNamespace(reasoning_override=self.session_override))

        def _load_reasoning_config(self, model):
            return {"effort": "low"}

    calls = []

    def resolve_provider(**kwargs):
        calls.append(kwargs)
        return {"provider": "custom", "api_key": "test-key", "base_url": kwargs["explicit_base_url"],
                "api_mode": "chat_completions", "request_overrides": {"temperature": 0.1}}

    monkeypatch.setattr("hermes_cli.runtime_provider.resolve_runtime_provider", resolve_provider)
    runner = Runner()
    runner.session_override = None
    cfg = {"telegram": {"guest_mode_model": {"provider": "custom:guest", "model": "guest-model",
                                             "base_url": "https://example.invalid", "reasoning_effort": "high"}}}
    source = SessionSource(Platform.TELEGRAM, "guest:query", user_id="101", guest_mode_invocation=True)
    model, runtime = runner._apply_telegram_guest_mode_model_override(
        user_config=cfg, model="default", runtime_kwargs={"provider": "default"})
    assert model == "guest-model"
    assert runtime["base_url"] == "https://example.invalid"
    assert runtime["request_overrides"] == {"temperature": 0.1}
    assert calls == [{"requested": "custom:guest", "explicit_base_url": "https://example.invalid",
                      "explicit_api_key": None, "target_model": "guest-model"}]
    assert runner._resolve_session_reasoning_config(source=source, session_key="s", model=model, user_config=cfg)["effort"] == "high"
    runner.session_override = {"effort": "medium"}
    assert runner._resolve_session_reasoning_config(source=source, session_key="s", model=model, user_config=cfg)["effort"] == "medium"
    runner.session_override = None
    cfg["telegram"]["guest_mode_reasoning_effort"] = False
    assert runner._resolve_session_reasoning_config(source=source, session_key="s", model=model, user_config=cfg) == {"enabled": False}
