"""The v1 overlay slices, end to end through the call sites Wave 2 wired into the production classes.

Telegram's HTTP endpoint is the only fake: ``_Api`` sits behind a real PTB ``ExtBot``, so every send,
edit, callback and topic fallback below runs the shipped ``TelegramAdapter`` code. Gateway behaviour is
the shipped ``GatewayRunner`` / ``TurnRunner`` method reached through its wiring; only the collaborators
a unit test cannot stand up (profile scopes, the session store, slash access) are given on the instance.
"""

import asyncio
import json
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import AsyncMock
from weakref import ref

import pytest
from telegram import Update
from telegram.ext import Application, ExtBot
from telegram.request import BaseRequest

from agent import review_engine
from agent.subagents import background
from agent.subagents.progress import _build_child_progress_callback, child_route_metadata
from agent.subagents.routes import route_for_config
from approval import write_approval as wa
from gateway.config import Platform, PlatformConfig
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.run_telegram_guest import guest_turn_toolsets
from gateway.run_turn_runner import TurnRunner
from gateway.session import SessionSource, build_session_key
from gateway.session_envelope import _snapshot_native, restore_native
from gateway.subagent_cards import SubagentCardTracker, reconcile_delegation_cards
from gateway.turn_context import TurnContext
from plugins.platforms.telegram.adapter import TelegramAdapter
from plugins.platforms.telegram.telegram_forward import forward_ingress
from tests.gateway.test_telegram_guest_overlay import raw_summon
from tests.plugins.platforms.telegram.test_telegram_forward_burst import (  # ``adapter`` is that module's fixture
    _media, _settle, _text, _update, adapter)
from tests.waiting import async_wait_until
from tools.memory_tool import MemoryStore, memory_tool


class _Api(BaseRequest):
    """Bot API over HTTP: records every call; ``dead_threads`` answer "message thread not found"."""

    def __init__(self):
        self.calls: list[tuple[str, dict]] = []
        self.dead_threads: set[str] = set()
        self.last_message_id = 100

    @property
    def read_timeout(self):
        return 10

    async def initialize(self):
        pass

    async def shutdown(self):
        pass

    async def do_request(self, url, method, request_data=None, **_):
        endpoint = url.rsplit("/", 1)[-1]
        data = request_data.json_parameters if request_data is not None else {}
        self.calls.append((endpoint, data))
        if data.get("message_thread_id") in self.dead_threads:
            return 400, json.dumps({"ok": False, "error_code": 400,
                                    "description": "Bad Request: message thread not found"}).encode()
        result: object = True
        if endpoint == "getMe":
            result = {"id": 123, "is_bot": True, "first_name": "Hermes", "username": "hermes_bot"}
        elif endpoint == "answerGuestQuery":
            result = {"inline_message_id": "inline-" + data["guest_query_id"]}
        elif endpoint == "sendMessage" or (endpoint == "editMessageText" and "chat_id" in data):
            if endpoint == "sendMessage":
                self.last_message_id += 1
            chat_id = int(data["chat_id"])
            result = {"message_id": int(data.get("message_id") or self.last_message_id), "date": 1700000000,
                      "chat": {"id": chat_id, "type": "supergroup" if chat_id < 0 else "private", "is_forum": chat_id < 0},
                      "text": data.get("text", "")}
            if data.get("message_thread_id"):
                result.update(message_thread_id=int(data["message_thread_id"]), is_topic_message=True)
        return 200, json.dumps({"ok": True, "result": result}).encode()

    def sent(self, endpoint):
        return [data for name, data in self.calls if name == endpoint]


async def _telegram(api, **extra):
    tg = TelegramAdapter(PlatformConfig(enabled=True, token="123:test", extra=extra))
    tg._bot = ExtBot("123:test", request=api)
    await tg._bot.initialize()
    api.calls.clear()
    return tg


def _admitted(tg):
    """Events the base adapter admits as turns (its gateway hand-off), through the real handle_message."""
    seen = []
    tg.set_message_handler(AsyncMock())
    tg._start_session_processing = lambda event, _key, **_kw: seen.append(event) or True
    return seen


def _flat(value) -> str:
    """A Bot API parameter as text, however many times PTB JSON-encoded it."""
    while isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return value
    return json.dumps(value, ensure_ascii=False)


def _guest_update(query="summon-a", **fields):
    return SimpleNamespace(update_id=1, api_kwargs={"guest_message": raw_summon(query, **fields)})


def _turn_context(source, **fields):
    ctx = TurnContext(
        source=source, message="hi", history=[], session_id="session-a", session_key="routed-session",
        user_config={}, AIAgent=object, resolve_display_setting=lambda *_a: False, _run_still_current=lambda: True,
        _hooks_ref=SimpleNamespace(loaded_hooks=False))
    for name, value in fields.items():
        setattr(ctx, name, value)
    return ctx


# ── P6 guest bot ─────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_guest_summon_is_one_turn_with_a_rich_reply_and_the_footer_in_the_same_bubble():
    api = _Api()
    tg = await _telegram(api, guest_mode=True, rich_messages=True, allow_from=["101"], guest_mode_thinking_text="")
    seen = _admitted(tg)
    # Spies on the normal intake: PTB also maps a guest update onto effective_message.
    tg._handle_text_message, tg._handle_command = AsyncMock(), AsyncMock()
    app = Application.builder().bot(tg._bot).updater(None).build()
    tg._register_handlers(app)
    assert "guest_message" in tg._allowed_update_types()
    await app.initialize()
    await app.process_update(Update.de_json({"update_id": 7, "guest_message": raw_summon("q1")}, tg._bot))
    (event,) = seen
    tg._handle_text_message.assert_not_awaited()
    tg._handle_command.assert_not_awaited()
    assert event.source.chat_id == "guest:q1" and event.guest_mode_invocation
    lane = build_session_key(event.source)
    assert ":telegram:guest-session:" in lane

    # Native admission keeps the trusted lane outside the wire source and restores it.
    runner = SimpleNamespace(session_store=SimpleNamespace(_generate_session_key=build_session_key),
                             config=SimpleNamespace(multiplex_profiles=False))
    encoded = {**event.source.to_dict(), "is_bot": event.source.is_bot}  # _validate_native's wire source
    payload = _snapshot_native(runner, event, None, encoded_source=encoded)
    assert "session_key_override" not in json.dumps(encoded)
    assert "telegram_guest" in payload["native_text_v1"]
    restored = restore_native(json.loads(json.dumps(payload)))
    assert restored.guest_mode_invocation and build_session_key(restored.source) == lane

    table = "| tool | result |\n| --- | --- |\n| guest | ok |"
    sent = await tg.send("guest:q1", table)
    assert sent.success and sent.message_id == "inline-q1"
    assert "rich_message" in _flat(api.sent("answerGuestQuery")[-1]["result"])
    assert not api.sent("sendMessage")  # an opaque guest chat never reaches the normal send path

    gw = object.__new__(GatewayRunner)
    gw._delivery_adapter_for = lambda _source: tg
    gw._should_send_voice_reply = lambda *_a, **_kw: False
    gw._event_thread_metadata = lambda *_a: None
    delivered = await gw._hmwa_deliver_turn_response(
        event, event.source, SimpleNamespace(session_id="s"), lane, 1,
        {"already_sent": True, "media_already_delivered": True}, [], table, "gpt-5 · 12%", False)
    assert delivered is None
    edit = api.sent("editMessageText")[-1]
    assert edit["inline_message_id"] == "inline-q1"
    bubble = _flat(edit.get("rich_message") or edit.get("text"))
    assert "guest" in bubble and "12%" in bubble  # the streamed answer survives above the footer
    assert len(api.sent("answerGuestQuery")) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(("extra", "granted"), [
    ({"guest_mode_private_context": True, "allow_from": ["101"]}, True),
    ({"allow_from": ["101"]}, False),
    ({"guest_mode_private_context": True, "allow_from": ["*"]}, False),
])
async def test_owner_private_context_needs_the_flag_and_an_explicit_allow_from_entry(extra, granted):
    tg = await _telegram(_Api(), guest_mode=True, guest_mode_thinking_text="", **extra)
    seen = _admitted(tg)
    await tg._handle_guest_update(_guest_update(), None)
    (event,) = seen
    gw = object.__new__(GatewayRunner)
    gw._intake_adapter_for = lambda _source: tg
    assert gw._telegram_guest_private_context_enabled(event.source) is granted
    assert ("verified owner" in event.channel_prompt) is granted
    user_config = {"telegram": {"guest_mode_toolsets": ["web", "memory", "session_search"]}}
    enabled, disabled = guest_turn_toolsets(gw, user_config, event.source, "telegram", None)
    assert ("memory" in enabled) is granted and ("session_search" in enabled) is granted
    assert disabled == (None if granted else ["memory", "session_search"])


# ── P7 forward burst ─────────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_forward_burst_is_one_turn_and_an_accepted_stop_drops_the_collecting_burst(request):
    tg = request.getfixturevalue("adapter")  # the forward-burst module's production-adapter fixture
    await _media(tg, 1, "voice", origin="Alice")
    await _text(tg, 2, "what is this?")
    await _settle(tg)
    (turn,) = tg.seen
    assert turn.text.index("From: Alice") < turn.text.index("what is this?")

    await _text(tg, 3, "post", origin="Author")
    await async_wait_until(lambda: forward_ingress(tg).batches, timeout=2)
    gw = object.__new__(GatewayRunner)
    gw._intake_adapter_for = lambda _source: tg
    stop = tg._build_message_event(_update(4, text="/stop").message, MessageType.COMMAND)
    gw._hm_drop_held_input(stop)  # what the runner runs once it accepts /stop
    await _text(tg, 5, "after reset")
    await _settle(tg, 2)
    assert [event.text for event in tg.seen[1:]] == ["after reset"]
    assert not tg.holds_unadmitted_input()


# ── P5 staged write approval ─────────────────────────────────────────────────────────────────────────


@asynccontextmanager
async def _profile_scope(_source):
    yield


class _MemoryWritingAgent:
    """The agent a turn runs: its one tool call is a ``memory`` add."""

    def __init__(self, store, content):
        self.store, self.content, self.result = store, content, None

    def run_conversation(self, message, conversation_history=None, task_id=None):
        self.result = json.loads(memory_tool("add", "memory", self.content, store=self.store))
        return {"final_response": "noted"}


def _memory_turn(turn, store, content):
    """One agent run through the shipped ``TurnRunner`` conversation path, returning the tool's result."""
    agent = _MemoryWritingAgent(store, content)
    turn._run_conversation_with_approval(agent, [], None, None, None)
    return agent.result


@pytest.mark.asyncio
async def test_write_card_reaches_its_topic_resolves_by_button_and_approve_session_binds_the_scope(monkeypatch):
    monkeypatch.setattr(wa, "write_approval_enabled", lambda _: True)
    api = _Api()
    tg = await _telegram(api)
    tg.set_authorization_check(lambda user_id, *_a, **_kw: user_id == "42")
    source = tg.build_source(chat_id="-100500", chat_type="group", user_id="42", thread_id="12", message_id="88")
    sessions = {"routed-session": "session-a"}
    gw = object.__new__(GatewayRunner)
    gw.session_store = SimpleNamespace(peek_session_id=sessions.get)
    gw._session_key_for_source = lambda _source: "routed-session"
    gw._async_profile_scope_for_source = _profile_scope
    gw._slash_access_reply = AsyncMock(return_value=None)
    gw._delivery_adapter_for = lambda _source: tg
    tg.gateway_runner = gw
    ctx = _turn_context(source, event_message_id="88", run_generation=2)
    ctx.bind_status_adapter(lambda: tg)
    turn = TurnRunner(gw, ctx)

    store = MemoryStore()
    first = _memory_turn(turn, store, "Prefers tea")
    assert first["staged"] and not api.sent("sendMessage")
    await tg.pop_post_delivery_callback("routed-session", generation=2)()
    card = api.sent("sendMessage")[-1]
    assert card["message_thread_id"] == "12"
    buttons = {button["text"]: button["callback_data"]
               for row in json.loads(_flat(card["reply_markup"]))["inline_keyboard"] for button in row}

    tap = {"update_id": 50, "callback_query": {
        "id": "cb1", "chat_instance": "ci", "data": buttons["✅ Approve"],
        "from": {"id": 42, "is_bot": False, "first_name": "Reviewer"},
        "message": {"message_id": api.last_message_id, "date": 1700000000, "text": "card",
                    "chat": {"id": -100500, "type": "supergroup", "is_forum": True},
                    "message_thread_id": 12, "is_topic_message": True}}}
    await tg._handle_callback_query(Update.de_json(tap, tg._bot), None)
    assert wa.get_pending(wa.MEMORY, first["pending_id"]) is None
    refreshed = api.sent("editMessageText")[-1]
    assert "reply_markup" not in refreshed and api.sent("answerCallbackQuery")

    second = _memory_turn(turn, store, "Uses vim")
    command = MessageEvent(text=f"/memory approve-session {second['pending_id']}",
                           message_type=MessageType.COMMAND, source=source)
    reply = await gw._handle_memory_command(command)
    assert wa.get_pending(wa.MEMORY, second["pending_id"]) is None, reply
    third = _memory_turn(turn, store, "Likes rust")
    assert not third.get("staged")  # the session grant covers this chat, topic and session


# ── P4 subagent cards and /agents ────────────────────────────────────────────────────────────────────


@dataclass
class _ResolvedChild:
    model: str
    reasoning_config: dict
    _delegate_route: dict
    _delegation_unit_id: str = "unit-1"


def _card_texts(api):
    return [_flat(data.get("text") or data.get("rich_message")) for name, data in api.calls
            if name in {"sendMessage", "editMessageText"}]


@pytest.mark.asyncio
async def test_a_turn_binds_live_cards_and_a_detached_child_keeps_its_card_after_the_reply(monkeypatch):
    monkeypatch.setattr("plugins.platforms.telegram.adapter._TELEGRAM_CHAT_OUTBOUND_BUDGET_SECS", 0.0)
    api = _Api()
    tg = await _telegram(api)
    source = tg.build_source(chat_id="-100777", chat_type="group", user_id="7", thread_id="42")
    gw = object.__new__(GatewayRunner)
    gw.hooks = SimpleNamespace(loaded_hooks=False)
    gw._delivery_adapter_for = lambda _source: tg
    ctx = _turn_context(source, tool_progress_enabled=True, progress_grouping="accumulate")
    turn = TurnRunner(gw, ctx)
    gw._run_agent_bind_turn_wiring(ctx, turn, source, None, False)
    turn._subagent_cards._interval = 0.05

    resolved = _ResolvedChild("gpt-child", {"effort": "high"}, {"label": "deep"})
    relay = _build_child_progress_callback(
        0, "Inspect module", SimpleNamespace(tool_progress_callback=turn.progress_callback), 1,
        subagent_id="c1", parent_id=None, depth=0, model="parent-model", session_ref={"_child_ref": ref(resolved)})
    relay("subagent.spawn_requested")
    relay("subagent.start")
    relay("tool.started", "read_file", None, {"path": "/tmp/a.py"}, tool_call_id="a")
    await async_wait_until(lambda: any("read" in text for text in _card_texts(api)), timeout=5)
    assert "Inspect module" in _card_texts(api)[0] and "gpt" in _card_texts(api)[0]

    del turn  # the parent replied; the background child keeps its relay and its card
    relay("tool.completed", "read_file", tool_call_id="a")
    relay("tool.started", "web_search", None, {"query": "v1"}, tool_call_id="b")
    await async_wait_until(lambda: "search" in _card_texts(api)[-1], timeout=5)
    reconcile_delegation_cards({"type": "async_delegation", "delegation_id": "unit-1",
                                "results": [{"task_index": 0, "status": "completed", "duration_seconds": 5}]})
    await async_wait_until(lambda: "завершён" in _card_texts(api)[-1], timeout=5)
    sends = api.sent("sendMessage")
    assert len(sends) == 1 and sends[0]["message_thread_id"] == "42"  # one card, edited in place


@pytest.mark.asyncio
async def test_a_card_never_falls_back_to_the_chat_root_when_its_topic_is_gone():
    api = _Api()
    api.dead_threads.add("42")
    tg = await _telegram(api)
    tracker = SubagentCardTracker(tg, "-100777", loop=asyncio.get_running_loop(), metadata={"thread_id": "42"},
                                  min_edit_interval=0.05)
    tracker.on_event("subagent.spawn_requested", subagent_id="c1", goal="Inspect module")
    await async_wait_until(lambda: tracker._messages and all(
        message.abandoned for message in tracker._messages.values()), timeout=5)
    sends = api.sent("sendMessage")
    assert sends and all(data.get("message_thread_id") == "42" for data in sends)


@pytest.mark.asyncio
async def test_agents_lists_model_effort_and_each_child_route(monkeypatch):
    gw = object.__new__(GatewayRunner)
    gw._running_agents = {"agent:main:telegram:dm:7": SimpleNamespace(
        model="gpt-main", reasoning_config={"effort": "high"}, session_id="s1")}
    gw._peek_session_state = lambda _key: None
    gw._session_key_for_source = lambda _source: "agent:main:telegram:dm:7"
    gw._background_tasks = set()
    child = _ResolvedChild("gpt-child", {"enabled": False}, {"label": "deep"})
    monkeypatch.setitem(background._records, "deleg-1", {
        "delegation_id": "deleg-1", "status": "running", "goal": "Read the tests", "goals": ["Read the tests"],
        "progress_fn": lambda: (((3, "read_file", time.time()),), True), "_progress_ts": time.time(),
        "_children_routes": [child_route_metadata(child)]})
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="7", chat_type="dm", user_id="7")
    text = await gw._handle_agents_command(MessageEvent(text="/agents", message_type=MessageType.COMMAND, source=source))
    assert "`gpt-main` [high]" in text
    assert "`deep`" in text and "`gpt-child` [none]" in text and "Read the tests" in text and "read_file" in text


# ── P2 reasoning footer and /review effort ───────────────────────────────────────────────────────────


def test_runtime_footer_reports_the_effective_reasoning_effort(monkeypatch):
    monkeypatch.setattr("gateway.run._load_gateway_config", lambda: {
        "display": {"runtime_footer": {"enabled": True, "fields": ["model", "reasoning"]}}})
    gw = object.__new__(GatewayRunner)
    configs = iter([{"effort": "high"}, {"enabled": False}, None])
    gw._resolve_session_reasoning_config = lambda **_kw: next(configs)
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="7", chat_type="dm", user_id="7")
    lines = [gw._hmwa_runtime_footer_line({"model": "openai/gpt-5"}, source, 3.0) for _ in range(3)]
    assert [line.split()[-1] for line in lines] == ["high", "none", "medium"]


def test_review_route_carries_the_auxiliary_review_effort(monkeypatch):
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: {
        "auxiliary": {"review": {"provider": "auto", "reasoning_effort": "high"}}})
    route = route_for_config(review_engine._load_review_credentials_cfg(), SimpleNamespace())
    assert route.reasoning_effort == "high"
