"""Offline Telegram cards consume the persisted proposal in their own topic."""

from contextlib import asynccontextmanager
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from approval import write_approval as wa
from gateway.config import PlatformConfig
from gateway.write_approval_interactions import current_write_scope, staged_writes_for_turn
from plugins.platforms.telegram.adapter import TelegramAdapter
from plugins.platforms.telegram.write_approval import TelegramWriteApprovalMixin, WRITE_APPROVAL_TOPIC_ONLY
from tools.memory_tool import MemoryStore, memory_tool
from tools.skill_manager_tool import skill_manage


class _CardAdapter(TelegramWriteApprovalMixin, TelegramAdapter):
    """The adapter MRO used by Wave 2."""


@asynccontextmanager
async def _profile_scope(_source):
    yield


@pytest.fixture
def telegram(monkeypatch):
    monkeypatch.setattr(wa, "write_approval_enabled", lambda _: True)
    source_topic = SimpleNamespace(type="private", is_forum=False)
    adapter = _CardAdapter(PlatformConfig(enabled=True, token="123:offline-test"))
    sent = []

    async def send_control(chat_id, text, *, thread_id, reply_markup, metadata, **kwargs):
        assert metadata[WRITE_APPROVAL_TOPIC_ONLY] is True
        message = SimpleNamespace(
            chat_id=int(chat_id), chat=source_topic, message_id=100 + len(sent),
            message_thread_id=int(thread_id), is_topic_message=True,
        )
        sent.append((message, text, reply_markup))
        return message

    monkeypatch.setattr(adapter, "_send_control_message", send_control)
    adapter._bot = SimpleNamespace(edit_message_text=AsyncMock())
    adapter.set_authorization_check(lambda user_id, *_args, **_kw: user_id == "42")
    sessions = {"routed-session": "session-a"}
    runner = SimpleNamespace(
        _profile_name_for_source=lambda *_args, **_kw: "work",
        _session_key_for_source=lambda _source: "routed-session",
        session_store=SimpleNamespace(peek_session_id=sessions.get),
        _async_profile_scope_for_source=_profile_scope,
        _slash_access_reply=AsyncMock(return_value=None),
        _delivery_adapter_for=lambda _source: adapter,
    )
    adapter.gateway_runner = runner
    source = adapter.build_source("42", user_id="42", thread_id="12", message_id="88")
    turn = SimpleNamespace(
        _runner=runner,
        _ctx=SimpleNamespace(source=source, session_id="session-a", session_key="routed-session",
                             event_message_id="88", run_generation=2, _status_adapter=adapter),
    )
    return adapter, turn, sent, sessions


async def _release(adapter):
    release = adapter.pop_post_delivery_callback("routed-session", generation=2)
    await release()


def _find_button(markup, label):
    return next(button.callback_data for row in markup.inline_keyboard for button in row if label in button.text)


async def _tap(adapter, message, data, *, user=42, missing_message=False):
    query = SimpleNamespace(
        message=None if missing_message else message, from_user=SimpleNamespace(id=user, first_name="Reviewer"),
        inline_message_id=None, data=data, answer=AsyncMock(), edit_message_text=AsyncMock(),
    )
    tracked = adapter._dm_prompt_index.track(query, adapter._bot)
    await adapter._handle_write_approval_callback(tracked, data, adapter._callback_ctx(tracked))
    return query


@pytest.mark.asyncio
async def test_memory_card_delivers_after_turn_and_session_approval_refreshes_in_place(telegram):
    adapter, turn, sent, sessions = telegram
    store = MemoryStore()
    with staged_writes_for_turn(turn):
        pending = json.loads(memory_tool("add", "memory", "Prefers <literal> & tags", store=store))
    assert pending["staged"] and not sent
    await _release(adapter)

    (message, text, markup), = sent
    assert message.message_thread_id == 12
    assert "Before: (none)" in text and "After: Prefers &lt;literal&gt; &amp; tags" in text
    assert {button.text for row in markup.inline_keyboard for button in row} == {
        "✅ Approve", "✅ Allow for session", "🔍 Diff", "❌ Reject",
    }
    diff = _find_button(markup, "Diff")
    await _tap(adapter, message, diff, missing_message=True)
    assert "After: Prefers &lt;literal&gt;" in sent[-1][1]
    assert wa.get_pending(wa.MEMORY, pending["pending_id"])

    approve = _find_button(markup, "Allow for session")
    denied = await _tap(adapter, message, approve, user=999)
    assert "not authorized" in denied.answer.await_args.kwargs["text"]
    assert wa.get_pending(wa.MEMORY, pending["pending_id"])

    sessions["routed-session"] = "new-session"
    stale = await _tap(adapter, message, approve)
    assert "another profile, chat, topic, or session" in stale.answer.await_args.kwargs["text"]
    assert wa.get_pending(wa.MEMORY, pending["pending_id"])

    sessions["routed-session"] = "session-a"
    await _tap(adapter, message, approve, missing_message=True)
    edit = adapter._bot.edit_message_text.await_args.kwargs
    assert edit["message_id"] == message.message_id and edit["reply_markup"] is None
    assert "Allowed subsequent memory writes for this session" in edit["text"]
    assert not wa.get_pending(wa.MEMORY, pending["pending_id"])
    fresh = MemoryStore()
    fresh.load_from_disk()
    assert fresh._entries_for("memory") == ["Prefers <literal> & tags"]


@pytest.mark.asyncio
async def test_skill_card_cannot_resolve_a_different_proposal(telegram):
    adapter, turn, sent, _ = telegram
    with staged_writes_for_turn(turn):
        first = json.loads(skill_manage("create", "first-demo", content="---\nname: first-demo\n---\n# First"))
        second = json.loads(skill_manage("create", "second-demo", content="---\nname: second-demo\n---\n# Second"))
    await _release(adapter)
    message, _, markup = sent[0]
    reject = _find_button(markup, "Reject")
    mismatched = await _tap(adapter, message, reject.replace(first["pending_id"], second["pending_id"]))
    assert "expired" in mismatched.answer.await_args.kwargs["text"].lower()
    assert wa.get_pending(wa.SKILLS, first["pending_id"]) and wa.get_pending(wa.SKILLS, second["pending_id"])

    actual = await _tap(adapter, message, reject)
    assert "Rejected pending skills write" in actual.edit_message_text.await_args.kwargs["text"]
    assert actual.edit_message_text.await_args.kwargs["reply_markup"] is None
    assert not wa.get_pending(wa.SKILLS, first["pending_id"])
    assert wa.get_pending(wa.SKILLS, second["pending_id"])


@pytest.mark.asyncio
async def test_failed_approval_keeps_the_card_controls(telegram):
    adapter, turn, sent, _ = telegram
    store = MemoryStore()
    assert store.add("memory", "Old preference, with context")["success"]
    with staged_writes_for_turn(turn):
        pending = json.loads(memory_tool("patch", "memory", "New", "Old", store=store))
    await _release(adapter)
    (message, _, markup), = sent
    assert store.patch("memory", "Old", "Different")["success"]

    approve = _find_button(markup, "✅ Approve")
    query = await _tap(adapter, message, approve)
    edit = query.edit_message_text.await_args.kwargs
    assert "Approved 0" in edit["text"] and "Failed" in edit["text"]
    assert _find_button(edit["reply_markup"], "Reject") == _find_button(markup, "Reject")
    assert wa.get_pending(wa.MEMORY, pending["pending_id"])


def test_current_scope_tolerates_sparse_sources(telegram):
    _, turn, _, _ = telegram
    runner = turn._runner
    assert current_write_scope(runner, SimpleNamespace()) is None
    assert current_write_scope(runner, SimpleNamespace(platform="telegram")) is None
    source = SimpleNamespace(platform="telegram", chat_id="42")
    scope = current_write_scope(runner, source)
    assert scope.profile == "default" and scope.thread_id == ""
