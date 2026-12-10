"""Contracts for Telegram card delivery from native subagent progress events."""

import asyncio
from contextvars import ContextVar
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import AsyncMock
from weakref import ref

import pytest

from agent.subagents.progress import _build_child_progress_callback
from gateway.platforms.base import SendResult
from gateway.subagent_cards import (
    SubagentCardTracker,
    extract_factual_tool_preview,
    reconcile_delegation_cards,
    suppress_delegate_progress,
)
from tests.waiting import async_wait_until


_send_scope = ContextVar("send_scope", default="origin")


def _transport():
    cards = {}
    writes = []

    async def send(chat_id, text, *, reply_to, metadata):
        mid = str(len(cards) + 1)
        writes.append((mid, text))
        cards[mid] = text
        assert chat_id == "-123"
        assert metadata["thread_id"] == "42"
        assert metadata["telegram_strict_thread"]
        assert _send_scope.get() == "origin"
        return SendResult(True, message_id=mid)

    async def edit(chat_id, mid, text, *, finalize, metadata):
        assert mid in cards
        assert metadata["thread_id"] == "42"
        writes.append((mid, text))
        cards[mid] = text
        return SendResult(True, message_id=mid)

    return SimpleNamespace(send=AsyncMock(side_effect=send), edit_message=AsyncMock(side_effect=edit)), cards, writes


def _tracker(transport, *, min_edit_interval=0):
    return SubagentCardTracker(
        transport, "-123", loop=asyncio.get_running_loop(), metadata={"thread_id": "42"},
        min_edit_interval=min_edit_interval,
    )


@dataclass
class _ResolvedChild:
    model: str
    reasoning_config: dict
    _delegate_route: dict


def _relay(parent, sid, *, index=0, size=1, parent_id=None):
    resolved = _ResolvedChild("gpt-example", {"effort": "high"}, {"label": "deep"})
    callback = _build_child_progress_callback(
        index, f"Inspect module {sid}", parent, size, subagent_id=sid, parent_id=parent_id,
        depth=int(bool(parent_id)), model="parent-model", session_ref={"_child_ref": ref(resolved)},
    )
    resolved.tool_progress_callback = callback
    return resolved


@pytest.mark.asyncio
async def test_live_child_relay_preserves_tool_arguments_and_exact_parallel_outcomes():
    transport, cards, writes = _transport()
    tracker = _tracker(transport)
    child = _relay(SimpleNamespace(tool_progress_callback=tracker.on_event), "one")
    relay = child.tool_progress_callback
    def spawn_from_profile_route():
        _send_scope.set("child")
        relay("subagent.spawn_requested")

    await asyncio.to_thread(spawn_from_profile_route)
    await async_wait_until(lambda: cards)
    assert "gpt-example [high]" in cards["1"]
    assert "deep" in cards["1"]
    assert "Inspect module one" in cards["1"]

    def tools():
        relay("subagent.start")
        relay("tool.started", "read_file", None, {"path": "/tmp/a.py", "offset": 4, "limit": 4}, tool_call_id="a")
        relay("tool.started", "read_file", None, {"path": "/tmp/b.py"}, tool_call_id="b")
        relay("tool.completed", "read_file", tool_call_id="b", is_error=True)

    await asyncio.to_thread(tools)
    await async_wait_until(lambda: "⚠️ read_file" in cards["1"])
    assert "▶ read_file · a.py L4-7" in cards["1"]
    assert "⚠️ read_file · b.py" in cards["1"]
    assert "0 с" in cards["1"]

    for i in range(6):
        relay("tool.started", "web_search", None, {"query": f"query {i}"})
        relay("tool.completed", "web_search")
    relay("tool.started", "web_search", None, {"query": "query 5"})
    relay("tool.completed", "web_search")
    relay("subagent.complete", status="completed", duration_seconds=74)
    await async_wait_until(lambda: "завершён" in cards["1"])
    assert "1 мин 14 с" in cards["1"]
    assert cards["1"].count("web_search ·") + cards["1"].count("web_search (×2)") == 5
    assert "ещё 3 вызовов" in cards["1"]
    assert "Вызовов: 9" in cards["1"]
    assert len(cards) == 1
    assert writes[-1][0] == "1"
    assert transport.edit_message.call_args.kwargs["finalize"] is True


@pytest.mark.asyncio
async def test_fanout_has_five_individual_cards_and_one_bounded_overflow():
    transport, cards, _ = _transport()
    tracker = _tracker(transport)
    parent = SimpleNamespace(tool_progress_callback=tracker.on_event)
    children = [_relay(parent, f"child-{i}", index=i, size=24) for i in range(24)]
    for child in children:
        child.tool_progress_callback("subagent.spawn_requested")
    await async_wait_until(lambda: len(cards) == 6)

    nested = _relay(children[0], "worker", parent_id="child-0")
    nested.tool_progress_callback("subagent.spawn_requested")
    nested.tool_progress_callback("subagent.start")
    nested.tool_progress_callback("tool.started", "terminal", None, {"command": "ls"})
    nested.tool_progress_callback("tool.completed", "terminal")
    nested.tool_progress_callback("subagent.complete", status="completed")
    for child in children:
        child.tool_progress_callback("subagent.start")
        child.tool_progress_callback("subagent.complete", status="completed")
    await async_wait_until(lambda: "19/19" in cards["6"])
    assert "Вложенные** · 1/1" in cards["1"]
    assert "Inspect module worker" in cards["1"]
    assert "terminal" in cards["1"]
    assert cards["6"].count("•") == 9
    assert len(cards) == 6


@pytest.mark.asyncio
@pytest.mark.parametrize(("status", "label"), [("failed", "ошибка"), ("cancelled", "остановлен"), ("stalled", "завис")])
async def test_terminal_batch_receipt_repairs_a_card_after_the_parent_returns(status, label):
    transport, cards, _ = _transport()
    tracker = _tracker(transport)
    child = _relay(SimpleNamespace(tool_progress_callback=tracker.on_event), "one")
    callback = child.tool_progress_callback
    child._delegation_unit_id = f"background-{status}"
    callback("subagent.spawn_requested")
    callback("subagent.start")
    await async_wait_until(lambda: "работает" in cards.get("1", ""))
    # The detached child can still update through the captured callback.
    await asyncio.to_thread(callback, "tool.started", "terminal", None, {"command": "ls"})
    await async_wait_until(lambda: "▶ terminal" in cards["1"])
    reconcile_delegation_cards({
        "type": "async_delegation", "delegation_id": child._delegation_unit_id,
        "status": status, "total_duration_seconds": 18,
    })
    await async_wait_until(lambda: label in cards["1"])
    assert "18 с" in cards["1"]
    assert "▶" not in cards["1"]
    assert transport.edit_message.call_args.kwargs["finalize"] is True


@pytest.mark.asyncio
async def test_failed_or_skipped_edit_keeps_the_owed_text_and_unchanged_replay_is_free():
    transport, cards, writes = _transport()
    edit = transport.edit_message.side_effect
    attempts = []

    async def unstable(*args, **kwargs):
        attempts.append(asyncio.get_running_loop().time())
        if len(attempts) == 1:
            return SendResult(False, retry_after=0.02)
        if len(attempts) == 2:
            raise OSError("transient edit failure")
        if len(attempts) == 3:
            return SendResult(True, raw_response={"skipped": True})
        return await edit(*args, **kwargs)

    transport.edit_message.side_effect = unstable
    tracker = _tracker(transport)
    identity = {"subagent_id": "x", "goal": "Check edit recovery"}
    tracker.on_event("subagent.spawn_requested", **identity)
    await async_wait_until(lambda: cards)
    tracker.on_event("subagent.start", **identity)
    await async_wait_until(lambda: "работает" in cards["1"])
    assert attempts[1] >= attempts[0] + 0.02

    tracker.on_event("subagent.card_metadata", **identity)  # same rendered text
    await asyncio.sleep(0)
    assert len(attempts) == 4
    assert len(writes) == 2


def test_preview_is_fail_closed_and_control_actions_keep_their_feedback(monkeypatch):
    def broken_redaction(*args):
        raise ValueError("could not redact")

    monkeypatch.setattr("gateway.subagent_cards.redact_tool_args_for_display", broken_redaction)
    assert extract_factual_tool_preview("terminal", "private preview", {"command": "private args"}) == "[redacted]"
    assert suppress_delegate_progress("delegate_task", {"tasks": []})
    assert not suppress_delegate_progress("delegate_task", {"action": "stop"})
