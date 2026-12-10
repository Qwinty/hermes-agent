"""Chat receipts ride successful delivery of native durable async completions."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from agent.subagents import background
from gateway.config import GatewayConfig, Platform
from gateway.run import GatewayRunner


def _completion(unit, *, status="completed"):
    event = {
        "type": "async_delegation", "delegation_id": unit,
        "session_key": "agent:main:telegram:group:-123:42",
        "platform": "telegram", "chat_type": "group", "chat_id": "-123", "thread_id": "42",
        "dispatched_at": 1.0, "status": status, "goal": "Check the patch",
        "summary": "Result for the parent only", "duration_seconds": 74,
    }
    background._persist_dispatch(event)
    background._persist_completion(event, {"status": status, "summary": event["summary"]})
    return event


@pytest.mark.asyncio
async def test_refused_wake_has_no_receipt_but_retry_sends_one_in_the_origin_topic():
    event = _completion("one-unit")
    admitted = []

    async def handle(wake):
        assert wake.internal
        assert wake.source.thread_id == "42"
        admitted.append(wake)
        wake._gateway_accepted = len(admitted) > 1

    adapter = SimpleNamespace(handle_message=handle, send=AsyncMock())
    runner = GatewayRunner(GatewayConfig())
    runner.adapters[Platform.TELEGRAM] = adapter
    assert await runner._deliver_completion_notification("result", event) is False
    adapter.send.assert_not_awaited()

    assert await runner._deliver_completion_notification("result", event) is True
    args, kwargs = adapter.send.await_args
    assert args == ("-123", "✅ Субагент закончил работу · 1 мин 14 с. Разбираю результат.")
    assert kwargs["metadata"]["thread_id"] == "42"
    assert await runner._deliver_completion_notification("result", event) is None

    # A fresh runner has no in-memory dedupe. The durable acknowledgement still prevents replay.
    reloaded = GatewayRunner(GatewayConfig())
    reloaded.adapters[Platform.TELEGRAM] = adapter
    assert await reloaded._deliver_completion_notification("result", event) is None
    adapter.send.assert_awaited_once()


@pytest.mark.asyncio
async def test_coalesced_receipt_counts_siblings_and_a_send_error_does_not_repeat_the_wake():
    first = _completion("primary")
    second = _completion("sibling", status="failed")
    admitted = []

    async def handle(wake):
        admitted.append(wake)
        wake._gateway_accepted = True

    adapter = SimpleNamespace(handle_message=handle, send=AsyncMock(side_effect=OSError("transport closed")))
    runner = GatewayRunner(GatewayConfig())
    runner.adapters[Platform.TELEGRAM] = adapter
    await runner._deliver_async_delegation_group_scoped([first, second])
    assert len(admitted) == 1
    assert "Субагенты закончили работу (2), с ошибкой: 1" in adapter.send.await_args.args[1]
    assert await runner._deliver_completion_notification("sibling result", second) is None
    adapter.send.assert_awaited_once()
