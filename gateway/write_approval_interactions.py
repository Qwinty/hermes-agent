"""Turn delivery and authorized interaction routing for staged write proposals."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Lock
from typing import Any, Iterator, Literal

from approval import write_approval as wa
from gateway.platforms.base import _mark_notify_metadata, _thread_metadata_for_source
from hermes_cli.write_approval_commands import handle_pending_subcommand, pending_record_diff

logger = logging.getLogger(__name__)

CardAction = Literal["approve", "approve-session", "diff", "reject"]


@dataclass(frozen=True)
class WriteApprovalCard:
    scope: wa.WriteScope
    subsystem: str
    pending_id: str
    heading: str
    detail: str


@dataclass(frozen=True)
class CardReply:
    text: str
    mode: Literal["notice", "diff", "resolved", "failed"]


def _write_scope(source: Any, session_key: str, session_id: str | None) -> wa.WriteScope | None:
    platform = getattr(source, "platform", None)
    platform = getattr(platform, "value", platform)
    chat_id = str(getattr(source, "chat_id", None) or "")
    if platform != "telegram" or not (chat_id and session_key and session_id):
        return None
    if getattr(source, "profile_route_rejected", False):
        return None
    return wa.WriteScope(
        platform=platform, profile=str(getattr(source, "profile", None) or "default"),
        chat_id=chat_id, thread_id=str(getattr(source, "thread_id", None) or ""),
        session_key=session_key, session_id=session_id,
    )


def current_write_scope(runner: Any, source: Any) -> wa.WriteScope | None:
    """Read the current route without creating a session; sparse sources fail closed."""
    platform = getattr(source, "platform", None)
    if getattr(platform, "value", platform) != "telegram" or not getattr(source, "chat_id", None):
        return None
    store = getattr(runner, "session_store", None)
    if store is None:
        return None
    key = runner._session_key_for_source(source)
    return _write_scope(source, key, store.peek_session_id(key))


def _build_card(scope: wa.WriteScope, record: dict[str, Any]) -> WriteApprovalCard:
    subsystem = record["subsystem"]
    heading = "Memory proposal" if subsystem == wa.MEMORY else "Skill proposal"
    origin = record["origin"].replace("_", " ")
    heading = f"{heading} · {record['id']} · {origin}"
    detail = (pending_record_diff(subsystem, record) if subsystem == wa.MEMORY else record["summary"])
    return WriteApprovalCard(scope, subsystem, record["id"], heading, detail)


@contextmanager
def staged_writes_for_turn(turn_runner: Any) -> Iterator[None]:
    """Capture only writes persisted by this turn and release them after reply delivery."""
    ctx = turn_runner._ctx
    scope = _write_scope(ctx.source, ctx.session_key, ctx.session_id)
    adapter = ctx._status_adapter
    if scope is None or not callable(getattr(type(adapter), "send_write_approval_card", None)):
        yield
        return

    queued: list[dict[str, Any]] = []
    queue_lock = Lock()
    released = False

    async def deliver(records: list[dict[str, Any]]) -> None:
        if _write_scope(ctx.source, ctx.session_key, ctx.session_id) != scope:
            return
        runner = turn_runner._runner
        transport = runner._delivery_adapter_for(ctx.source)
        if not callable(getattr(type(transport), "send_write_approval_card", None)):
            return
        metadata = _mark_notify_metadata(_thread_metadata_for_source(ctx.source, ctx.event_message_id))
        async with runner._async_profile_scope_for_source(ctx.source):
            for captured in records:
                record = wa.get_pending(captured["subsystem"], captured["id"])
                if record is None or not scope.matches(record):
                    continue
                try:
                    await transport.send_write_approval_card(_build_card(scope, record), metadata)
                except Exception:
                    logger.debug("Failed to deliver staged write %s", captured["id"], exc_info=True)

    def capture(record: dict[str, Any]) -> None:
        with queue_lock:
            if not released:
                queued.append(record)
                return
        turn_runner._schedule(deliver([record]), "Late staged-write card delivery failed")

    async def release() -> None:
        nonlocal released
        with queue_lock:
            released = True
            records = queued[:]
            queued.clear()
        if records:
            await deliver(records)

    adapter.register_post_delivery_callback(ctx.session_key, release, generation=ctx.run_generation)
    with wa.capture_staged_writes(scope, capture):
        yield


async def route_card_action(
    runner: Any, source: Any, card: WriteApprovalCard, action: CardAction,
) -> CardReply:
    """Apply one action through the slash-command policy and shared pending handlers."""
    args = [action, card.pending_id]
    denied = await runner._slash_access_reply(source, card.subsystem, " ".join(args))
    if denied is not None:
        return CardReply(denied, "notice")
    async with runner._async_profile_scope_for_source(source):
        scope = current_write_scope(runner, source)
        if scope is None or scope != card.scope:
            return CardReply("This card belongs to another profile, chat, topic, or session.", "notice")
        return _apply_card_action(card, action, args, scope)


def _apply_card_action(card: WriteApprovalCard, action: CardAction, args: list[str], scope: wa.WriteScope) -> CardReply:
    record = wa.get_pending(card.subsystem, card.pending_id)
    if record is None:
        return CardReply("This write was already resolved.", "resolved")
    if not scope.matches(record):
        return CardReply("This card no longer matches the pending write.", "notice")
    if action == "diff":
        return CardReply(pending_record_diff(card.subsystem, record), "diff")
    store = None
    if card.subsystem == wa.MEMORY and action in {"approve", "approve-session"}:
        from tools.memory_tool import load_on_disk_store
        store = load_on_disk_store()
    text = handle_pending_subcommand(card.subsystem, args, memory_store=store, scope=scope)
    assert text is not None  # The card action is a known pending subcommand.
    still_pending = wa.get_pending(card.subsystem, card.pending_id) is not None
    return CardReply(text, "failed" if still_pending else "resolved")
