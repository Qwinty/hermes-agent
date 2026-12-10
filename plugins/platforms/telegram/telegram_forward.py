"""Telegram forward gestures: one turn for a burst of forwarded messages and the user's comment.

Forwarding several messages sends one update per message (voice notes, photos, albums, documents,
text), often with the user's own comment just before or after. Each lane batches on its own (text
debounce, photo burst, album, single voice/document), so the agent got the gesture as several
turns, each without the others, and with no sign the content was forwarded at all.

``ForwardIngress`` sits at the adapter's dispatch seam (``TelegramAdapter.handle_message``). A
forwarded event opens an admission window for its text-batch lane (session, DM thread, sender).
Everything of that lane that arrived inside the window joins one turn: the window re-arms with each
forwarded item (a burst of forwarded voice notes downloads one after another) and waits for admitted
media downloads still in flight and for items still sitting in the lane buffers, never longer than
``DRAIN_SECONDS``. The turn lists the physical messages in Telegram message-id order (buffer merges
record them, ``telegram_batching.record_ingress_parts``), each forward led by its origin line. Input
arriving after the window waits behind the turn, so it keeps its place.

Never batched: commands, internal or guest-routed events (their session is named, not derived from
the lane), and anything for a session already running a turn (the base busy queue owns those).
Media the handler rejects (unauthorized, observed-only, stickers) is never reserved, and every
reservation is released when its handler returns, so a rejected item cannot hold a later turn.
"""
from __future__ import annotations

import asyncio
import copy
import functools
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from gateway.platforms.event import MessageEvent, MessageType
from plugins.platforms.telegram.telegram_batching import ingress_parts, ingress_snapshot, pad_inline_flags
from plugins.platforms.telegram.telegram_media_group import CAPTION_TEXT_ATTR, ITEM_NOTES_ATTR, item_notes

logger = logging.getLogger(__name__)

# Window after the last forwarded item (capped by the adapter's media batch delay).
ADMISSION_SECONDS = 0.8
# Hard bound from the first item: a stuck download or a long burst never holds the turn longer.
DRAIN_SECONDS = 8.0
_POLL_SECONDS = 0.02

# Private event attributes (``event.metadata`` is allowlisted by native admission).
FORWARD_ORIGIN_ATTR = "_telegram_forward_origin"
_OWNED_ATTR = "_telegram_forward_owned"
_LANE_ATTR = "_telegram_forward_lane"
_STATE_ATTR = "_telegram_forward_ingress"


# -- Origin ----------------------------------------------------------------------------------------

def _origin_type(origin: Any) -> str:
    kind = getattr(origin, "type", None)
    return str(getattr(kind, "name", kind) or "unknown").lower()


def extract_forward_origin(message: Any) -> Optional[dict[str, str]]:
    """Telegram's ``forward_origin`` (PTB ``MessageOrigin``) as plain strings, or ``None``."""
    origin = getattr(message, "forward_origin", None)
    if origin is None or not isinstance(getattr(origin, "type", None), str):
        return None  # PTB's MessageOriginType is a str enum; anything else is not a Telegram origin
    result = {"type": _origin_type(origin)}
    if getattr(message, "is_automatic_forward", False) is True:
        result["automatic"] = "true"
    date = getattr(origin, "date", None)
    if date is not None:
        result["date"] = date.isoformat() if hasattr(date, "isoformat") else str(date)
    user = getattr(origin, "sender_user", None)
    if user is not None:
        name = getattr(user, "full_name", None) or getattr(user, "username", None)
        if name:
            result["sender_name"] = str(name)
        if getattr(user, "id", None) is not None:
            result["sender_id"] = str(user.id)
        if getattr(user, "username", None):
            result["sender_username"] = str(user.username)
    if getattr(origin, "sender_user_name", None):  # hidden user: a name only
        result["sender_name"] = str(origin.sender_user_name)
    chat = getattr(origin, "chat", None) or getattr(origin, "sender_chat", None)
    if chat is not None:
        name = getattr(chat, "title", None) or getattr(chat, "full_name", None) or getattr(chat, "username", None)
        if name:
            result["chat_name"] = str(name)
        if getattr(chat, "id", None) is not None:
            result["chat_id"] = str(chat.id)
        if getattr(chat, "username", None):
            result["chat_username"] = str(chat.username)
    if getattr(origin, "author_signature", None):
        result["author_signature"] = str(origin.author_signature)
    if getattr(origin, "message_id", None) is not None:
        result["message_id"] = str(origin.message_id)
    return result


def forward_origin(event: MessageEvent) -> Optional[dict[str, str]]:
    """The event's own forward origin (read once from its Telegram message, then cached)."""
    if FORWARD_ORIGIN_ATTR not in event.__dict__:
        event.__dict__[FORWARD_ORIGIN_ATTR] = extract_forward_origin(event.raw_message)
    return event.__dict__[FORWARD_ORIGIN_ATTR]


def is_forwarded(event: MessageEvent) -> bool:
    """Any physical message behind ``event`` was forwarded."""
    return any(forward_origin(part) for part in ingress_parts(event))


def forward_attribution(origin: dict[str, str]) -> str:
    """``[Forwarded message | From: … | Chat: … | Author: … | Date: …]``."""
    parts = ["Forwarded message"]
    for label, name in (("From", "sender_name"), ("Chat", "chat_name"), ("Author", "author_signature"), ("Date", "date")):
        if origin.get(name):
            parts.append(f"{label}: {origin[name]}")
    return "[" + " | ".join(parts) + "]"


def _own_text(event: MessageEvent) -> str:
    raw = event.raw_message
    for name in ("caption", "text"):
        value = getattr(raw, name, None)
        if isinstance(value, str) and value:
            return value
    return ""


def _attributed_text(event: MessageEvent, line: str) -> str:
    """The item's text with its origin line placed before the forwarded content, not before a comment
    the text-then-media pairing absorbed into it (comment first, then the forwarded caption)."""
    text = event.text or ""
    own = _own_text(event)
    at = text.find(own) if own else -1
    if at > 0:
        return f"{text[:at].rstrip()}\n\n{line}\n{text[at:]}"
    if own:  # the item starts with (or rewrote) its own caption/text: forwarded content leads
        return f"{line}\n{text}" if text else line
    tail = ""
    for note in reversed(item_notes(event)):  # adapter notes (too large, …) stay after the line
        if text.endswith(note):
            text, tail = text[:-len(note)].rstrip("\n"), f"\n\n{note}{tail}"
    head = f"{text}\n\n{line}" if text else line  # a captionless forward: any text left is the user's comment
    return head + tail


def _message_order(event: MessageEvent) -> int:
    mid = str(event.message_id or "")
    return int(mid) if mid.isdigit() else 0


def merge_forward_burst(events: list[MessageEvent]) -> MessageEvent:
    """One turn from the batch: physical messages in Telegram message-id order (downloads may finish out
    of order), each forward led by its origin line (repeated only when the origin changes)."""
    items = sorted((part for event in events for part in ingress_parts(event)), key=_message_order)
    result = ingress_snapshot(items[0])
    result.media_urls, result.media_types, result.media_text_inlined, result.media_filenames = [], [], [], []
    texts, last_line, notes = [], None, []
    for index, item in enumerate(items):
        origin = forward_origin(item)
        line = forward_attribution(origin) if origin else None
        body = _attributed_text(item, line) if line and line != last_line else (item.text or "")
        last_line = line
        if body:
            texts.append(body)
        notes += item_notes(item)
        flags = pad_inline_flags(result) + pad_inline_flags(item)
        result.extend_media(item)
        result.media_text_inlined = flags
        if index:
            result.absorb_reply_expected(item)
            if item.reply_to_message_id and not result.reply_to_message_id:
                for attr in ("reply_to_message_id", "reply_to_text", "reply_to_author_id",
                             "reply_to_author_name", "reply_to_is_own_message"):
                    setattr(result, attr, getattr(item, attr))
        if result.message_type == MessageType.TEXT and item.media_urls:
            result.message_type = item.message_type
    result.text = "\n\n".join(texts)
    result.__dict__.pop(CAPTION_TEXT_ATTR, None)  # the text was rebuilt; no album merge follows
    result.__dict__[ITEM_NOTES_ATTR] = notes
    result.__dict__[FORWARD_ORIGIN_ATTR] = forward_origin(items[0])
    result.__dict__[_OWNED_ATTR] = True
    return result


# -- Coordinator -----------------------------------------------------------------------------------

@dataclass
class _Batch:
    key: str
    session_key: str
    admission_end: float
    drain_end: float
    events: list = field(default_factory=list)
    later: list = field(default_factory=list)
    task: Optional[asyncio.Task] = None
    dispatching: bool = False


@dataclass(frozen=True)
class _Reservation:
    key: str
    session_key: str
    forwarded: bool
    at: float


def _arrival(event: MessageEvent) -> float:
    return getattr(event, "_received_at", None) or time.time()


def _bypasses(event: MessageEvent) -> bool:
    """Events the coordinator never holds: its own merged turn, commands, and session-named routing
    (internal events, guest summons): those never merge into, or wait behind, a chat lane."""
    return bool(
        event.__dict__.get(_OWNED_ATTR) or event.internal or event.source is None
        or event.message_type == MessageType.COMMAND or event.get_command()
        or str((event.metadata or {}).get("gateway_session_key") or "").strip()
        or getattr(event, "guest_mode_invocation", False) or getattr(event, "session_key_override", None))


class ForwardIngress:
    """Per-adapter forward-burst assembly. See the module docstring."""

    def __init__(self, adapter: Any):
        self.adapter = adapter
        self.batches: dict[str, _Batch] = {}
        self.reservations: dict[int, _Reservation] = {}
        self._draining: list[_Batch] = []

    def admission_seconds(self) -> float:
        delay = getattr(self.adapter, "_media_batch_delay_seconds", ADMISSION_SECONDS)
        return min(ADMISSION_SECONDS, delay) if isinstance(delay, (int, float)) and delay > 0 else ADMISSION_SECONDS

    def lane(self, event: MessageEvent) -> tuple[str, str]:
        """``(text-batch key, session key)``, computed once on a copy (topic recovery rewrites in place)."""
        lane = event.__dict__.get(_LANE_ATTR)
        if lane is None:
            routed = copy.copy(event)
            lane = event.__dict__[_LANE_ATTR] = (self.adapter._text_batch_key(routed),
                                                 self.adapter._event_session_key(routed))
        return lane

    # Reservations: an admitted media download in flight keeps its lane's open window waiting.

    def reserve(self, msg: Any, event: MessageEvent) -> None:
        key, session_key = self.lane(event)
        self.reservations[id(msg)] = _Reservation(key, session_key, bool(forward_origin(event)), time.time())

    def release(self, msg: Any) -> None:
        self.reservations.pop(id(msg), None)

    def _buffered(self):
        a = self.adapter
        for name in ("_pending_text_batches", "_pending_photo_batches", "_media_group_events"):
            yield from list(getattr(a, name, {}).values())

    def _pending(self, batch: _Batch) -> bool:
        if any(r.key == batch.key and r.at <= batch.admission_end for r in self.reservations.values()):
            return True
        return any(self.lane(e)[0] == batch.key and _arrival(e) <= batch.admission_end for e in self._buffered())

    def _forward_pending(self, key: str) -> bool:
        if any(r.key == key and r.forwarded for r in self.reservations.values()):
            return True
        return any(self.lane(e)[0] == key and is_forwarded(e) for e in self._buffered())

    def offer(self, event: MessageEvent) -> bool:
        """True when the coordinator took ``event`` (it dispatches it later); False: dispatch it now."""
        if _bypasses(event):
            return False
        key, session_key = self.lane(event)
        batch = self.batches.get(key)
        if batch is not None:
            if not batch.dispatching and _arrival(event) <= batch.admission_end:
                batch.events.append(event)
                if is_forwarded(event):  # a burst keeps arriving: re-arm, bounded by the drain
                    batch.admission_end = min(batch.drain_end, max(batch.admission_end, time.time() + self.admission_seconds()))
            else:
                batch.later.append(event)  # after the window: waits behind the turn, keeps its order
            return True
        if session_key in getattr(self.adapter, "_active_sessions", {}):
            return False
        if not (is_forwarded(event) or self._forward_pending(key)):
            return False
        now = time.time()
        batch = _Batch(key, session_key, now + self.admission_seconds(), now + DRAIN_SECONDS, [event])
        self.batches[key] = batch
        batch.task = asyncio.create_task(self._collect(batch))
        return True

    async def _collect(self, batch: _Batch) -> None:
        try:
            while True:
                now = time.time()
                if now >= batch.drain_end or (now >= batch.admission_end and not self._pending(batch)):
                    break
                await asyncio.sleep(_POLL_SECONDS)
            batch.dispatching = True
            count = len(batch.events)
            merged = merge_forward_burst(batch.events)
            batch.events = [merged]
            if self.adapter._should_drop_delayed_delivery():
                for event in batch.events + batch.later:
                    self.adapter._hold_inbound_event(event, where="forward-burst-flush")
                batch.events, batch.later = [], []
                return
            logger.info("[Telegram] Flushing forward burst %s (%d message(s), %d attachment(s))",
                        batch.key, count, len(merged.media_urls))
            await self.adapter.handle_message(merged)
            batch.events = []
        except asyncio.CancelledError:
            raise  # teardown (``close``) already held what was ready; a reset boundary drops it
        except Exception:
            logger.exception("[Telegram] Forward burst dispatch failed for %s", batch.key)
            for event in batch.events + batch.later:
                self.adapter._hold_inbound_event(event, where="forward-burst-dispatch-failed")
            batch.events, batch.later = [], []
            return
        finally:
            if self.batches.get(batch.key) is batch:
                self.batches.pop(batch.key)
        self._draining.append(batch)
        try:
            while batch.later:  # removed only once dispatched: a teardown mid-dispatch still holds it
                await self.adapter.handle_message(batch.later[0])
                batch.later.pop(0)
        finally:
            if batch in self._draining:
                self._draining.remove(batch)

    def invalidate(self, session_key: str) -> None:
        """A reset boundary (``/stop``, ``/new``, ``/reset``) for ``session_key``: drop its collecting batch."""
        for key, batch in list(self.batches.items()):
            if batch.session_key != session_key or batch.dispatching:
                continue
            self.batches.pop(key)
            batch.events, batch.later = [], []
            if batch.task is not None and batch.task is not asyncio.current_task():
                batch.task.cancel()
        for msg_id, reservation in list(self.reservations.items()):
            if reservation.session_key == session_key:
                self.reservations.pop(msg_id, None)

    def holds_input(self) -> bool:
        return bool(self.batches or self._draining)

    async def close(self) -> None:
        """Teardown: hold every ready event (unless the fault is permanent), then cancel and await the tasks."""
        hold = not self.adapter._is_permanent_fatal()
        batches = list(self.batches.values()) + list(self._draining)
        self.batches.clear()
        self._draining.clear()
        self.reservations.clear()
        current = asyncio.current_task()
        tasks = [b.task for b in batches if b.task is not None and b.task is not current and not b.task.done()]
        for batch in batches:
            if hold:
                for event in batch.events + batch.later:
                    self.adapter._hold_inbound_event(event, where="forward-burst-teardown", schedule=False)
            batch.events, batch.later = [], []
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)


# -- Adapter seams (wired in ``adapter.py``) ------------------------------------------------------

def forward_ingress(adapter: Any) -> ForwardIngress:
    state = adapter.__dict__.get(_STATE_ATTR)
    if state is None:
        state = adapter.__dict__[_STATE_ATTR] = ForwardIngress(adapter)
    return state


def offer_forward_ingress(adapter: Any, event: MessageEvent) -> bool:
    """``handle_message`` seam: True when the event joined (or opened) a forward burst."""
    return forward_ingress(adapter).offer(event)


def reserve_forward_ingress(adapter: Any, msg: Any, event: MessageEvent) -> None:
    """Media handler seam, once the item passed every gate and before its download."""
    forward_ingress(adapter).reserve(msg, event)


def discard_forward_ingress(adapter: Any, session_key: str) -> None:
    state = adapter.__dict__.get(_STATE_ATTR)
    if state is not None:
        state.invalidate(session_key)


def forward_ingress_holds_input(adapter: Any) -> bool:
    state = adapter.__dict__.get(_STATE_ATTR)
    return state is not None and state.holds_input()


async def close_forward_ingress(adapter: Any) -> None:
    state = adapter.__dict__.get(_STATE_ATTR)
    if state is not None:
        await state.close()


def tracking_forward_ingress(handler):
    """Decorate the media handler: its reservation (if any) ends when the handler returns, whatever the outcome."""
    @functools.wraps(handler)
    async def wrapper(adapter, update, context):
        msg = adapter._effective_update_message(update)
        try:
            return await handler(adapter, update, context)
        finally:
            state = adapter.__dict__.get(_STATE_ATTR)
            if state is not None and msg is not None:
                state.release(msg)
    return wrapper
