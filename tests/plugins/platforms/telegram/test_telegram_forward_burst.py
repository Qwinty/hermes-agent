"""A Telegram forward gesture reaches the agent as one turn (forwarded voice notes, media, comment).

Driven through the real ``_handle_text_message`` / ``_handle_media_message`` with real PTB 22 objects,
one handler after another as ``PerChatUpdateProcessor`` runs one chat lane. ``_Wired`` applies the
adapter seams exactly as the Wave 2 wiring adds them to ``adapter.py`` (see ``telegram_forward``).
"""

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from telegram import Bot, Update

from gateway.config import PlatformConfig
from gateway.platforms.event import MessageEvent, MessageType
from plugins.platforms.telegram import telegram_forward
from plugins.platforms.telegram.adapter import TelegramAdapter
from plugins.platforms.telegram.telegram_batching import record_ingress_parts
from plugins.platforms.telegram.telegram_forward import (
    FORWARD_ORIGIN_ATTR, close_forward_ingress, discard_forward_ingress, extract_forward_origin,
    forward_ingress, forward_ingress_holds_input, merge_forward_burst, offer_forward_ingress,
    reserve_forward_ingress, tracking_forward_ingress)
from tests.waiting import async_wait_until

MEDIA_DELAY = 0.15
BOT = Bot("123:test")


class _Wired(TelegramAdapter):
    """The Wave 2 seams; ``seen`` stands in for the base dispatch after ``handle_message``'s offer."""

    async def handle_message(self, event):
        self._accept_update()
        if offer_forward_ingress(self, event):
            return
        self.seen.append(event)

    _handle_media_message = tracking_forward_ingress(TelegramAdapter._handle_media_message)

    def _enqueue_text_event(self, event):
        existing = self._pending_text_batches.get(self._text_batch_key(event))
        if existing is not None:
            record_ingress_parts(existing, event)
        super()._enqueue_text_event(event)

    async def _cancel_pending_delivery_tasks(self):
        await close_forward_ingress(self)
        await super()._cancel_pending_delivery_tasks()

    def _discard_text_debounce(self, session_key):
        super()._discard_text_debounce(session_key)
        discard_forward_ingress(self, session_key)


@pytest.fixture
def adapter(monkeypatch):
    import plugins.platforms.telegram.adapter as mod
    original_claim = mod.claim_pending_text

    def claim_and_reserve(adapter, msg, event):  # wiring: reserve right after the claim, before any await
        original_claim(adapter, msg, event)
        reserve_forward_ingress(adapter, msg, event)
    monkeypatch.setattr(mod, "claim_pending_text", claim_and_reserve)
    a = _Wired(PlatformConfig(enabled=True, token="123:test"))
    a.seen = []
    a._is_user_authorized_from_message = lambda _msg: True
    a._should_process_message = lambda *_a, **_kw: True
    a._ensure_forum_commands = AsyncMock()
    a._cache_replied_media = AsyncMock()
    a._media_batch_delay_seconds = MEDIA_DELAY
    a.MEDIA_GROUP_WAIT_SECONDS = MEDIA_DELAY
    a.downloads = {}  # file_id -> seconds the download takes
    counter = iter(range(1000))

    async def fetch(source, what, root=None):
        await asyncio.sleep(a.downloads.get(source.file_id, 0))
        return SimpleNamespace(file_path=f"/f/{source.file_id}.jpg"), b"data"
    monkeypatch.setattr(mod, "fetch_telegram_file", fetch)
    for name, ext in (("cache_image_from_bytes_async", "jpg"), ("cache_audio_from_bytes_async", "ogg"),
                      ("cache_video_from_bytes_async", "mp4")):
        monkeypatch.setattr(mod, name, AsyncMock(side_effect=lambda *_a, _e=ext, **_k: f"/c/{next(counter)}.{_e}"))
    yield a


def _update(mid, *, text=None, media=None, origin=None, album=None, user=7):
    message = {"message_id": mid, "date": 1789043677, "chat": {"id": user, "type": "private", "first_name": "M"},
               "from": {"id": user, "is_bot": False, "first_name": "M"}}
    if text is not None:
        message["text"] = text
    if media == "photo":
        message["photo"] = [{"file_id": f"p{mid}", "file_unique_id": f"p{mid}", "width": 9, "height": 9, "file_size": 5}]
    elif media == "voice":
        message["voice"] = {"file_id": f"v{mid}", "file_unique_id": f"v{mid}", "duration": 2, "file_size": 5}
    elif media == "video":
        message["video"] = {"file_id": f"m{mid}", "file_unique_id": f"m{mid}", "width": 9, "height": 9,
                            "duration": 2, "file_size": 5}
    if origin is not None:
        message["forward_origin"] = {"type": "hidden_user", "sender_user_name": origin, "date": 1789043600}
    if album:
        message["media_group_id"] = album
    return Update.de_json({"update_id": mid, "message": message}, BOT)


async def _text(adapter, mid, text, **kw):
    await adapter._handle_text_message(_update(mid, text=text, **kw), None)


async def _media(adapter, mid, media, **kw):
    await adapter._handle_media_message(_update(mid, media=media, **kw), None)


async def _settle(adapter, count=1, timeout=5):
    await async_wait_until(lambda: len(adapter.seen) >= count and not forward_ingress(adapter).holds_input(),
                           timeout=timeout)
    await asyncio.sleep(MEDIA_DELAY * 2)  # health: allow HX013 -- proves no further turn trails the burst


@pytest.mark.asyncio
async def test_forwarded_voice_burst_is_one_turn_in_message_order(adapter):
    # Each download outlasts the admission window: the in-flight reservation and the re-armed
    # window keep the burst open, as one chat lane runs the handlers one after another.
    adapter.downloads = {"v1": 0.3, "v2": 0.3, "v3": 0.3}
    for mid, who in ((1, "Alice"), (2, "Bob"), (3, "Alice")):
        await _media(adapter, mid, "voice", origin=who)
    await _settle(adapter)
    assert len(adapter.seen) == 1
    turn = adapter.seen[0]
    assert turn.message_type == MessageType.VOICE
    assert turn.media_types == ["audio/ogg"] * 3 and len(turn.media_urls) == 3
    assert turn.text.index("From: Alice") < turn.text.index("From: Bob") < turn.text.rindex("From: Alice")
    assert not forward_ingress(adapter).reservations


@pytest.mark.asyncio
@pytest.mark.parametrize("album", [None, "alb"])
async def test_comment_then_forwarded_photo_burst_is_one_turn(adapter, album):
    adapter.downloads = {"p2": 0.3}  # outlasts the comment's own quiet period
    await _text(adapter, 1, "Is this real?")
    await _media(adapter, 2, "photo", origin="Source", album=album)
    await _media(adapter, 3, "photo", origin="Source", album=album)
    await _settle(adapter)
    assert len(adapter.seen) == 1
    turn = adapter.seen[0]
    assert len(turn.media_urls) == 2
    assert turn.text.startswith("Is this real?")
    assert turn.text.count("[Forwarded message | From: Source") == 1  # one line per run of one origin
    assert turn.text.index("Is this real?") < turn.text.index("Forwarded message")


@pytest.mark.asyncio
async def test_forwarded_media_then_comment_keeps_physical_order_across_lanes(adapter):
    adapter.downloads = {"v2": 0.05}
    await _media(adapter, 1, "photo", origin="P1")
    await _media(adapter, 2, "voice", origin="V2")   # its own lane: dispatched straight to the seam
    await _media(adapter, 3, "photo", origin="P3")   # merges into photo 1's burst buffer
    await _text(adapter, 4, "what do you think?")
    await _settle(adapter)
    assert len(adapter.seen) == 1
    turn = adapter.seen[0]
    text = turn.text
    assert text.index("From: P1") < text.index("From: V2") < text.index("From: P3") < text.index("what do you think?")
    assert [t.split("/")[0] for t in turn.media_types] == ["image", "audio", "image"]


@pytest.mark.asyncio
async def test_rejected_media_holds_no_reservation(adapter):
    adapter._is_user_authorized_from_message = lambda msg: msg.from_user.id != 666
    await _media(adapter, 1, "photo", origin="Spam", user=666)  # unauthorized: never reserved
    assert not forward_ingress(adapter).reservations

    async def broken(*_a, **_k):
        raise RuntimeError("download failed")
    import plugins.platforms.telegram.adapter as mod
    adapter._surface_media_cache_failure = AsyncMock()
    original, mod.fetch_telegram_file = mod.fetch_telegram_file, broken
    try:
        await _media(adapter, 2, "voice", origin="Gone")  # admitted, then its download fails
    finally:
        mod.fetch_telegram_file = original
    assert not forward_ingress(adapter).reservations
    started = time.monotonic()
    await _text(adapter, 3, "next", origin="Author")
    await _settle(adapter)
    assert time.monotonic() - started < telegram_forward.DRAIN_SECONDS / 2  # never waited out the drain
    assert "next" in adapter.seen[-1].text


@pytest.mark.asyncio
async def test_guest_and_internal_routing_bypass_an_open_burst(adapter):
    await _text(adapter, 1, "post", origin="Author")
    await async_wait_until(lambda: forward_ingress(adapter).batches, timeout=2)
    guest = adapter._build_message_event(_update(2, text="guest ask").message, MessageType.TEXT)
    guest.guest_mode_invocation = True
    guest.session_key_override = "guest:query:1"
    routed = adapter._build_message_event(_update(3, text="internal").message, MessageType.TEXT)
    routed.metadata = {"gateway_session_key": "agent:main:telegram:dm:7"}
    for event in (guest, routed):
        await adapter.handle_message(event)
    assert adapter.seen == [guest, routed]  # straight through, untouched, not behind the burst
    assert guest.session_key_override == "guest:query:1"
    await _settle(adapter, 3)
    assert "Author" in adapter.seen[2].text and "guest ask" not in adapter.seen[2].text


@pytest.mark.asyncio
async def test_input_after_the_window_waits_behind_the_burst(adapter):
    await _text(adapter, 1, "post", origin="Author")
    await async_wait_until(lambda: forward_ingress(adapter).batches, timeout=2)
    late = adapter._build_message_event(_update(2, text="later").message, MessageType.TEXT)
    late._received_at = time.time() + 5  # arrived after the admission window
    await adapter.handle_message(late)
    await _settle(adapter, 2)
    assert [e.text for e in adapter.seen][1] == "later" and "post" in adapter.seen[0].text


@pytest.mark.asyncio
async def test_plain_messages_and_busy_sessions_pass_straight_through(adapter):
    plain = adapter._build_message_event(_update(1, text="hi").message, MessageType.TEXT)
    assert not offer_forward_ingress(adapter, plain)
    forwarded = adapter._build_message_event(_update(2, text="fw", origin="A").message, MessageType.TEXT)
    adapter._active_sessions[adapter._event_session_key(forwarded)] = asyncio.Event()
    assert not offer_forward_ingress(adapter, forwarded)  # the base busy queue owns a running session


@pytest.mark.asyncio
async def test_teardown_holds_ready_events_and_leaves_no_task(adapter):
    await _text(adapter, 1, "post", origin="Author")
    await async_wait_until(lambda: forward_ingress(adapter).batches, timeout=2)
    task = next(iter(forward_ingress(adapter).batches.values())).task
    await adapter._cancel_pending_delivery_tasks()
    assert task.done() and not forward_ingress_holds_input(adapter)
    assert [e.text for e in adapter._held_inbound_events] == ["post"]
    assert not adapter.seen


@pytest.mark.asyncio
async def test_permanent_fatal_teardown_discards(adapter):
    await _text(adapter, 1, "post", origin="Author")
    await async_wait_until(lambda: forward_ingress(adapter).batches, timeout=2)
    adapter._is_permanent_fatal = lambda: True
    await close_forward_ingress(adapter)
    assert not forward_ingress_holds_input(adapter) and not adapter._held_inbound_events


@pytest.mark.asyncio
async def test_reset_boundary_drops_the_collecting_burst(adapter):
    await _text(adapter, 1, "post", origin="Author")
    await async_wait_until(lambda: forward_ingress(adapter).batches, timeout=2)
    batch = next(iter(forward_ingress(adapter).batches.values()))
    adapter._discard_text_debounce(batch.session_key)
    await asyncio.sleep(MEDIA_DELAY * 3)  # health: allow HX013 -- proves the dropped burst never flushes
    assert not adapter.seen and batch.task.done()


def test_origin_from_real_ptb_messages():
    channel = Update.de_json({"update_id": 1, "message": {
        "message_id": 1, "date": 1789043677, "chat": {"id": 7, "type": "private", "first_name": "M"},
        "text": "x", "forward_origin": {"type": "channel", "date": 1789043600, "message_id": 55,
                                        "chat": {"id": -100, "type": "channel", "title": "News"},
                                        "author_signature": "Ed"}}}, BOT).message
    assert extract_forward_origin(channel) == {
        "type": "channel", "date": channel.forward_origin.date.isoformat(), "chat_name": "News", "chat_id": "-100",
        "author_signature": "Ed", "message_id": "55"}
    assert extract_forward_origin(_update(2, text="plain").message) is None
    assert extract_forward_origin(SimpleNamespace(forward_origin=SimpleNamespace(type=object()))) is None


def test_merge_orders_parts_by_message_id_and_keeps_flags_aligned():
    def event(mid, text, media=(), origin=None):
        e = MessageEvent(text=text, message_id=str(mid), media_urls=list(media), raw_message=SimpleNamespace(caption=text),
                         media_types=["application/json"] * len(media), media_text_inlined=[True] * len(media))
        e.__dict__[FORWARD_ORIGIN_ATTR] = origin
        return e
    later_doc, early_doc = event(3, "doc3", ["/3"], {"sender_name": "S"}), event(2, "doc2", ["/2"], {"sender_name": "S"})
    record_ingress_parts(later_doc, early_doc)  # a lane merged them in download order
    turn = merge_forward_burst([later_doc, event(1, "comment")])
    assert turn.text == "comment\n\n[Forwarded message | From: S]\ndoc2\n\ndoc3"
    assert turn.media_urls == ["/2", "/3"] and turn.media_text_inlined == [True, True]
