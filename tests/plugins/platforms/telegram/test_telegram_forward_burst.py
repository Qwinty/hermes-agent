"""A Telegram forward gesture reaches the agent as one turn (forwarded voice notes, media, comment).

Driven through the real ``_handle_text_message`` / ``_handle_media_message`` with real PTB 22 objects,
one handler after another as ``PerChatUpdateProcessor`` runs one chat lane. ``_Wired`` applies the
seams exactly as the Wave 2 wiring adds them to ``adapter.py``, ``telegram_ingress.py`` and
``telegram_held_inbound.py`` (see the ``telegram_forward`` module).
"""

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from telegram import Bot, Update

from gateway.config import PlatformConfig
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run_inbound import GatewayInboundMixin
from plugins.platforms.telegram import telegram_forward
from plugins.platforms.telegram.adapter import TelegramAdapter
from plugins.platforms.telegram.telegram_batching import record_ingress_parts
from plugins.platforms.telegram.telegram_forward import (
    FORWARD_ORIGIN_ATTR, close_forward_ingress, discard_forward_ingress, extract_forward_origin,
    forward_ingress, forward_ingress_current, forward_ingress_holds_input, forward_ingress_tasks,
    merge_forward_burst, offer_forward_ingress, reserve_forward_ingress, split_at_cutoff, tracking_forward_ingress)
from tests.waiting import async_wait_until

MEDIA_DELAY = 0.15
BOT = Bot("123:test")


class _Wired(TelegramAdapter):
    """The Wave 2 seams over the real ``TelegramAdapter.handle_message`` → ``BasePlatformAdapter.handle_message``
    path; ``seen`` records what the base admitted (``_start_session_processing``)."""

    async def handle_message(self, event):
        self._accept_update()
        if offer_forward_ingress(self, event):
            return
        await super().handle_message(event)

    def _ingress_event_current(self, event):
        return forward_ingress_current(self, event)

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

    def holds_unadmitted_input(self):
        return super().holds_unadmitted_input() or forward_ingress_holds_input(self)

    async def _settle_delayed_inbound(self):  # telegram_held_inbound's body + the one wired line
        self._schedule_held_inbound_redispatch()
        while True:
            tasks = {task for task in (
                *self._pending_text_batch_tasks.values(), *self._pending_photo_batch_tasks.values(),
                *self._media_group_tasks.values(), *self._committed_flush_tasks.values(),
                *forward_ingress_tasks(self),
                self._held_inbound_redispatch_task,
            ) if task is not None and not task.done()}
            if not tasks:
                break
            done, _ = await asyncio.wait(tasks)
            for task in done:
                if task.cancelled():
                    raise RuntimeError("Telegram delayed inbound dispatch was cancelled during settlement")
                task.result()
        if self._pending_text_batches or self.holds_unadmitted_input():
            raise RuntimeError("Telegram still holds unadmitted input after settlement")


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
    a.set_message_handler(AsyncMock())
    a._start_session_processing = lambda event, _key, **_kw: a.seen.append(event) or True
    a._is_user_authorized_from_message = lambda _msg: True
    a._should_process_message = lambda *_a, **_kw: True
    a._ensure_forum_commands = AsyncMock()
    a._cache_replied_media = AsyncMock()
    a._media_batch_delay_seconds = MEDIA_DELAY
    a.MEDIA_GROUP_WAIT_SECONDS = MEDIA_DELAY
    a.gates = {}  # file_id -> asyncio.Event the download waits on
    a.fetched = []  # reservations as each download started
    counter = iter(range(1000))

    async def fetch(source, what, root=None):
        a.fetched.append(dict(forward_ingress(a).reservations))
        gate = a.gates.get(source.file_id)
        if gate is not None:
            await gate.wait()
        return SimpleNamespace(file_path=f"/f/{source.file_id}.jpg"), b"data"
    monkeypatch.setattr(mod, "fetch_telegram_file", fetch)
    for name, ext in (("cache_image_from_bytes_async", "jpg"), ("cache_audio_from_bytes_async", "ogg"),
                      ("cache_video_from_bytes_async", "mp4")):
        monkeypatch.setattr(mod, name, AsyncMock(side_effect=lambda *_a, _e=ext, **_k: f"/c/{next(counter)}.{_e}"))
    monkeypatch.setattr("gateway.platforms.base.cache_media_bytes_async", AsyncMock(
        side_effect=lambda raw, filename, mime_type: SimpleNamespace(path=f"/c/{filename}", media_type="text/plain",
                                                                    kind="document")))
    yield a


def _update(mid, *, text=None, media=None, origin=None, album=None, user=7, size=5):
    message = {"message_id": mid, "date": 1789043677, "chat": {"id": user, "type": "private", "first_name": "M"},
               "from": {"id": user, "is_bot": False, "first_name": "M"}}
    if text is not None:
        message["text"] = text
    if media == "photo":
        message["photo"] = [{"file_id": f"p{mid}", "file_unique_id": f"p{mid}", "width": 9, "height": 9, "file_size": size}]
    elif media == "voice":
        message["voice"] = {"file_id": f"v{mid}", "file_unique_id": f"v{mid}", "duration": 2, "file_size": size}
    elif media == "document":
        message["document"] = {"file_id": f"d{mid}", "file_unique_id": f"d{mid}", "file_name": "note.txt",
                               "mime_type": "text/plain", "file_size": size}
    if origin is not None:
        message["forward_origin"] = {"type": "hidden_user", "sender_user_name": origin, "date": 1789043600}
    if album:
        message["media_group_id"] = album
    return Update.de_json({"update_id": mid, "message": message}, BOT)


async def _text(adapter, mid, text, **kw):
    await adapter._handle_text_message(_update(mid, text=text, **kw), None)


async def _media(adapter, mid, media, **kw):
    await adapter._handle_media_message(_update(mid, media=media, **kw), None)


def _batch(adapter):
    return next(iter(forward_ingress(adapter).batches.values()))


async def _open_burst(adapter, mid=1):
    await _text(adapter, mid, "post", origin="Author")
    await async_wait_until(lambda: forward_ingress(adapter).batches, timeout=2)
    return _batch(adapter)


async def _settle(adapter, count=1, timeout=5):
    await async_wait_until(lambda: len(adapter.seen) >= count and not forward_ingress(adapter).holds_input(),
                           timeout=timeout)
    await asyncio.sleep(MEDIA_DELAY * 2)  # health: allow HX013 -- proves no further turn trails the burst


@pytest.mark.asyncio
async def test_forwarded_voice_burst_is_one_turn_in_message_order(adapter):
    await _media(adapter, 1, "voice", origin="Alice")
    batch = _batch(adapter)
    adapter.gates["v2"] = gate = asyncio.Event()
    slow = asyncio.create_task(_media(adapter, 2, "voice", origin="Bob"))
    # The admitted download outlives the admission window: its reservation keeps the burst open.
    await async_wait_until(lambda: time.time() > batch.admission_end + 0.05, timeout=2)
    assert not adapter.seen and forward_ingress(adapter).reservations
    gate.set()
    await slow
    await _media(adapter, 3, "voice", origin="Alice")
    await _settle(adapter)
    assert len(adapter.seen) == 1
    turn = adapter.seen[0]
    assert turn.message_type == MessageType.VOICE
    assert turn.media_types == ["audio/ogg"] * 3 and turn.media_stt_input == [True] * 3
    assert turn.text.index("From: Alice") < turn.text.index("From: Bob") < turn.text.rindex("From: Alice")
    assert not forward_ingress(adapter).reservations


@pytest.mark.asyncio
@pytest.mark.parametrize("album", [None, "alb"])
async def test_comment_then_forwarded_photo_burst_is_one_turn(adapter, album):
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
async def test_a_late_photo_in_a_pending_burst_buffer_stays_out_of_the_turn(adapter, monkeypatch):
    # R1 #1: the cutoff applies per physical message, not to the buffer head's arrival.
    monkeypatch.setattr(telegram_forward, "ADMISSION_SECONDS", MEDIA_DELAY)
    adapter._media_batch_delay_seconds = 0.6  # the photo burst buffer outlives the admission window
    await _media(adapter, 1, "voice", origin="Voice")
    batch = _batch(adapter)
    await _media(adapter, 2, "photo", origin="Photo")  # inside the window, still buffered
    await async_wait_until(lambda: time.time() > batch.admission_end + 0.05, timeout=2)
    await _media(adapter, 3, "photo")  # plain photo after the cutoff joins the same burst buffer
    await _settle(adapter, 2)
    first, second = adapter.seen
    assert [t.split("/")[0] for t in first.media_types] == ["audio", "image"]
    assert "From: Photo" in first.text
    assert len(second.media_urls) == 1 and "Forwarded" not in second.text


def test_split_keeps_an_album_whole_and_cuts_single_messages():
    def part(mid, at, album=None):
        event = MessageEvent(text=f"m{mid}", message_id=str(mid), raw_message=SimpleNamespace(media_group_id=album))
        event._received_at = at
        return event
    head = part(1, 10.0, "alb")
    record_ingress_parts(head, part(2, 12.0, "alb"))
    record_ingress_parts(head, part(3, 12.5))
    inside, late = split_at_cutoff(head, 11.0)
    assert [p.message_id for p in inside.__dict__["_telegram_ingress_parts"]] == ["1", "2"]
    assert late.message_id == "3"


@pytest.mark.asyncio
async def test_forwarded_text_absorbed_by_a_plain_photo_keeps_its_origin(adapter):
    # R1 #2a: the text-then-media pairing must not drop the comment's own forward origin.
    await _text(adapter, 1, "look at this", origin="Author")
    await _media(adapter, 2, "photo")
    await _settle(adapter)
    assert len(adapter.seen) == 1
    turn = adapter.seen[0]
    assert turn.text.startswith("[Forwarded message | From: Author")
    assert "look at this" in turn.text and len(turn.media_urls) == 1


@pytest.mark.asyncio
async def test_origin_line_precedes_a_captionless_forwarded_document(adapter):
    # R1 #2b: comment first, then the origin line, then the forwarded document's inlined text.
    await _text(adapter, 1, "my take")
    await _media(adapter, 2, "document", origin="Source")
    await _settle(adapter)
    turn = adapter.seen[0]
    text = turn.text
    assert text.index("my take") < text.index("[Forwarded message | From: Source") < text.index("[Content of note.txt]")
    assert turn.media_text_inlined == [True]


def _media_event(mid, mtype, mime):
    return MessageEvent(text="", message_type=mtype, message_id=str(mid), media_urls=[f"/{mid}"], media_types=[mime])


def test_mixed_burst_keeps_voice_on_stt_and_document_first_does_not_hide_it():
    # R1 #3: the turn's single message_type must not route a voice note to the audio-file path.
    turn = merge_forward_burst([_media_event(1, MessageType.DOCUMENT, "application/pdf"),
                                _media_event(2, MessageType.VOICE, "audio/ogg")])
    assert turn.message_type == MessageType.VOICE
    _image, stt, files, _video = GatewayInboundMixin._classify_inbound_media(turn, False)
    assert stt == ["/2"] and files == []


def _classify(event):
    _image, stt, files, _video = GatewayInboundMixin._classify_inbound_media(event, False)
    return stt, files


@pytest_asyncio.fixture
async def native(tmp_path, monkeypatch):
    """A runner with a native admission authority and a Telegram adapter; ``make(paths)`` builds a
    Telegram event whose attachments are real local files (capture copies their bytes)."""
    from gateway.config import GatewayConfig, Platform
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from persistence_assembly import close_stores_under
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "7")
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="123:test"))
    runner.adapters = {Platform.TELEGRAM: adapter}
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="forward-stt")

    def make(names, **kw):
        paths = []
        for name in names:
            path = tmp_path / name
            path.write_bytes(name.encode())
            paths.append(str(path))
        event = adapter._build_message_event(_update(9, text="burst").message, MessageType.TEXT)
        event.media_urls = paths
        for key, value in kw.items():
            setattr(event, key, value)
        return event
    try:
        yield runner, make
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


async def _round_trip(runner, event):
    import json
    from gateway.session_envelope import prepare_native, restore_native
    payload = json.loads(json.dumps(await prepare_native(runner, event)))
    return payload["native_text_v1"]["event"], restore_native(payload, runner)


@pytest.mark.asyncio
async def test_mixed_burst_stt_intent_survives_native_admission_and_replay(native):
    # R2: an audio upload + a forwarded voice note, through the real envelope and the real STT selector.
    runner, make = native
    upload, voice = make(["song.mp3"]), make(["note.ogg"])
    upload.message_type, upload.media_types = MessageType.AUDIO, ["audio/mpeg"]
    voice.message_type, voice.media_types, voice.message_id = MessageType.VOICE, ["audio/ogg"], "10"
    turn = merge_forward_burst([upload, voice])
    assert turn.media_stt_input == [False, True] and turn.message_type == MessageType.VOICE
    stored, restored = await _round_trip(runner, turn)
    assert stored["media_stt_input"] == [False, True]
    assert restored.media_stt_input == [False, True]
    stt, files = _classify(restored)
    assert stt == [restored.media_urls[1]] and files == [restored.media_urls[0]]


@pytest.mark.asyncio
async def test_all_false_vector_and_legacy_rows_keep_their_meaning(native):
    runner, make = native
    files_only = make(["a.mp3", "b.mp3"], message_type=MessageType.VOICE, media_types=["audio/mpeg"] * 2,
                      media_stt_input=[False, False])
    stored, restored = await _round_trip(runner, files_only)
    assert stored["media_stt_input"] == [False, False] and restored.media_stt_input == [False, False]
    assert _classify(restored) == ([], restored.media_urls)
    legacy = make(["v.ogg"], message_type=MessageType.VOICE, media_types=["audio/ogg"])
    stored, restored = await _round_trip(runner, legacy)
    assert "media_stt_input" not in stored and restored.media_stt_input is None  # key absent: legacy row
    assert _classify(restored) == (restored.media_urls, [])
    upload = make(["u.mp3"], message_type=MessageType.AUDIO, media_types=["audio/mpeg"])
    assert _classify(upload) == ([], upload.media_urls)  # a standalone audio upload stays a file


@pytest.mark.asyncio
async def test_dropping_a_remote_url_keeps_stt_flags_on_their_attachments(native):
    runner, make = native
    event = make(["kept.ogg"], message_type=MessageType.VOICE, media_types=["audio/mpeg", "audio/ogg"],
                 media_stt_input=[False, True])
    event.media_urls = ["https://example.com/gone.mp3", *event.media_urls]
    stored, restored = await _round_trip(runner, event)
    assert stored["media_types"] == ["audio/ogg"] and stored["media_stt_input"] == [True]
    assert _classify(restored) == (restored.media_urls, [])


@pytest.mark.asyncio
async def test_a_misaligned_stt_vector_is_refused(native):
    from gateway.session_envelope import prepare_native
    from persistence.core.errors import AuthorityRefusal
    runner, make = native
    event = make(["x.ogg"], message_type=MessageType.VOICE, media_types=["audio/ogg"], media_stt_input=[True, False])
    with pytest.raises(AuthorityRefusal):
        await prepare_native(runner, event)


def test_extend_media_keeps_stt_flags_aligned():
    turn = merge_forward_burst([_media_event(1, MessageType.AUDIO, "audio/mpeg"),
                                _media_event(2, MessageType.VOICE, "audio/ogg")])
    turn.extend_media(_media_event(3, MessageType.PHOTO, "image/jpeg"))  # a later base burst merge
    assert turn.media_stt_input == [False, True, None]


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
@pytest.mark.parametrize("media", ["document", "voice"])
async def test_size_rejected_media_is_never_reserved(adapter, media):
    # R1 #6: the reservation seam sits before the size checks; the size gate runs in the seam itself.
    adapter._max_doc_bytes = 3
    at_rejection = []
    adapter._note_instead_of_media = lambda event, note: at_rejection.append(
        dict(forward_ingress(adapter).reservations)) or TelegramAdapter._note_instead_of_media(event, note)
    await _media(adapter, 1, media, size=5)
    assert at_rejection == [{}]
    assert not adapter.fetched and not forward_ingress(adapter).reservations
    await _media(adapter, 2, media, size=2)  # accepted: reserved while its download runs
    assert adapter.fetched and adapter.fetched[0]


@pytest.mark.asyncio
async def test_guest_and_internal_routing_bypass_an_open_burst(adapter):
    await _open_burst(adapter)
    guest = adapter._build_message_event(_update(2, text="guest ask").message, MessageType.TEXT)
    guest.guest_mode_invocation = True
    guest.session_key_override = "guest:query:1"
    routed = adapter._build_message_event(_update(3, text="internal").message, MessageType.TEXT)
    routed.metadata = {"gateway_session_key": adapter._event_session_key(routed)}
    for event in (guest, routed):
        await adapter.handle_message(event)
    assert adapter.seen == [guest, routed]  # straight through, untouched, not behind the burst
    assert guest.session_key_override == "guest:query:1"
    await _settle(adapter, 3)
    assert "Author" in adapter.seen[2].text and "guest ask" not in adapter.seen[2].text


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["restart gateway", "/restart"])
async def test_gateway_controls_are_never_absorbed_into_a_burst(adapter, text):
    # R1 #4a: base coerces the plaintext phrase to /restart only if it reaches its seam alone.
    await _open_burst(adapter)
    control = adapter._build_message_event(_update(2, text=text).message, MessageType.TEXT)
    await adapter.handle_message(control)
    assert adapter.seen == [control] and control.get_command() == "restart"
    await _settle(adapter, 2)
    assert "restart" not in adapter.seen[1].text


def _barrier(adapter, monkeypatch, where, ids):
    """Suspend the listed message ids inside the real ``BasePlatformAdapter.handle_message``: in its async
    topic recovery (``asyncio.to_thread``) or in ``burst_gate``, the two awaits before admission."""
    import threading
    import gateway.session_ingress_burst as burst
    loop = asyncio.get_running_loop()
    state = SimpleNamespace(entered=asyncio.Event(), events=[], thread_release=threading.Event(),
                            loop_release=asyncio.Event())
    state.release = lambda: (state.thread_release.set(), state.loop_release.set())
    if where == "recovery":
        adapter._topic_recovery_fn = object()  # base recovers DM topics off-loop only when a recovery hook exists

        def recovery(event):
            if threading.current_thread() is not threading.main_thread() and event.message_id in ids:
                state.events.append(event)
                loop.call_soon_threadsafe(state.entered.set)
                state.thread_release.wait(5)
        adapter._apply_topic_recovery = recovery
    else:
        original = burst.burst_gate

        async def gate(owner, event, session_key):
            if event.message_id in ids:
                state.events.append(event)
                state.entered.set()
                await state.loop_release.wait()
            return await original(owner, event, session_key)
        monkeypatch.setattr(burst, "burst_gate", gate)
    return state


async def _suspend(adapter, monkeypatch, where, item):
    """Open a burst and suspend its sealed turn (``item="sealed"``) or the input queued behind it
    (``"late"``, already popped from the burst) inside the base seam. Returns (batch, barrier, busy)."""
    barrier = _barrier(adapter, monkeypatch, where, {"1"} if item == "sealed" else {"2"})
    busy = []

    async def while_active(event, _key):
        busy.append(event)
    adapter._handle_message_while_active = while_active
    batch = await _open_burst(adapter)
    if item == "late":
        late = adapter._build_message_event(_update(2, text="later").message, MessageType.TEXT)
        late._received_at = time.time() + 5  # after the window: queued behind the burst
        await adapter.handle_message(late)
    await asyncio.wait_for(barrier.entered.wait(), 3)
    return batch, barrier, busy


@pytest.mark.asyncio
@pytest.mark.parametrize("where", ["recovery", "burst_gate"])
@pytest.mark.parametrize("item", ["sealed", "late"])
async def test_accepted_reset_revokes_a_suspended_burst_item(adapter, monkeypatch, where, item):
    # R2 #4b: an accepted /stop while the item waits in the base seam admits nothing.
    batch, barrier, busy = await _suspend(adapter, monkeypatch, where, item)
    held = barrier.events[-1]
    adapter._discard_text_debounce(batch.session_key)  # what base runs once it accepts /stop, /new, /reset
    barrier.release()
    await async_wait_until(lambda: batch.task.done(), timeout=3)
    assert held not in adapter.seen and held._gateway_accepted is False
    assert not busy and not adapter._pending_messages
    assert [e.message_id for e in adapter.seen] == ([] if item == "sealed" else ["1"])


@pytest.mark.asyncio
@pytest.mark.parametrize("where", ["recovery", "burst_gate"])
@pytest.mark.parametrize("item", ["sealed", "late"])
async def test_refused_reset_leaves_the_suspended_item_valid(adapter, monkeypatch, where, item):
    batch, barrier, _busy = await _suspend(adapter, monkeypatch, where, item)  # refused: base never discards
    held = barrier.events[-1]
    barrier.release()
    await async_wait_until(lambda: batch.task.done(), timeout=3)
    assert adapter.seen[-1] is held and held._gateway_accepted is True


@pytest.mark.asyncio
@pytest.mark.parametrize("where", ["recovery", "burst_gate"])
async def test_input_after_an_accepted_reset_is_delivered_while_cleanup_runs(adapter, monkeypatch, where):
    batch, barrier, _busy = await _suspend(adapter, monkeypatch, where, "sealed")
    adapter._discard_text_debounce(batch.session_key)
    await _text(adapter, 5, "after reset")  # sent while the revoked burst still waits in the seam
    await async_wait_until(lambda: adapter.seen, timeout=3)
    barrier.release()
    await async_wait_until(lambda: batch.task.done(), timeout=3)
    assert [e.text for e in adapter.seen] == ["after reset"]


@pytest.mark.asyncio
async def test_restart_settlement_joins_an_open_burst(adapter):
    # R1 #5: the text flush that opens a burst hands off to a forward task settlement must await.
    await _text(adapter, 1, "post", origin="Author")
    await adapter._settle_delayed_inbound()
    assert len(adapter.seen) == 1 and "post" in adapter.seen[0].text
    assert not adapter.holds_unadmitted_input()


@pytest.mark.asyncio
async def test_input_after_the_window_waits_behind_the_burst(adapter):
    await _open_burst(adapter)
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
    task = (await _open_burst(adapter)).task
    await adapter._cancel_pending_delivery_tasks()
    assert task.done() and not forward_ingress_holds_input(adapter)
    assert [e.text for e in adapter._held_inbound_events] == ["post"]
    assert not adapter.seen


@pytest.mark.asyncio
async def test_permanent_fatal_teardown_discards(adapter):
    await _open_burst(adapter)
    adapter._is_permanent_fatal = lambda: True
    await close_forward_ingress(adapter)
    assert not forward_ingress_holds_input(adapter) and not adapter._held_inbound_events


@pytest.mark.asyncio
async def test_reset_boundary_drops_the_collecting_burst(adapter):
    batch = await _open_burst(adapter)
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
