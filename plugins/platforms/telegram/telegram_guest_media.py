"""Outbound media for one-bubble Telegram guest replies.

Inline edits cannot upload files. Cache photos, videos and documents in the
invoking, explicitly DM-authorized user's private chat, delete the silent
staging message, then use its file_id. Never use the opaque origin group or a
metadata-supplied target.
"""

import asyncio
import json
import logging
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote, urlsplit

from gateway.platforms.base import SendResult, utf16_len

from gateway.run_telegram_guest import guest_private_context_allowed

logger = logging.getLogger(__name__)
MAX_QUERIES = 256
MAX_PHOTOS = 10
MAX_TEXT = 32768
# Rich block / InputMedia kind for each staged attachment.
KINDS = ("photo", "video", "document")


@dataclass
class GuestMediaState:
    caller_user_id: str | None = None
    text: str = ""
    photos: list[str] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)
    # Parallel to ``photos``: Telegram media kind of each cached file_id.
    kinds: list[str] = field(default_factory=list)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    rich_unavailable: bool = False


def guest_media_state(adapter, query_id):
    cache = getattr(adapter, "_guest_media_states", None)
    if cache is None:
        cache = adapter._guest_media_states = OrderedDict()
    if query_id not in cache:
        cache[query_id] = GuestMediaState()
    cache.move_to_end(query_id)
    while len(cache) > MAX_QUERIES:
        cache.popitem(last=False)
    return cache[query_id]


def remember_guest_text(adapter, query_id, text):
    # Bound memory even when an upstream caller provides oversized content.
    state = guest_media_state(adapter, query_id)
    state.text = text.strip()[:MAX_TEXT]


def _staging_user(adapter, state):
    user = state.caller_user_id
    if not user or not re.fullmatch(r"[1-9][0-9]*", user):
        return None
    if adapter._is_sender_authorized(user, chat_type="dm", chat_id=user) is not True:
        return None
    return int(user)


async def _delete_staged_message(adapter, user, message_id):
    from telegram.error import TelegramError

    try:
        await adapter._bot.delete_message(chat_id=user, message_id=message_id)
    except TelegramError as exc:
        # Keep a staged file_id usable when Telegram refuses the cleanup.
        logger.warning("Guest staging cleanup failed in authorized caller DM (%s)", type(exc).__name__)


async def _cache_photo(adapter, user, source, *, local=False):
    handle = await asyncio.to_thread(open, source, "rb") if local else None
    try:
        message = await adapter._bot.send_photo(
            chat_id=user,
            photo=handle if local else source,
            disable_notification=True,
            read_timeout=60,
        )
        try:
            if not message.photo:
                raise ValueError("Telegram staging returned no photo")
            return message.photo[-1].file_id
        finally:
            await _delete_staged_message(adapter, user, message.message_id)
    finally:
        if handle:
            handle.close()


async def _cache_file(adapter, user, path, kind, name=None):
    """Stage a local non-photo file in the caller DM; return its file_id."""
    with await asyncio.to_thread(open, path, "rb") as handle:
        if kind == "video":
            message = await adapter._bot.send_video(
                chat_id=user, video=handle, disable_notification=True,
                read_timeout=120,
            )
        else:
            message = await adapter._bot.send_document(
                chat_id=user, document=handle, filename=name,
                disable_notification=True,
                # Keep it a plain file so the rich block type stays "document".
                disable_content_type_detection=True, read_timeout=120,
            )
    try:
        media = getattr(message, kind, None) or getattr(message, "document", None)
        file_id = getattr(media, "file_id", None)
        if not file_id:
            raise ValueError(f"Telegram staging returned no {kind}")
        if media is getattr(message, "document", None):
            kind = "document"
        return kind, file_id
    finally:
        await _delete_staged_message(adapter, user, message.message_id)


def _kinds(state):
    # Older states (and tests) may only fill ``photos``.
    return state.kinds + ["photo"] * (len(state.photos) - len(state.kinds))


def _input_media(kind, media, caption):
    from telegram import InputMediaDocument, InputMediaPhoto, InputMediaVideo

    cls = {"photo": InputMediaPhoto, "video": InputMediaVideo}.get(kind, InputMediaDocument)
    return cls(media=media, caption=caption or None)


async def _render(adapter, inline_id, state):
    blocks = []
    if state.text:
        blocks.append({"type": "paragraph", "text": state.text})
    kinds = _kinds(state)
    for photo, label, kind in zip(state.photos, state.labels, kinds):
        blocks.append({"type": kind, kind: {"type": kind, "media": photo}})
        if label:
            blocks.append({"type": "paragraph", "text": label})
    # Explicit URL fetching isn't allowed in rich inline edits; URLs need a
    # cached file_id. editMessageMedia does accept a URL for a single photo.
    rich_possible = not any(urlsplit(photo).scheme for photo in state.photos)
    caption = "\n\n".join(filter(None, [state.text, state.labels[0]]))
    # One attachment with a short caption can use a native media edit.
    prefer_native_edit = len(state.photos) == 1 and utf16_len(caption) <= 1024
    if rich_possible and not state.rich_unavailable and not prefer_native_edit:
        try:
            response = await adapter._raw_edit_inline_message_text(
                inline_id, {"rich_message": json.dumps({"blocks": blocks})}
            )
            return SendResult(success=True, message_id=inline_id, raw_response=response)
        except Exception as exc:
            if "not modified" in str(exc).lower():
                return SendResult(success=True, message_id=inline_id)
            unsupported = (
                "rich_message" in str(exc).lower()
                and "not supported" in str(exc).lower()
            )
            if adapter._is_guest_inline_message_invalid_error(exc) or not (
                unsupported or adapter._is_rich_fallback_error(exc)
            ):
                raise
            state.rich_unavailable = True
    if len(state.photos) > 1:
        caption += (
            f"\n\nПоказано 1 из {len(state.photos)} вложений: Telegram не поддерживает "
            "несколько вложений в этом гостевом ответе. Для остальных попросите отправку в личном чате."
        )
    if utf16_len(caption) > 1024:
        raise ValueError(
            "Guest media caption exceeds 1024 characters; rich inline media required"
        )
    response = await adapter._raw_bot_api_post(
        "editMessageMedia",
        {
            "inline_message_id": inline_id,
            "media": _input_media(kinds[0], state.photos[0], caption),
        },
    )
    return SendResult(success=True, message_id=inline_id, raw_response=response)


async def edit_guest_media_text(adapter, inline_id, text, *, finalize):
    """Return None for a plain-text bubble; otherwise never erase its photos."""
    query_id = next(
        (
            q
            for q, value in adapter._guest_inline_message_ids.items()
            if value == inline_id
        ),
        None,
    )
    if query_id is None:
        return None
    state = guest_media_state(adapter, query_id)
    async with state.lock:
        if not state.photos:
            if finalize:
                remember_guest_text(adapter, query_id, text)
            return None
        if not finalize:
            return SendResult(success=True, message_id=inline_id)
        previous_text = state.text
        remember_guest_text(adapter, query_id, text)
        try:
            return await _render(adapter, inline_id, state)
        except Exception as exc:  # health: allow BLE001 -- restore the prior caption after any rendering or raw API failure
            if "not modified" in str(exc).lower():
                return SendResult(success=True, message_id=inline_id)
            state.text = previous_text
            return SendResult(success=False, error=adapter_error(exc))


async def send_guest_file(adapter, query_id, path, caption=None, kind="document", name=None):
    """Attach a local video/document to the guest inline bubble."""
    inline_id = adapter._guest_inline_message_ids.get(query_id)
    if not inline_id:
        return SendResult(success=False, error="Guest file requires an inline reply target")
    state = guest_media_state(adapter, query_id)
    async with state.lock:
        old = list(state.photos), list(state.labels), list(state.kinds)
        try:
            if len(state.photos) >= MAX_PHOTOS:
                raise ValueError("Guest attachment limit exceeded")
            user = _staging_user(adapter, state)
            if user is None:
                raise ValueError("Local guest file requires an authorized caller DM")
            state.kinds = _kinds(state)
            kind, file_id = await _cache_file(
                adapter, user, str(path), kind if kind in KINDS else "document", name
            )
            state.photos.append(file_id)
            state.kinds.append(kind)
            state.labels.append(str(caption or "")[:1024])
            return await _render(adapter, inline_id, state)
        except Exception as exc:  # health: allow BLE001 -- roll back staged state on upload or edit failure without logging filenames
            if "not modified" in str(exc).lower():
                return SendResult(success=True, message_id=inline_id)
            state.photos, state.labels, state.kinds = old
            return SendResult(success=False, error=adapter_error(exc))


def adapter_error(exc):
    # Errors can contain a private filename, bot URL/token, or upload details.
    logger.warning("Guest media delivery failed (%s)", type(exc).__name__)
    return "Guest media delivery failed; try the bot's private chat"


async def send_guest_image_file(adapter, query_id, path, caption=None):
    absolute_path = await asyncio.to_thread(Path(path).absolute)
    return await send_guest_images(adapter, query_id, [(absolute_path.as_uri(), caption)])


async def send_guest_images(adapter, query_id, images):
    inline_id = adapter._guest_inline_message_ids.get(query_id)
    if not inline_id:
        return SendResult(
            success=False, error="Guest image requires an inline reply target"
        )
    state = guest_media_state(adapter, query_id)
    async with state.lock:
        old_photos, old_labels = list(state.photos), list(state.labels)
        state.kinds = _kinds(state)
        old_kinds = list(state.kinds)
        try:
            if len(state.photos) + len(images) > MAX_PHOTOS:
                raise ValueError("Guest photo limit exceeded")
            user = _staging_user(adapter, state)
            for source, label in images:
                source = str(source)
                if source.startswith("file://"):
                    if user is None:
                        raise ValueError(
                            "Local guest image requires an authorized caller DM"
                        )
                    photo = await _cache_photo(
                        adapter, user, unquote(source[7:]), local=True
                    )
                elif urlsplit(source).scheme:
                    from utils.url_safety import is_safe_url

                    if not is_safe_url(source):
                        raise ValueError("Unsafe guest image URL")
                    photo = (
                        await _cache_photo(adapter, user, source) if user else source
                    )
                elif re.fullmatch(r"[A-Za-z0-9_-]+", source):
                    photo = source
                else:
                    raise ValueError("Invalid Telegram photo file_id")
                state.photos.append(photo)
                state.kinds.append("photo")
                state.labels.append(str(label or "")[:1024])
            return await _render(adapter, inline_id, state)
        except Exception as exc:  # health: allow BLE001 -- roll back the batch on upload or edit failure without logging sources
            if "not modified" in str(exc).lower():
                return SendResult(success=True, message_id=inline_id)
            state.photos, state.labels, state.kinds = old_photos, old_labels, old_kinds
            return SendResult(success=False, error=adapter_error(exc))


def guest_context_card(adapter, guest_context):
    caller = (
        guest_context.caller_user_name
        or guest_context.caller_user_id
        or "unknown caller"
    )
    chat = (
        guest_context.caller_chat_name
        or guest_context.caller_chat_id
        or "an opaque Telegram chat"
    )
    private_context = guest_private_context_allowed(adapter.config.extra, guest_context.caller_user_id)
    if private_context:
        privacy = (
            "The caller is the verified owner. Owner-private context is enabled: use memory, "
            "session history and skills as in a private DM. The reply is visible to the origin "
            "chat, so never reveal credentials or secrets."
        )
    else:
        privacy = "Do not expose owner-private memory or personal data."
    scope_hint = (
        "- Keep the answer concise and self-contained; do the task here instead of redirecting "
        "the owner to a private DM."
        if private_context
        else "- Keep the answer concise and self-contained; ask for a private DM when the task "
        "needs private files, system access, or many steps."
    )
    return (
        "[Telegram Guest Mode]\n"
        f"- Caller: {caller}\n"
        f"- Origin chat: {chat}\n"
        "- This reply is visible to the origin chat.\n"
        f"- {privacy}\n"
        "- For drawing or diagram requests, use an available rendering/image tool to create a PNG "
        "and include MEDIA:<absolute PNG path> in your final answer with a brief explanation; "
        "do not substitute only source code or an ASCII diagram.\n"
        f"{scope_hint}"
    )
