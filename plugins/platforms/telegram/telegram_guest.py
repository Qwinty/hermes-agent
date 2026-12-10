"""Telegram Bot API guest queries: opaque delivery targets and stable conversation lanes."""
from __future__ import annotations

import dataclasses
import functools
import hashlib
import inspect
import html as _html
import json
import logging
from collections import OrderedDict
from datetime import datetime, UTC
from functools import partial
from pathlib import PurePosixPath
from types import SimpleNamespace
from typing import Any, Optional

from gateway.authz_mixin import _coerce_allow_set
from gateway.platforms.base import MessageEvent, MessageType, SendResult, cache_media_bytes_async, utf16_len
from .telegram_entities import expand_link_entities
from .telegram_guest_media import (
    edit_guest_media_text, guest_context_card, guest_media_state, remember_guest_text, send_guest_file, send_guest_image_file,
    send_guest_images)
from .telegram_intake import GUEST_UPDATE_TYPE, guest_payload_from_update
from .telegram_live_gates import refresh_telegram_gates
from .telegram_media_fetch import fetch_telegram_file, local_root

logger = logging.getLogger(__name__)
_MAX_GUEST_REFS = 1024
_TELEGRAM_GUEST_CHAT_PREFIX = "guest:"


@dataclasses.dataclass(frozen=True)
class TelegramGuestContext:
    guest_query_id: str
    message: Any
    caller_user_id: Optional[str] = None
    caller_user_name: Optional[str] = None
    caller_chat_id: Optional[str] = None
    caller_chat_name: Optional[str] = None


class TelegramGuestMixin:
    def _init_telegram_guest(self) -> None:
        self._guest_inline_message_ids: OrderedDict[str, str] = OrderedDict()
        self._guest_session_keys_by_ref: OrderedDict[tuple[str, str | None, str, str], str] = OrderedDict()
        self._guest_session_keys_by_query: OrderedDict[str, tuple[str, str | None, str]] = OrderedDict()

    @staticmethod
    def _remember_guest_ref(cache: OrderedDict, key, value) -> None:
        cache[key] = value
        cache.move_to_end(key)
        if len(cache) > _MAX_GUEST_REFS:
            cache.popitem(last=False)

    @classmethod
    def _allowed_update_types(cls) -> list[Any]:
        from .adapter import Update
        updates = list(getattr(Update, "ALL_TYPES", []) or [])
        if GUEST_UPDATE_TYPE not in {str(item) for item in updates}:
            updates.append(GUEST_UPDATE_TYPE)
        return updates

    def _guest_update_handler(self) -> Any:
        """Group-0 handler that claims only guest updates (PTB maps them onto ``effective_message``)."""
        from .adapter import TypeHandler, Update

        class GuestUpdateHandler(TypeHandler):
            def check_update(self, update: object) -> bool:
                return bool(super().check_update(update)) and guest_payload_from_update(update) is not None
        return GuestUpdateHandler(Update, self._handle_guest_update)

    def guest_footer_text(self, chat_id: str, footer: str) -> str:
        """A footer-only send would replace the one inline bubble: keep its final text above the footer."""
        query_id = self._guest_query_id_from_chat_id(chat_id)
        text = guest_media_state(self, query_id).text if query_id else ""
        return f"{text}\n\n{footer}" if text else footer

    @classmethod
    def _guest_query_id_from_chat_id(cls, chat_id: str) -> Optional[str]:
        text = str(chat_id or "")
        if text.startswith(_TELEGRAM_GUEST_CHAT_PREFIX):
            return text[len(_TELEGRAM_GUEST_CHAT_PREFIX):] or None
        return None

    @classmethod
    def _guest_message_api_value(cls, message: Any, key: str) -> Optional[str]:
        if message is None:
            return None
        api_kwargs = getattr(message, "api_kwargs", None) or {}
        value = getattr(message, key, None) or api_kwargs.get(key)
        return str(value) if value else None

    def _guest_scope_for_context(self, guest_context: TelegramGuestContext) -> str:
        chat = getattr(guest_context.message, "chat", None)
        return (
            str(guest_context.caller_chat_id or "").strip()
            or str(getattr(chat, "id", "") or "").strip()
            or str(guest_context.caller_user_id or "").strip()
            or "unknown"
        )

    def _guest_session_key_for_context(self, guest: TelegramGuestContext) -> str:
        scope = self._guest_scope_for_context(guest)
        caller = guest.caller_user_id
        if cached := self._guest_session_keys_by_query.get(guest.guest_query_id):
            if cached[:2] == (scope, caller):
                return cached[2]
        reply = getattr(guest.message, "reply_to_message", None)
        refs = [
            (kind, str(value)) for kind, value in (
                ("query", self._guest_message_api_value(reply, "guest_query_id")),
                ("inline", self._guest_message_api_value(reply, "inline_message_id")),
                ("message", getattr(reply, "message_id", None)),
            ) if value is not None
        ]
        for kind, value in refs:
            if key := self._guest_session_keys_by_ref.get((scope, caller, kind, value)):
                return key
        kind, root = refs[0] if refs else ("query", guest.guest_query_id)
        identity = json.dumps([scope, caller, kind, root], ensure_ascii=True)
        return f"telegram:guest-session:{hashlib.sha256(identity.encode()).hexdigest()}"

    def _record_guest_session_refs(self, guest: TelegramGuestContext, session_key: str) -> None:
        scope, caller = self._guest_scope_for_context(guest), guest.caller_user_id
        query = guest.guest_query_id
        self._remember_guest_ref(self._guest_session_keys_by_query, query, (scope, caller, session_key))
        for kind, value in (("query", query), ("message", guest.message.message_id)):
            if value is not None:
                self._remember_guest_ref(self._guest_session_keys_by_ref, (scope, caller, kind, str(value)), session_key)

    def _record_guest_inline_id(self, query_id: str, inline_id: str) -> None:
        self._remember_guest_ref(self._guest_inline_message_ids, query_id, inline_id)
        if cached := self._guest_session_keys_by_query.get(query_id):
            scope, caller, key = cached
            self._remember_guest_ref(self._guest_session_keys_by_ref, (scope, caller, "inline", inline_id), key)

    @staticmethod
    def _guest_inline_message_id_from_response(response: Any) -> Optional[str]:
        if isinstance(response, dict):
            value = response.get("inline_message_id")
        else:
            value = getattr(response, "inline_message_id", None)
        return str(value) if value is not None else None

    @staticmethod
    def _is_guest_inline_message_invalid_error(error: Any) -> bool:
        text = str(error or "").lower()
        return any(marker in text for marker in (
            "message_id_invalid", "message id invalid", "message to edit not found", "invalid inline message identifier",
        ))

    async def _raw_bot_api_post(self, method: str, data: dict[str, Any]) -> Any:
        if not self._bot:
            raise RuntimeError("Telegram bot is not connected")
        post = getattr(self._bot, "_post", None)
        if not callable(post):
            raise RuntimeError("python-telegram-bot raw _post API is not available")
        return await post(method, data=data)

    def _guest_rich_eligible(self, content: str) -> bool:
        """Rich eligibility for guest replies (answerGuestQuery / inline edits).

        Guest replies go through raw ``_post`` rather than ``do_api_request``,
        so the bot-capability check is not required here; everything else
        mirrors :meth:`_rich_eligible`.
        """
        return bool(
            self._rich_delivery_enabled()
            and not getattr(self, "_rich_send_disabled", False)
            and content
            and content.strip()
            and self._needs_rich_rendering(content)
            and not self._has_telegram_desktop_details_math_crash_shape(content)
            and (self._allow_cjk_rich_messages or not self._has_telegram_desktop_cjk_rich_garble_shape(content))
            and self._content_fits_rich_limits(content)
        )

    def _guest_article_result(
        self, guest_query_id: str, message_text: str, *, format_markdown: bool = True,
        rich: bool = False,
    ) -> dict[str, Any]:
        if rich:
            # Bot API 10.1: InputRichMessageContent renders tables/task
            # lists/details/math natively in the guest reply.
            message_content: dict[str, Any] = {
                "rich_message": self._rich_message_payload(message_text),
            }
        else:
            message_content = {
                "message_text": self.format_message(message_text) if format_markdown else message_text,
                "disable_web_page_preview": self._disable_link_previews,
            }
            if format_markdown:
                message_content["parse_mode"] = "MarkdownV2"
        return {
            "type": "article",
            "id": f"hermes-{abs(hash((guest_query_id, message_text))) & 0xffffffff:x}",
            "title": "Hermes",
            "input_message_content": message_content,
        }

    async def _raw_answer_guest_query(self, query_id: str, result: dict[str, Any]) -> SendResult:
        response = await self._raw_bot_api_post(
            "answerGuestQuery", {"guest_query_id": query_id, "result": json.dumps(result)},
        )
        inline_id = self._guest_inline_message_id_from_response(response)
        if not inline_id:
            return SendResult(success=False, error="Telegram did not return a guest inline message ID")
        self._record_guest_inline_id(query_id, inline_id)
        return SendResult(success=True, message_id=inline_id, raw_response=response)

    async def _raw_edit_inline_message_text(
        self, inline_message_id: str, data: dict[str, Any],
    ) -> Any:
        return await self._raw_bot_api_post(
            "editMessageText", {"inline_message_id": inline_message_id, **data},
        )

    async def _answer_guest_query(self, query_id: str, content: str) -> SendResult:
        text = content.strip()
        try:
            if self._guest_rich_eligible(text):
                try:
                    return await self._raw_answer_guest_query(query_id, self._guest_article_result(query_id, text, rich=True))
                except Exception as exc:
                    if not self._is_rich_fallback_error(exc):
                        raise
            chunks = self.truncate_message(text, self.MAX_MESSAGE_LENGTH, len_fn=utf16_len)
            text = chunks[0] if chunks else text
            try:
                return await self._raw_answer_guest_query(query_id, self._guest_article_result(query_id, text))
            except Exception as exc:
                if not self._is_bad_request_error(exc) or not any(
                        marker in str(exc).lower() for marker in ("parse", "markdown", "entities")):
                    raise
            return await self._raw_answer_guest_query(
                query_id, self._guest_article_result(query_id, text, format_markdown=False))
        except Exception as exc:  # health: allow BLE001 -- return a safe failure across the raw Bot API boundary
            logger.warning("[%s] Guest answer failed (%s)", self.name, type(exc).__name__)
            return SendResult(success=False, error="Telegram guest answer failed")

    async def _edit_guest_inline_message(
        self, inline_message_id: str, content: str, *, finalize: bool = False,
    ) -> SendResult:
        media_result = await edit_guest_media_text(self, inline_message_id, content, finalize=finalize)
        if media_result is not None:
            return media_result
        try:
            stripped = content.strip()
            if finalize and self._guest_rich_eligible(stripped):
                rich_data: dict[str, Any] = {
                    "rich_message": json.dumps(self._rich_message_payload(stripped)),
                }
                try:
                    response = await self._raw_edit_inline_message_text(
                        inline_message_id, rich_data,
                    )
                    return SendResult(
                        success=True, message_id=inline_message_id, raw_response=response,
                    )
                except Exception as rich_error:
                    if "not modified" in str(rich_error).lower():
                        return SendResult(success=True, message_id=inline_message_id)
                    if self._is_guest_inline_message_invalid_error(rich_error):
                        raise
                    if not self._is_rich_fallback_error(rich_error):
                        raise
                    logger.debug(
                        "[%s] rich guest inline edit rejected (%s) — falling back to MarkdownV2",
                        self.name, type(rich_error).__name__,
                    )
            chunks = self.truncate_message(stripped, self.MAX_MESSAGE_LENGTH, len_fn=utf16_len)
            message_text = chunks[0] if chunks else stripped
            data: dict[str, Any] = {
                "text": self.format_message(message_text) if finalize else message_text,
            }
            if finalize:
                data["parse_mode"] = "MarkdownV2"
            if self._disable_link_previews:
                data["disable_web_page_preview"] = True
            try:
                response = await self._raw_edit_inline_message_text(inline_message_id, data)
            except Exception as format_error:
                error_text = str(format_error).lower()
                if "not modified" in error_text:
                    return SendResult(success=True, message_id=inline_message_id)
                if not finalize or self._is_guest_inline_message_invalid_error(format_error) or not self._is_bad_request_error(format_error):
                    raise
                data.pop("parse_mode", None)
                data["text"] = message_text
                response = await self._raw_edit_inline_message_text(inline_message_id, data)
            return SendResult(
                success=True, message_id=inline_message_id, raw_response=response,
            )
        except Exception as exc:  # health: allow BLE001 -- classify raw inline edit errors without logging payloads
            if "not modified" in str(exc).lower():
                return SendResult(success=True, message_id=inline_message_id)
            if self._is_guest_inline_message_invalid_error(exc):
                return SendResult(success=False, error="message_id_invalid")
            logger.warning("[%s] Guest inline edit failed (%s)", self.name, type(exc).__name__)
            return SendResult(success=False, error="Telegram guest inline edit failed")

    _GUEST_THINKING_EMOJI_ID = "5229176979856572490"

    def _guest_thinking_text(self) -> str:
        """Placeholder shown the moment a guest summon arrives ("" disables)."""
        configured = self.config.extra.get("guest_mode_thinking_text")
        if configured is None:
            return "Думаю..."
        return str(configured).strip()

    def _guest_thinking_emoji_id(self) -> str:
        """Custom emoji id prefixed to the placeholder ("" = plain ⚪️)."""
        configured = self.config.extra.get("guest_mode_thinking_emoji_id")
        if configured is None:
            return self._GUEST_THINKING_EMOJI_ID
        return str(configured).strip()

    async def _answer_guest_thinking(self, query_id: str, text: str) -> SendResult:
        """Prefer a rich custom emoji, then try HTML on a permanent rich rejection."""
        emoji_id = self._guest_thinking_emoji_id()
        if emoji_id.isascii() and emoji_id.isdigit():
            if self._rich_delivery_enabled() and not self._rich_send_disabled:
                try:
                    # Send one Markdown spelling of the emoji so it is rendered once.
                    markdown = f"![⚪️](tg://emoji?id={emoji_id}) {text}"
                    return await self._raw_answer_guest_query(
                        query_id, self._guest_article_result(query_id, markdown, rich=True))
                except Exception as exc:
                    if not self._is_rich_fallback_error(exc):
                        raise
            result = self._guest_article_result(query_id, text, format_markdown=False)
            result["input_message_content"] = {
                "message_text": f'<tg-emoji emoji-id="{emoji_id}">⚪️</tg-emoji> {_html.escape(text)}',
                "parse_mode": "HTML", "disable_web_page_preview": True,
            }
            try:
                return await self._raw_answer_guest_query(query_id, result)
            except Exception as exc:
                if not self._is_bad_request_error(exc):
                    raise
        return await self._answer_guest_query(query_id, f"⚪️ {text}")

    @staticmethod
    def _guest_api_field(data: Any, key: str, default: Any = None) -> Any:
        return data.get(key, default) if isinstance(data, dict) else getattr(data, key, default)

    @classmethod
    def _guest_api_id(cls, data: Any) -> Optional[str]:
        value = cls._guest_api_field(data, "id")
        return str(value) if value is not None else None

    @classmethod
    def _guest_api_name(cls, data: Any) -> Optional[str]:
        if data is None:
            return None
        for key in ("title", "full_name"):
            value = cls._guest_api_field(data, key)
            if value:
                return str(value)
        parts = [
            str(cls._guest_api_field(data, "first_name", "") or "").strip(),
            str(cls._guest_api_field(data, "last_name", "") or "").strip(),
        ]
        return " ".join(part for part in parts if part) or cls._guest_api_field(data, "username")

    @classmethod
    def _raw_message_to_object(cls, raw: dict[str, Any], *, depth: int = 0) -> Any:
        def namespace(data):
            return SimpleNamespace(**data) if isinstance(data, dict) else data

        chat_data = raw.get("chat") or {}
        from_data = raw.get("from") or {}
        reply_raw = raw.get("reply_to_message")
        reply = (
            cls._raw_message_to_object(reply_raw, depth=depth + 1)
            if isinstance(reply_raw, dict) and depth < 2
            else None
        )
        chat = SimpleNamespace(
            id=chat_data.get("id"),
            type=chat_data.get("type", "private"),
            title=chat_data.get("title"),
            full_name=cls._guest_api_name(chat_data),
            is_forum=bool(chat_data.get("is_forum", False)),
        )
        user = None
        if from_data:
            user = SimpleNamespace(
                id=from_data.get("id"),
                username=from_data.get("username"),
                full_name=cls._guest_api_name(from_data),
                is_bot=bool(from_data.get("is_bot", False)),
            )
        excluded = {
            "message_id", "date", "chat", "from", "text", "caption",
            "entities", "caption_entities", "message_thread_id",
            "is_topic_message", "reply_to_message", "quote", "photo",
            "voice", "audio", "document", "video", "video_note", "sticker",
        }
        return SimpleNamespace(
            message_id=raw.get("message_id"),
            date=(datetime.fromtimestamp(raw["date"], UTC) if isinstance(raw.get("date"), (int, float)) else raw.get("date") or datetime.now(UTC)),
            chat=chat,
            from_user=user,
            text=raw.get("text"),
            caption=raw.get("caption"),
            entities=[namespace(item) for item in raw.get("entities", [])],
            caption_entities=[namespace(item) for item in raw.get("caption_entities", [])],
            message_thread_id=raw.get("message_thread_id"),
            is_topic_message=bool(raw.get("is_topic_message", False)),
            reply_to_message=reply,
            quote=(SimpleNamespace(**{**quote, "entities": [namespace(e) for e in quote.get("entities", [])]})
                   if (quote := raw.get("quote")) else None),
            photo=[namespace(item) for item in raw.get("photo", [])],
            voice=namespace(raw.get("voice")),
            audio=namespace(raw.get("audio")),
            document=namespace(raw.get("document")),
            video=namespace(raw.get("video")),
            video_note=namespace(raw.get("video_note")),
            sticker=namespace(raw.get("sticker")),
            api_kwargs={key: value for key, value in raw.items() if key not in excluded},
        )

    @classmethod
    def _guest_context_from_update(cls, update: Any) -> Optional[TelegramGuestContext]:
        payload = guest_payload_from_update(update)
        if payload is None:
            return None
        message = payload if hasattr(payload, "chat") else cls._raw_message_to_object(payload)
        api_kwargs = getattr(message, "api_kwargs", None) or {}
        query_id = getattr(message, "guest_query_id", None) or api_kwargs.get("guest_query_id")
        if not query_id:
            return None
        caller_user = (
            getattr(message, "guest_bot_caller_user", None)
            or api_kwargs.get("guest_bot_caller_user")
        )
        caller_chat = (
            getattr(message, "guest_bot_caller_chat", None)
            or api_kwargs.get("guest_bot_caller_chat")
        )
        # Caller fields describe messages sent by a guest bot. A summon
        # can omit them entirely; the inbound author and chat are authoritative.
        caller_user = caller_user or getattr(message, "from_user", None)
        caller_chat = caller_chat or getattr(message, "chat", None)
        return TelegramGuestContext(
            guest_query_id=str(query_id),
            message=message,
            caller_user_id=cls._guest_api_id(caller_user),
            caller_user_name=cls._guest_api_name(caller_user),
            caller_chat_id=cls._guest_api_id(caller_chat),
            caller_chat_name=cls._guest_api_name(caller_chat),
        )

    async def _send_guest_text(self, query_id: str, text: str, *, interim: bool = False) -> SendResult:
        if inline_id := self._guest_inline_message_ids.get(query_id):
            result = await self._edit_guest_inline_message(inline_id, text, finalize=not interim)
            if result.success or not self._is_guest_inline_message_invalid_error(result.error):
                return result
            del self._guest_inline_message_ids[query_id]
        if interim:
            return SendResult(success=False, error="Telegram guest inline message unavailable")
        result = await self._answer_guest_query(query_id, text)
        if result.success:
            remember_guest_text(self, query_id, text)
        return result

    async def _send_guest_thinking_placeholder(self, guest: TelegramGuestContext) -> None:
        text = self._guest_thinking_text()
        query_id = guest.guest_query_id
        if not text or query_id in self._guest_inline_message_ids:
            return
        try:
            result = await self._answer_guest_thinking(query_id, text)
            if not result.success:
                logger.warning("[%s] Telegram guest placeholder was rejected", self.name)
        except Exception as exc:  # health: allow BLE001 -- a failed placeholder still admits the guest turn
            logger.warning("[%s] Telegram guest placeholder failed (%s)", self.name, type(exc).__name__)

    async def _handle_guest_update(self, update: Any, _context: Any) -> None:
        if guest_payload_from_update(update) is None or not self._telegram_guest_mode():
            return
        try:
            guest = self._guest_context_from_update(update)
        except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
            logger.warning("[%s] Invalid Telegram guest update", self.name)
            return
        if guest is None or not guest.caller_user_id:
            return
        chat_id = f"{_TELEGRAM_GUEST_CHAT_PREFIX}{guest.guest_query_id}"
        refresh_telegram_gates(self)
        authorized = self._is_sender_authorized(
            guest.caller_user_id, chat_type="dm", chat_id=chat_id,
            is_bot=bool(getattr(getattr(guest.message, "from_user", None), "is_bot", False)))
        if authorized is None:
            allowed = _coerce_allow_set(self.config.extra.get("allow_from"))
            authorized = bool({guest.caller_user_id, "*"} & allowed) or self._env_allowlist_decision(guest.caller_user_id)
        if authorized is not True:
            return

        message = guest.message
        text = getattr(message, "text", None) or getattr(message, "caption", None) or ""
        message_type = MessageType.COMMAND if text.startswith("/") else MessageType.TEXT
        if message_type is MessageType.TEXT and not getattr(message, "text", None) and _guest_media_source(message)[0]:
            message_type = self._media_message_type(message)
        # Build the opaque delivery source first so profile routing sees the
        # exact same Telegram address as the authorization callback above.
        source = self.build_source(
            chat_id=chat_id, chat_name=guest.caller_chat_name, chat_type="dm",
            user_id=guest.caller_user_id, user_name=guest.caller_user_name,
            message_id=message.message_id, is_bot=bool(getattr(message.from_user, "is_bot", False)),
        )
        lane = self._guest_session_key_for_context(guest)
        source.restore_telegram_guest_lane(lane)
        reply_id, reply_text = self._reply_context(message)
        event = MessageEvent(
            text=self._clean_bot_trigger_text(expand_link_entities(message) or text) or "",
            message_type=message_type, source=source, raw_message=message,
            message_id=str(message.message_id), platform_update_id=getattr(update, "update_id", None),
            user_id=source.user_id, user_name=source.user_name, timestamp=message.date,
            reply_to_message_id=reply_id, reply_to_text=reply_text, reply_expected=True,
            channel_prompt=guest_context_card(self, guest), guest_mode_invocation=True,
        )
        self._canonicalize(source)
        if self._drop_unresolved(event):
            return
        self._record_guest_session_refs(guest, lane)
        guest_media_state(self, guest.guest_query_id).caller_user_id = source.user_id
        await self._send_guest_thinking_placeholder(guest)
        with self._media_delivery_scope(source):
            await self._cache_guest_attachment(message, event, replied=False)
            if reply := getattr(message, "reply_to_message", None):
                await self._cache_guest_attachment(reply, event, replied=True)
        await self.handle_message(event)

    async def _cache_guest_attachment(self, msg: Any, event: MessageEvent, *, replied: bool) -> None:
        source, filename, mime, kind = _guest_media_source(msg)
        if source is None:
            return
        too_big = "[Telegram guest attachment too large, not cached.]"
        if self._int_or_zero(getattr(source, "file_size", None)) > self._max_doc_bytes:
            event.text = self._append_observed_note(event.text, too_big)
            return
        get_file = getattr(source, "get_file", None)
        if not callable(get_file):
            get_file = partial(self._bot.get_file, source.file_id)

        async def bounded_get_file():
            file = await get_file()
            if self._int_or_zero(getattr(file, "file_size", None)) > self._max_doc_bytes:
                raise _GuestAttachmentTooLarge
            return file

        label = "replied-to guest media" if replied else "guest media"
        try:
            file, data = await fetch_telegram_file(SimpleNamespace(get_file=bounded_get_file), label, local_root(self))
            if len(data) > self._max_doc_bytes:
                raise _GuestAttachmentTooLarge
            filename = filename or PurePosixPath(getattr(file, "file_path", None) or "").name
            cached = await cache_media_bytes_async(data, filename=filename, mime_type=mime, default_kind=kind)
        except _GuestAttachmentTooLarge:
            event.text = self._append_observed_note(event.text, too_big)
            return
        except Exception as exc:  # health: allow BLE001 -- report SDK or cache failures and keep the text turn
            logger.warning("[%s] Telegram guest attachment download failed (%s)", self.name, type(exc).__name__)
            cached = None
        if cached is None:
            event.text = self._append_observed_note(event.text, "[Telegram guest attachment could not be read, not cached.]")
            return
        note = (
            f"[Replied-to {cached.kind} '{cached.display_name}' saved at: {cached.path}]"
            if replied else (cached.context_note() if cached.kind not in {"image", "audio"} else "")
        )
        self._attach_cached(event, cached, note, "[Telegram] Cached guest %s at %s",
                            retype=not replied and event.message_type is not MessageType.COMMAND)
        if replied:
            event.reply_to_media_urls.append(cached.path)


class _GuestAttachmentTooLarge(ValueError):
    """The attachment exceeds the configured Telegram inbound size limit."""


def _guest_media_source(message: Any) -> tuple:
    """Source, suggested filename, MIME, and fallback kind for typed or raw media."""
    if photos := getattr(message, "photo", None):
        return photos[-1], "", "", "image"
    if video := getattr(message, "video", None) or getattr(message, "video_note", None):
        return video, "", "video/mp4", "video"
    if voice := getattr(message, "voice", None):
        return voice, "voice.ogg", "audio/ogg", "audio"
    if audio := getattr(message, "audio", None):
        return audio, getattr(audio, "file_name", None) or "", getattr(audio, "mime_type", None) or "", "audio"
    if doc := getattr(message, "document", None):
        return doc, getattr(doc, "file_name", None) or "", (getattr(doc, "mime_type", None) or "").lower(), None
    return None, "", "", None


async def _guest_noop(_adapter: Any, _query_id: str, _args: dict) -> None:
    return None


async def _guest_refused(_adapter: Any, _query_id: str, _args: dict) -> bool:
    return False


async def _guest_chat_info(_adapter: Any, _query_id: str, _args: dict) -> dict[str, Any]:
    return {"name": "Telegram guest", "type": "dm"}


def _guest_send(adapter: Any, query_id: str, args: dict) -> Any:
    meta = args["metadata"] or {}
    return adapter._send_guest_text(query_id, args["content"], interim=bool(meta.get("expect_edits") or meta.get("_interim_send")))


# Send-family method name -> guest delivery, called with the method's bound arguments by name.
_GUEST_ROUTES = {
    "send": _guest_send,
    "send_or_update_status": lambda a, q, args: a._send_guest_text(q, args["content"], interim=True),
    "edit_message": lambda a, q, args: a._edit_guest_inline_message(
        str(args["message_id"]), args["content"], finalize=args["finalize"]),
    "send_voice": lambda a, q, args: send_guest_file(a, q, args["audio_path"], caption=args["caption"]),
    "send_multiple_images": lambda a, q, args: send_guest_images(a, q, args["images"]),
    "send_image_file": lambda a, q, args: send_guest_image_file(a, q, args["image_path"], caption=args["caption"]),
    "send_document": lambda a, q, args: send_guest_file(
        a, q, args["file_path"], caption=args["caption"], name=args["file_name"]),
    "send_video": lambda a, q, args: send_guest_file(a, q, args["video_path"], caption=args["caption"], kind="video"),
    "send_image": lambda a, q, args: send_guest_images(a, q, [(args["image_url"], args["caption"])]),
    "send_animation": lambda a, q, args: a.send_image(
        f"{_TELEGRAM_GUEST_CHAT_PREFIX}{q}", args["animation_url"], args["caption"], args["reply_to"], args["metadata"]),
    "send_typing": _guest_noop,
    "_set_reaction": _guest_refused,
    "delete_message": _guest_refused,
    "get_chat_info": _guest_chat_info,
}


def guest_routed(method: Any) -> Any:
    """Deliver a send-family call addressed to ``guest:<query>`` through the query's one inline bubble.

    A guest chat id is opaque: it has no Bot API chat behind it, so it must never reach the normal path."""
    route, signature = _GUEST_ROUTES[method.__name__], inspect.signature(method)

    @functools.wraps(method)
    async def routed(self: Any, *args: Any, **kwargs: Any) -> Any:
        bound = signature.bind(self, *args, **kwargs)
        query_id = self._guest_query_id_from_chat_id(bound.arguments["chat_id"])
        if query_id is None:
            return await method(self, *args, **kwargs)
        bound.apply_defaults()
        return await route(self, query_id, bound.arguments)
    return routed
