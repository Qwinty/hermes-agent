"""Telegram controls for one persisted memory or skill proposal per card."""

from __future__ import annotations

import logging
from collections import OrderedDict
from html import escape
from typing import Any

from gateway.platforms.base import _thread_metadata_for_source, fit_prefix, utf16_len
from gateway.write_approval_interactions import CardAction, WriteApprovalCard, route_card_action
from plugins.platforms.telegram.callback_answer import answer_callback

logger = logging.getLogger(__name__)

WRITE_APPROVAL_TOPIC_ONLY = "telegram_write_approval_topic_only"
_CARD_LIMIT = 256
_ACTIONS: dict[str, tuple[CardAction, str]] = {
    "a": ("approve", "✅ Approve"),
    "s": ("approve-session", "✅ Allow for session"),
    "d": ("diff", "🔍 Diff"),
    "r": ("reject", "❌ Reject"),
}
_EXPIRED = "Approval card expired. Review writes with /memory pending or /skills pending."


def _card_text(card: WriteApprovalCard, feedback: str = "", *, resolved: bool = False) -> str:
    lines = [f"<b>{escape(card.heading)}</b>"]
    if feedback:
        lines.append(escape(fit_prefix(feedback, 900, utf16_len, suffix="…")))
    if not resolved:
        detail = fit_prefix(card.detail, 1500, utf16_len, suffix="… (open Diff)")
        lines.append(escape(detail))
    return "\n\n".join(lines)


class TelegramWriteApprovalMixin:
    async def send_write_approval_card(self, card: WriteApprovalCard, metadata: dict):
        from plugins.platforms.telegram.adapter import ParseMode

        def build():
            def on_sent(message):
                scope = card.scope
                # Bind only the card Telegram confirms in the expected chat and topic.
                if (str(message.chat_id) != scope.chat_id
                        or (self._effective_message_thread_id(message) or "") != scope.thread_id):
                    return
                cards = self.__dict__.setdefault("_write_approval_cards", OrderedDict())
                cards[(scope.chat_id, str(message.message_id))] = card
                if len(cards) > _CARD_LIMIT:
                    cards.popitem(last=False)

            return _card_text(card), self._write_approval_keyboard(card), on_sent

        return await self._send_prompt(
            "send_write_approval_card", card.scope.chat_id,
            {**metadata, WRITE_APPROVAL_TOPIC_ONLY: True}, build,
            parse_mode=ParseMode.HTML, thread_id=self._metadata_thread_id(metadata),
            reply_to_mode=self._reply_to_mode,
        )

    def _write_approval_keyboard(self, card: WriteApprovalCard):
        from plugins.platforms.telegram.adapter import InlineKeyboardButton, InlineKeyboardMarkup

        code = "m" if card.subsystem == "memory" else "s"
        return InlineKeyboardMarkup(self._rows_of_two([
            InlineKeyboardButton(label, callback_data=f"wa:{code}:{key}:{card.pending_id}")
            for key, (_, label) in _ACTIONS.items()
        ]))

    async def _handle_write_approval_callback(self, query: Any, data: str, cb: dict[str, Any]) -> None:
        message = query.message
        if message is None or self.gateway_runner is None:
            await answer_callback(query, _EXPIRED)
            return
        cb = dict(cb, thread_id=self._effective_message_thread_id(message))
        if not await self._callback_authorized(query, cb, "You are not authorized to review staged writes."):
            return
        key = (str(cb["chat_id"]), str(message.message_id))
        cards = self.__dict__.get("_write_approval_cards", {})
        card = cards.get(key)
        parts = data.split(":")
        if card is None or len(parts) != 4 or parts[2] not in _ACTIONS:
            await answer_callback(query, _EXPIRED)
            return
        expected_code = "m" if card.subsystem == "memory" else "s"
        if parts[1] != expected_code or parts[3] != card.pending_id:
            await answer_callback(query, _EXPIRED)
            return
        source = self.build_source(
            chat_id=key[0], message_id=key[1], thread_id=cb["thread_id"],
            chat_type=self._gateway_chat_type(message.chat, is_forum=bool(getattr(message.chat, "is_forum", False))),
            user_id=str(query.from_user.id), user_name=cb["user_name"],
        )
        self._canonicalize(source)
        action = _ACTIONS[parts[2]][0]
        try:
            reply = await route_card_action(self.gateway_runner, source, card, action)
        except Exception:
            logger.debug("Failed to handle staged write %s", card.pending_id, exc_info=True)
            await answer_callback(query, "Write-approval action failed.")
            return
        if reply.mode == "notice":
            await answer_callback(query, fit_prefix(reply.text, 180, utf16_len, suffix="…"))
        elif reply.mode == "diff":
            await answer_callback(query, "Diff")
            await self._send_write_approval_diff(source, card, reply.text)
        else:
            resolved = reply.mode == "resolved"
            if resolved:
                cards.pop(key, None)
            await answer_callback(query, "Write resolved" if resolved else "Action failed")
            await self._refresh_write_approval_card(query, card, reply.text, resolved)

    async def _refresh_write_approval_card(self, query, card: WriteApprovalCard, text: str, resolved: bool) -> None:
        from plugins.platforms.telegram.adapter import ParseMode

        try:
            await query.edit_message_text(
                text=_card_text(card, text, resolved=resolved), parse_mode=ParseMode.HTML,
                reply_markup=None if resolved else self._write_approval_keyboard(card),
            )
        except Exception:
            logger.debug("Failed to refresh staged-write card %s", card.pending_id, exc_info=True)

    async def _send_write_approval_diff(self, source, card: WriteApprovalCard, diff: str) -> None:
        from plugins.platforms.telegram.adapter import ParseMode

        metadata = _thread_metadata_for_source(source, source.message_id) or {}
        metadata[WRITE_APPROVAL_TOPIC_ONLY] = True
        suffix = f"…\n\nFull diff: /{card.subsystem} diff {card.pending_id}"
        text = f"<b>{escape(card.heading)}</b>\n\n{escape(fit_prefix(diff, 3200, utf16_len, suffix=suffix))}"
        await self._send_prompt(
            "send_write_approval_diff", source.chat_id, metadata, lambda: (text, None, None),
            parse_mode=ParseMode.HTML, thread_id=source.thread_id, reply_to_mode=self._reply_to_mode,
        )
