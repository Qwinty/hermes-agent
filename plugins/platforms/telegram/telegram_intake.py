"""Which inbound Telegram updates core treats as messages to the bot."""

from collections.abc import Mapping
from inspect import getattr_static
from typing import Any, Optional


GUEST_UPDATE_TYPE = "guest_message"


def guest_payload_from_update(update: Any) -> Optional[Any]:
    payload = getattr(update, GUEST_UPDATE_TYPE, None)
    # A guest field must be part of the actual update, even on duck-typed callers.
    if payload is not None and getattr_static(update, GUEST_UPDATE_TYPE, None) is not None:
        return payload
    api_kwargs = getattr(update, "api_kwargs", None)
    return api_kwargs.get(GUEST_UPDATE_TYPE) if isinstance(api_kwargs, Mapping) else None


def effective_update_message(update: Any) -> Optional[Any]:
    """Message-like payload for normal messages and channel posts (``update.channel_post``).

    Business updates (``business_message`` / ``edited_business_message``) are the owner's own chats
    with third parties, relayed because the bot is connected as a Telegram Business chatbot. They are
    never a DM to the bot: answering one as the owner's command sends the reply to the contact. Core
    drops them; a Business plugin claims them in an earlier handler group.
    """
    # PTB includes guest_message in effective_message. Its dedicated handler owns the update.
    if guest_payload_from_update(update) is not None:
        return None
    message = getattr(update, "effective_message", None) or getattr(update, "message", None)
    if message is not None and any(
            message is getattr(update, field, None) for field in ("business_message", "edited_business_message")):
        return None
    return message
