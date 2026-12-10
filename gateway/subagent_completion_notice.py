"""The chat receipt for an admitted background subagent completion."""

import logging

from gateway.bot_peer_notices import automatic_notices_allowed
from gateway.config import Platform
from gateway.run_shutdown import _log_suppressed
from gateway.subagent_cards import format_duration, reconcile_delegation_cards


def _async_delegation_notice(events: list[dict]) -> str | None:
    """Summarize only final results; interim task failures have their own notice path."""
    results = [child for event in events for child in (event.get("results") or [event])]
    if not results:
        return None
    statuses = [r.get("status") or ("failed" if r.get("error") else "completed") for r in results]
    stopped = sum(status in ("cancelled", "interrupted") for status in statuses)
    failed = sum(status not in ("completed", "success", "cancelled", "interrupted") for status in statuses)
    duration = ""
    if len(events) == 1:
        event = events[0]
        seconds = event.get("total_duration_seconds")
        duration = format_duration(seconds if seconds is not None else event.get("duration_seconds"))
    if duration:
        duration = f" · {duration}"
    if len(results) == 1:
        head = "Субагент завершился с ошибкой" if failed else (
            "Субагент остановлен" if stopped else "Субагент закончил работу")
    else:
        head = f"Субагенты закончили работу ({len(results)})"
        if failed:
            head += f", с ошибкой: {failed}"
        if stopped:
            head += f", остановлено: {stopped}"
    icon = "⚠️" if failed else "⏹" if stopped else "✅"
    return f"{icon} {head}{duration}. Разбираю результат."


async def send_async_delegation_notice(runner, adapter, source, evt: dict) -> None:
    """Reconcile cards and send one best-effort receipt after a new wake admission."""
    from gateway.run import _interim_metadata, _non_conversational_metadata

    with _log_suppressed(logging.DEBUG, "Async delegation chat notice failed", exc_info=True):
        events = [event for event in (evt, *evt.get("_coalesced_delegations", ()))
                  if not event.get("task_failure_notice")]
        for event in events:
            reconcile_delegation_cards(event)
        if source.platform == Platform.LOCAL or not automatic_notices_allowed(source):
            return
        if text := _async_delegation_notice(events):
            metadata = _non_conversational_metadata(runner._thread_metadata_for_source(source), platform=source.platform)
            if source.platform == Platform.TELEGRAM:
                metadata = {**(metadata or {}), "telegram_strict_thread": True}
            await adapter.send(source.chat_id, text, metadata=_interim_metadata(metadata))
