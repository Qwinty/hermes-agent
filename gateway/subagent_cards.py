"""Telegram cards driven by the existing delegation progress relay."""

from __future__ import annotations

import asyncio
import logging
import math
import threading
import time
from contextvars import copy_context
from dataclasses import dataclass, field
from typing import Any
from weakref import WeakValueDictionary

from agent.display import build_tool_preview, redact_tool_args_for_display
from agent.redact import redact_derived_text
from gateway.platforms.base import BasePlatformAdapter, SendResult

logger = logging.getLogger(__name__)

SUBAGENT_CARD_EVENTS = frozenset({
    "subagent.spawn_requested", "subagent.start", "subagent.tool",
    "delegate.tool_completed", "subagent.complete", "subagent.card_metadata", "subagent.card_terminal",
})
MAX_VISIBLE_ACTIONS = 5
MAX_INDIVIDUAL_CARDS = 6  # Five individual messages and one overflow message.
MAX_STORED_NESTED = 16
MAX_STORED_OVERFLOW = 16
MAX_PARENT_MAP_ENTRIES = 128
MIN_EDIT_INTERVAL_S = 1.5
_MAX_ATTEMPTS = 3
_MAX_TRACKED_UNITS = 64
_LIVE = {"queued", "running"}
_DONE = {"completed", "success"}
_STOPPED = {"cancelled", "interrupted"}
_STATUS = {
    "queued": ("⏳", "в очереди"), "running": ("🔀", "работает"),
    "completed": ("✅", "завершён"), "interrupted": ("⏹", "остановлен"),
    "timeout": ("⚠️", "таймаут"), "stalled": ("⚠️", "завис"), "failed": ("⚠️", "ошибка"),
}
_ACTION_ICON = {"running": "▶", "completed": "✅", "failed": "⚠️", "interrupted": "⏹"}

_registry_lock = threading.Lock()
_trackers: WeakValueDictionary[str, SubagentCardTracker] = WeakValueDictionary()


def _status(value: str) -> str:
    if value in _DONE:
        return "completed"
    if value in _STOPPED:
        return "interrupted"
    return value if value in _STATUS else "failed"


def _clips(value: Any, limit: int) -> str:
    try:
        safe = redact_derived_text(value) or ""
    except Exception:  # health: allow BLE001 -- redaction must fail closed even if a secret source raises
        return "[redacted]"
    line = " ".join(safe.replace("\x60", "'").replace("**", "∗∗").split())
    return line if len(line) <= limit else line[:limit - 1].rstrip() + "…"


def format_duration(seconds: Any) -> str:
    try:
        seconds = float(seconds)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(seconds) or seconds < 0:
        return ""
    minutes, remainder = divmod(int(seconds), 60)
    return f"{minutes} мин {remainder} с" if minutes else f"{remainder} с"


def _tool_detail(name: str, args: dict) -> str:
    if name == "execute_code":
        lines = (line.strip() for line in str(args.get("code") or "").splitlines())
        return next((line for line in lines if line and not line.startswith(("#", "import ", "from hermes_tools import"))), "")
    if name == "web_extract" and isinstance(urls := args.get("urls"), list) and urls:
        return f"{urls[0]} (+{len(urls) - 1})" if len(urls) > 1 else str(urls[0])
    return build_tool_preview(name, args, max_len=0) or ""


def extract_factual_tool_preview(name: str, preview: str | None, args: dict | None) -> str:
    if args is None:
        return _clips(preview, 76)
    try:
        safe = redact_tool_args_for_display(name, args)
        if isinstance(safe, dict):
            # The incoming preview may have been produced from the unredacted args.
            return _clips(_tool_detail(name, safe), 76)
    except Exception:
        logger.debug("Subagent tool preview unavailable", exc_info=True)
    return "[redacted]"


@dataclass
class _Action:
    name: str
    detail: str
    call_id: str | None
    status: str = "running"
    repeats: int = 1


@dataclass
class _Tracked:
    index: int
    unit: str | None = None
    status: str = "queued"

    @property
    def terminal(self) -> bool:
        return self.status not in _LIVE


@dataclass
class _Child(_Tracked):
    count: int = 1
    goal: str = ""
    model: str = ""
    effort: str = ""
    route: str = ""
    started: float = field(default_factory=time.monotonic)
    elapsed: str = ""
    calls: int = 0
    actions: list[_Action] = field(default_factory=list)
    nested: _Group | None = None

    def add_tool(self, name: str, detail: str, call_id: str | None) -> None:
        self.calls += 1
        last = self.actions[-1] if self.actions else None
        if last and last.status == "completed" and (last.name, last.detail) == (name, detail):
            last.status, last.call_id, last.repeats = "running", call_id, last.repeats + 1
            return
        self.actions.append(_Action(name, detail, call_id))
        del self.actions[:-MAX_VISIBLE_ACTIONS]

    def finish_tool(self, name: str, call_id: str | None, failed: bool) -> None:
        for action in self.actions:
            if action.status == "running" and (action.call_id == call_id if call_id else action.name == name):
                action.status = "failed" if failed else "completed"
                return

    def finish(self, status: str, duration: float | None) -> None:
        self.status = status
        self.elapsed = format_duration(duration if duration is not None else time.monotonic() - self.started)
        outcome = status if status in {"completed", "interrupted"} else "failed"
        for action in self.actions:
            if action.status == "running":
                action.status = outcome


@dataclass
class _Group:
    """Bound the detailed rows and retain compact identities for late completion events."""

    limit: int
    children: dict[str, _Child] = field(default_factory=dict)
    evicted: dict[str, _Tracked] = field(default_factory=dict)
    older_total: int = 0
    older_done: int = 0
    older_failed: int = 0
    older_stopped: int = 0

    def add(self, sid: str, index: int) -> _Child:
        if len(self.children) >= self.limit:
            oldest = next((key for key, child in self.children.items() if child.terminal), next(iter(self.children)))
            child = self.children.pop(oldest)
            self.evicted[oldest] = _Tracked(child.index, child.unit, child.status)
        if len(self.evicted) > MAX_PARENT_MAP_ENTRIES:
            old = self.evicted.pop(next(iter(self.evicted)))
            self.older_total += 1
            self.older_done += old.terminal
            self.older_failed += old.terminal and old.status not in {"completed", "interrupted"}
            self.older_stopped += old.status == "interrupted"
        child = _Child(index)
        self.children[sid] = child
        return child

    def get(self, sid: str) -> _Tracked | None:
        return self.children.get(sid) or self.evicted.get(sid)

    def members(self):
        yield from self.children.values()
        yield from self.evicted.values()

    def summary(self) -> tuple[int, int, int, int]:
        states = [child.status for child in self.members()]
        done = self.older_done + sum(state not in _LIVE for state in states)
        stopped = self.older_stopped + states.count("interrupted")
        failed = self.older_failed + sum(state not in _LIVE and state not in {"completed", "interrupted"}
                                        for state in states)
        return self.older_total + len(states), done, failed, stopped


def _model_text(child: _Child) -> str:
    model = f"{child.model} [{child.effort}]" if child.model and child.effort else child.model
    return " · ".join(filter(None, (child.route, model)))


def _child_line(child: _Child) -> str:
    icon, status = _STATUS[child.status]
    tool = child.actions[-1].name if child.actions else ""
    return " · ".join(filter(None, (
        f"{icon} #{child.index + 1} {status}", child.elapsed, _model_text(child)[:100],
        child.goal[:40], tool[:30],
    )))


def _group_lines(group: _Group, title: str, limit: int) -> tuple[list[str], bool]:
    total, done, failed, stopped = group.summary()
    untracked = group.older_total - group.older_done
    terminal = done + untracked == total
    icon = "⚠️" if failed or untracked else "🔀" if not terminal else "⏹" if stopped else "✅"
    lines = [f"{icon} **{title}** · {done}/{total} готово"]
    if untracked:
        lines[0] += f" · без статуса: {untracked}"
    if failed:
        lines[0] += f" · с ошибкой: {failed}"
    if stopped:
        lines[0] += f" · остановлено: {stopped}"
    # Always surface running children first when there are more rows than fit.
    visible = sorted(group.children.values(), key=lambda c: (c.terminal, c.index))[:limit]
    lines.extend(f"• {_child_line(child)}" for child in visible)
    if total > len(visible):
        lines.append(f"• … ещё {total - len(visible)}")
    return lines, terminal


def _render_card(child: _Child) -> tuple[str, bool]:
    icon, status = _STATUS[child.status]
    suffix = f" #{child.index + 1}/{child.count}" if child.count > 1 else ""
    elapsed = f" · {child.elapsed}" if child.elapsed else ""
    lines = [f"{icon} **Субагент{suffix}** · {status}{elapsed}"]
    if model := _model_text(child):
        lines.append(f"Модель: {model}")
    if child.goal:
        lines.append(f"Задача: {child.goal}")
    if child.actions:
        lines += ["", "┌ Последние действия"]
        hidden = child.calls - sum(action.repeats for action in child.actions)
        if hidden:
            lines.append(f"│ … ещё {hidden} вызовов")
        for action in child.actions:
            repeat = f" (×{action.repeats})" if action.repeats > 1 else ""
            detail = f" · {action.detail}" if action.detail else ""
            lines.append(f"│ {_ACTION_ICON[action.status]} {action.name}{repeat}{detail}")
        lines.append(f"└ Вызовов: {child.calls}")
    if child.nested:
        nested, _ = _group_lines(child.nested, "Вложенные", 4)
        lines.extend(["", *nested])
    return "\n".join(lines), child.terminal


@dataclass
class _Message:
    desired: tuple[str, bool] = ("", False)
    shown: tuple[str, bool] = ("", False)
    message_id: str | None = None
    due: float = 0.0
    failures: int = 0
    abandoned: bool = False

    @property
    def pending(self) -> bool:
        return not self.abandoned and self.desired != self.shown


class SubagentCardTracker:
    """One tracker per Telegram turn. Child callbacks can outlive that turn."""

    def __init__(
        self, adapter: BasePlatformAdapter, chat_id: str, *, loop: asyncio.AbstractEventLoop,
        metadata: dict | None = None, reply_to: str | None = None, min_edit_interval: float = MIN_EDIT_INTERVAL_S,
    ) -> None:
        self._adapter, self._chat_id, self._loop = adapter, chat_id, loop
        self._metadata = {**(metadata or {}), "_interim_send": True, "telegram_strict_thread": True}
        self._reply_to = reply_to
        self._origin_context = copy_context()
        self._interval = min_edit_interval
        self._lock = threading.Lock()
        self._roots: dict[str, _Child] = {}
        self._overflow = _Group(MAX_STORED_OVERFLOW)
        self._messages: dict[str | None, _Message] = {}  # None is the overflow message.
        self._scheduled = False
        self._flood_until = 0.0

    def _find(self, sid: str, parent: str | None, *, create: bool, index: int):
        if parent:
            root = self._roots.get(parent) or self._overflow.children.get(parent)
            if root is None:
                return None, None  # deeper descendants and evicted overflow roots have no visible row
            if root.nested is None and create:
                root.nested = _Group(MAX_STORED_NESTED)
            nested = root.nested
            if nested is None:
                return None, None
            child = nested.get(sid) or (nested.add(sid, index) if create else None)
            return child, parent if parent in self._roots else None
        if sid in self._roots:
            return self._roots[sid], sid
        if child := self._overflow.get(sid):
            return child, None
        if not create:
            return None, None
        if len(self._roots) < MAX_INDIVIDUAL_CARDS - 1:
            child = self._roots[sid] = _Child(index)
            return child, sid
        return self._overflow.add(sid, index), None

    def on_event(self, kind: str, name: str | None = None, preview: str | None = None,
                 args: dict | None = None, **event: Any) -> None:
        sid = event.get("subagent_id")
        if kind not in SUBAGENT_CARD_EVENTS or not sid:
            return
        with self._lock:
            child, root = self._find(sid, event.get("parent_id"), create=kind == "subagent.spawn_requested",
                                     index=event.get("task_index", 0))
            if child is None or child.terminal:
                return
            if unit := event.get("delegation_unit_id"):
                child.unit = unit
                self._register(unit)
            self._apply(child, kind, name or "tool", preview, args, event)
            self._render(root)

    @staticmethod
    def _apply(child, kind, name, preview, args, event) -> None:
        status = event.get("status")
        if kind == "subagent.start":
            child.status = "running"
        elif kind in {"subagent.complete", "subagent.card_terminal"}:
            child.status = _status(status or "completed")
        if not isinstance(child, _Child):
            return
        if kind in {"subagent.spawn_requested", "subagent.start", "subagent.card_metadata"}:
            child.count = event.get("task_count", child.count)
            child.goal = _clips(event.get("goal") or child.goal, 160)
            child.model = _clips(event.get("model") or child.model, 80)
            child.effort = _clips(event.get("reasoning_effort") or child.effort, 20)
            child.route = _clips(event.get("route_label") or child.route, 40)
        if kind == "subagent.start":
            child.started = time.monotonic()
        if child.terminal:
            child.finish(child.status, event.get("duration_seconds"))
            return
        call_id = event.get("tool_call_id")
        if kind == "subagent.tool":
            detail = extract_factual_tool_preview(name, preview, args)
            child.add_tool(_clips(name, 48), detail, call_id)
        elif kind == "delegate.tool_completed":
            child.finish_tool(_clips(name, 48), call_id, bool(event.get("is_error")))
        if child.status == "running":
            child.elapsed = format_duration(time.monotonic() - child.started)

    def _register(self, unit: str) -> None:
        with _registry_lock:
            _trackers[unit] = self
            if len(_trackers) > _MAX_TRACKED_UNITS:
                _trackers.pop(next(iter(_trackers)), None)

    def _unregister(self) -> None:
        with _registry_lock:
            for unit, owner in list(_trackers.items()):
                if owner is self:
                    _trackers.pop(unit, None)

    def reconcile(self, unit: str, event: dict) -> None:
        by_index = {r["task_index"]: r for r in event.get("results") or () if "task_index" in r}
        with self._lock:
            groups = [(sid, (root,)) for sid, root in self._roots.items()]
            groups.append((None, self._overflow.members()))
            for root_id, children in groups:
                for child in children:
                    self._reconcile_child(child, unit, by_index, event)
                    if isinstance(child, _Child) and child.nested:
                        for worker in child.nested.members():
                            self._reconcile_child(worker, unit, by_index, event)
                self._render(root_id)

    @staticmethod
    def _reconcile_child(child, unit, by_index, event) -> None:
        if child.unit != unit or child.terminal:
            return
        result = by_index.get(child.index, event)
        child.status = _status(result.get("status") or event.get("status") or "completed")
        if isinstance(child, _Child):
            child.finish(child.status, result.get("duration_seconds", result.get("total_duration_seconds")))

    def _render(self, root_id: str | None) -> None:
        if root_id is None:
            if not self._overflow.children:
                return
            lines, terminal = _group_lines(self._overflow, "Дополнительные субагенты", 8)
            render = "\n".join(lines), terminal
        else:
            render = _render_card(self._roots[root_id])
        message = self._messages.setdefault(root_id, _Message())
        message.desired = render
        if message.pending and not self._scheduled and not self._loop.is_closed():
            self._scheduled = True
            # Child callbacks can run under a delegated profile. Egress belongs to the turn's profile.
            self._loop.call_soon_threadsafe(self._start_flush, context=self._origin_context)

    def _start_flush(self) -> None:
        self._loop.create_task(self._flush())

    def _next_message(self):
        due = min((m for m in self._messages.values() if m.pending), key=lambda m: m.due, default=None)
        if due is None:
            self._scheduled = False
            roots = [*self._roots.values(), *self._overflow.members()]
            if all(child.terminal for child in roots) and all(
                worker.terminal for child in roots if isinstance(child, _Child) and child.nested
                for worker in child.nested.members()
            ):
                self._unregister()
        return due

    async def _flush(self) -> None:
        while True:
            with self._lock:
                message = self._next_message()
                if message is None:
                    return
                render = message.desired
                delay = max(message.due, self._flood_until) - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
                continue
            result = await self._write(message, render)
            with self._lock:
                self._settle(message, render, result)

    async def _write(self, message: _Message, render: tuple[str, bool]) -> SendResult:
        text, terminal = render
        try:
            if message.message_id is None:
                return await self._adapter.send(self._chat_id, text, reply_to=self._reply_to, metadata=self._metadata)
            return await self._adapter.edit_message(
                self._chat_id, message.message_id, text, finalize=terminal, metadata=self._metadata,
            )
        except Exception as exc:
            logger.debug("Subagent card delivery failed", exc_info=True)
            after = getattr(exc, "retry_after", None)
            if hasattr(after, "total_seconds"):
                after = after.total_seconds()
            return SendResult(False, retry_after=after if isinstance(after, (int, float)) else None)

    def _settle(self, message: _Message, render: tuple[str, bool], result: SendResult) -> None:
        now = time.monotonic()
        message.due = now + self._interval
        if isinstance(result.raw_response, dict) and result.raw_response.get("skipped"):
            # Telegram's shared chat budget deferred the edit. The latest render is still owed.
            return
        unchanged = message.message_id is not None and "not modified" in (result.error or "").lower()
        if unchanged or (result.success and (message.message_id or result.message_id)):
            message.message_id = result.message_id or message.message_id
            message.shown, message.failures = render, 0
            return
        if result.retry_after is not None:
            self._flood_until = max(self._flood_until, now + result.retry_after)
        message.failures += 1
        # A failed send without a retry hint may already have reached Telegram. Retrying
        # it could create a second card. Retrying an edit always targets the same message.
        message.abandoned = message.failures >= _MAX_ATTEMPTS or (
            not message.message_id and not result.retryable and result.retry_after is None
        )


def reconcile_delegation_cards(event: dict) -> None:
    if event.get("type") != "async_delegation" or event.get("task_failure_notice"):
        return
    unit = event.get("delegation_id")
    with _registry_lock:
        tracker = _trackers.get(unit)
    if tracker is not None:
        tracker.reconcile(unit, event)


def suppress_delegate_progress(tool_name: str | None, args: dict | None) -> bool:
    """Only spawn/continue create a child card. Keep normal list/steer/stop feedback."""
    return tool_name == "delegate_task" and (args or {}).get("action") in {None, "", "spawn", "continue"}


def bind_subagent_cards(turn_runner: Any, adapter: Any) -> None:
    """Give a Telegram turn live subagent cards when tool progress is on and grouped, and the adapter edits."""
    ctx = turn_runner._ctx
    platform = getattr(ctx.source.platform, "value", ctx.source.platform)
    edit = getattr(type(adapter), "edit_message", None)
    if (platform != "telegram" or not ctx.tool_progress_enabled or ctx.progress_grouping == "separate"
            or edit is None or edit is BasePlatformAdapter.edit_message):
        return
    turn_runner._subagent_cards = SubagentCardTracker(
        adapter, ctx.source.chat_id, loop=ctx._loop_for_step, metadata=ctx._progress_metadata,
        reply_to=ctx._progress_reply_to)


def route_subagent_card_event(turn_runner: Any, event_type: str, tool_name: str | None, preview: str | None,
                              args: dict | None, kwargs: dict) -> bool:
    """Feed a card event to the turn's tracker; True when the event is fully handled by the card.

    ``subagent.complete`` also continues to the failure notice, which must still reach the chat."""
    tracker = turn_runner._subagent_cards
    if tracker is None or event_type not in SUBAGENT_CARD_EVENTS:
        return False
    tracker.on_event(event_type, tool_name, preview, args, **kwargs)
    return event_type != "subagent.complete"
