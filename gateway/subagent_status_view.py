"""Model route and per-child goals for the gateway's existing /agents view."""

from __future__ import annotations

from agent.i18n import t
from agent.redact import redact_derived_text


def _safe_label(value: str | None, limit: int = 140) -> str:
    line = " ".join((redact_derived_text(value) or "").split())
    line = line.replace("\x60", "'")
    return line if len(line) <= limit else line[:limit - 1].rstrip() + "…"


def agents_model_badge(model: str | None, effort: str | None = None, route: str | None = None) -> str:
    parts = []
    if route := _safe_label(route, 48):
        parts.append(f"\x60{route}\x60")
    if model := _safe_label(model, 80):
        effort = _safe_label(effort, 20)
        parts.append(f"\x60{model}\x60 [{effort}]" if effort else f"\x60{model}\x60")
    return " · " + " · ".join(parts) if parts else ""


def _child_line(index: int, child: dict, goal: str, parent: dict, *, allow_batch_model: bool) -> str:
    doing = _safe_label(child.get("current_tool"), 48)
    doing = f"\x60{doing}\x60" if doing else t("gateway.agents.between_turns")
    part = t("gateway.agents.child_row", index=index + 1, calls=child.get("api_calls", "?"), doing=doing)
    idle = child.get("seconds_since_activity")
    if idle is not None:
        part += t("gateway.agents.active_ago", seconds=f"{idle:.0f}")
    part += agents_model_badge(
        child.get("model") or (parent.get("model") if allow_batch_model else None),
        child.get("reasoning_effort") or (parent.get("reasoning_effort") if allow_batch_model else None),
        child.get("route_label") or (parent.get("route_label") if allow_batch_model else None),
    )
    goal = _safe_label(child.get("goal") or goal)
    return part + (f" — {goal}" if goal else "")


def agents_delegation_lines(delegation: dict) -> list[str]:
    d = delegation
    status = d.get("status", "?")
    header = f"- \x60{d.get('delegation_id', '?')}\x60 · {status}"
    quiet = d.get("stalled_after_quiet_seconds")
    if status == "stalling" and quiet is not None:
        header += t("gateway.agents.no_progress", seconds=f"{quiet:.0f}")
    elif status != "stalling" and d.get("seconds_since_progress", 0) >= 60:
        header += t("gateway.agents.quiet_for", seconds=f"{d['seconds_since_progress']:.0f}")

    goals = d.get("goals") or []
    activity = d.get("children_activity") or []
    indexes = d.get("task_indexes") or range(max(len(goals), len(activity)))
    by_index = {
        child.get("task_index", index): child
        for index, child in zip(indexes, activity)
        if isinstance(child, dict)
    }
    if not indexes:
        header += agents_model_badge(d.get("model"), d.get("reasoning_effort"), d.get("route_label"))
        goal = _safe_label(d.get("goal"))
        return [header + (f" — {goal}" if goal else "")]
    return [header, *(
        _child_line(index, by_index.get(index, {}), goals[index] if index < len(goals) else "",
                    d, allow_batch_model=len(indexes) == 1)
        for index in indexes
    )]
