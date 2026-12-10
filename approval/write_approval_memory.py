"""Read-only before/after review of a pending memory write."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tools.memory_tool import MemoryStore


def memory_pending_diff(record: dict[str, Any], store: MemoryStore | None = None) -> str:
    """Render the pinned full entries and validate against the current on-disk budget."""
    from tools.memory_tool import ENTRY_DELIMITER, destructive_ops, load_on_disk_store
    from tools.memory_tool_store import _patch_entry

    payload = record["payload"]
    target = payload["target"]
    target_label = "USER.md" if target == "user" else "MEMORY.md"
    ops = payload["operations"] if payload["action"] == "batch" else [payload]
    store = store if store is not None else load_on_disk_store()
    unpinned = any(not op.get("matched_entry") for op in destructive_ops(payload))
    validation = ({"success": False, "error": "Destructive write has an unpinned legacy target. "
                   "Reject it and recreate the change before approving."}
                  if unpinned else store.resolve_batch_entries(target, ops))

    lines = [target_label]
    if not validation["success"]:
        lines += ["", f"⚠️ Approval would fail: {validation['error']}"]
    original = store._entries_for(target)
    working = list(original)
    for index, op in enumerate(ops, 1):
        action = op["action"]
        before = op.get("matched_entry") or ""
        content = op.get("content") or op.get("new_text") or ""
        old_text = op.get("old_text") or ""
        if action != "patch":
            content, old_text = content.strip(), old_text.strip()
        duplicate = action == "add" and content in working
        heading = action.capitalize()
        if len(ops) > 1:
            heading += f" ({index}/{len(ops)})"
        if duplicate:
            heading += " (already present)"
        # Reuse the store's op interpreter to fold batches and calculate the final size.
        # Legacy destructive ops have no reviewed entry to match.
        patched = None
        if action == "add" or before:
            _, _, _, patched = store._apply_batch_op(working, action, content, old_text, heading, before or None)
        if action == "patch" and before and patched is None:
            patched, _, _ = _patch_entry(before, old_text, content)
        after = {"add": content, "replace": content, "patch": patched}.get(action)
        lines += ["", heading, f"Before: {before or '(none)'}", f"After: {after or '(none)'}"]
    if validation["success"]:
        used = len(ENTRY_DELIMITER.join(original))
        after_used = len(ENTRY_DELIMITER.join(working))
        lines += ["", f"{used:,} → {after_used:,} / {store._char_limit(target):,} chars"]
    return "\n".join(lines)
