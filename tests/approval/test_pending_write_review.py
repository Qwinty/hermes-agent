"""Pending memory uses the real store for review, capacity, and replay."""

import json
from dataclasses import replace

import pytest

from approval import write_approval as wa
from gateway.session_context import scoped_current_session_id
from hermes_cli.write_approval_commands import handle_pending_subcommand
from tools.memory_tool import MemoryStore, memory_tool
from tools.skill_provenance import reset_current_write_origin, set_current_write_origin


@pytest.fixture(autouse=True)
def stage_memory(monkeypatch):
    monkeypatch.setattr(wa, "write_approval_enabled", lambda subsystem: subsystem == wa.MEMORY)
    monkeypatch.setattr(wa, "_prompt_inline_memory_approval", lambda *_: None)


@pytest.mark.parametrize(
    "action,before,after",
    [
        ("add", "(none)", "New entry"),
        ("replace", "Original entry, with context", "Replacement"),
        ("remove", "Original entry, with context", "(none)"),
        ("patch", "Original entry, with context", "Revised entry, with context"),
    ],
)
def test_memory_diff_renders_the_full_entry_without_applying(action, before, after):
    store = MemoryStore()
    assert store.add("memory", "Original entry, with context")["success"]
    if action == "replace":
        # v1.0 keeps replay compatibility for an already-staged whole-entry replacement.
        record = wa.stage_write(
            wa.MEMORY, {"target": "memory", "action": action, "old_text": "Original",
                        "matched_entry": before, "content": after},
            summary="Replace entry", origin="foreground",
        )
        pending_id = record["id"]
    else:
        content = {"patch": "Revised", "add": after}.get(action)
        pending = json.loads(memory_tool(action, "memory", content, "Original", store=store))
        pending_id = pending["pending_id"]
    text = handle_pending_subcommand(wa.MEMORY, ["diff", pending_id], memory_store=store)
    assert f"Before: {before}" in text
    assert f"After: {after}" in text
    assert "chars" in text
    fresh = MemoryStore()
    fresh.load_from_disk()
    assert fresh._entries_for("memory") == ["Original entry, with context"]


@pytest.mark.parametrize("target", ["memory", "user"])
def test_capacity_is_checked_at_stage_and_again_after_disk_changes(target):
    store = MemoryStore(memory_char_limit=28, user_char_limit=28)
    assert store.add(target, "1234567890")["success"]
    invalid = json.loads(memory_tool("add", target, "A new entry that cannot fit", store=store))
    assert not invalid["success"] and "limit" in invalid["error"].lower()
    assert not wa.list_pending(wa.MEMORY)

    pending = json.loads(memory_tool("add", target, "New entry", store=store))
    pending_id = pending["pending_id"]
    assert store.add(target, "Other entry")["success"]
    diff = handle_pending_subcommand(wa.MEMORY, ["diff", pending_id], memory_store=store)
    assert "Approval would fail" in diff and "limit" in diff.lower()
    result = handle_pending_subcommand(wa.MEMORY, ["approve", pending_id], memory_store=store)
    assert "Approved 0" in result and "limit" in result.lower()
    assert wa.get_pending(wa.MEMORY, pending_id)
    fresh = MemoryStore()
    fresh.load_from_disk()
    assert fresh._entries_for(target) == ["1234567890", "Other entry"]


def test_batch_capacity_is_measured_after_removals():
    store = MemoryStore(memory_char_limit=18)
    assert store.add("memory", "Obsolete detail")["success"]
    pending = json.loads(memory_tool(target="memory", operations=[
        {"action": "add", "content": "Current detail"},
        {"action": "remove", "old_text": "Obsolete"},
    ], store=store))
    pending_id = pending["pending_id"]
    diff = handle_pending_subcommand(wa.MEMORY, ["diff", pending_id], memory_store=store)
    assert "Add (1/2)" in diff and "Remove (2/2)" in diff
    assert "15 → 14 / 18 chars" in diff
    assert "Approved 1" in handle_pending_subcommand(wa.MEMORY, ["approve", pending_id], memory_store=store)
    assert store._entries_for("memory") == ["Current detail"]


@pytest.fixture
def scope():
    return wa.WriteScope("telegram", "work", "-42", "9", "work:telegram:42:9", "session-a")


def _memory_add(scope, store, content):
    with wa.capture_staged_writes(scope, lambda _: None):
        return json.loads(memory_tool("add", "memory", content, store=store))


@pytest.mark.parametrize(
    "different",
    [
        {"profile": "other"},
        {"chat_id": "-99"},
        {"thread_id": "10"},
        {"session_key": "other-route"},
        {"session_id": "session-after-new"},
    ],
)
def test_session_approval_requires_all_scope_fields(scope, different):
    store = MemoryStore()
    record_id = _memory_add(scope, store, "Proposed entry")["pending_id"]
    other = replace(scope, **different)
    command = ["approve-session", record_id]

    denied = handle_pending_subcommand(wa.MEMORY, command, memory_store=store, scope=other)
    assert "requires a pending write from this profile" in denied
    assert wa.get_pending(wa.MEMORY, record_id)
    assert not store._entries_for("memory")

    accepted = handle_pending_subcommand(wa.MEMORY, command, memory_store=store, scope=scope)
    assert "Approved 1" in accepted and "Allowed subsequent memory writes" in accepted
    assert not wa.get_pending(wa.MEMORY, record_id)
    direct = _memory_add(scope, store, "Same session entry")
    assert direct["success"] and not direct.get("staged")
    assert store._entries_for("memory") == ["Proposed entry", "Same session entry"]
    assert _memory_add(other, store, "Different session entry")["staged"]


def test_failed_apply_does_not_grant_session_permission(scope):
    store = MemoryStore(memory_char_limit=26)
    record_id = _memory_add(scope, store, "Pending entry")["pending_id"]
    assert store.add("memory", "Entry added independently")["success"]
    response = handle_pending_subcommand(
        wa.MEMORY, ["approve-session", record_id], memory_store=store, scope=scope)
    assert "Approved 0" in response
    assert wa.get_pending(wa.MEMORY, record_id)
    assert _memory_add(scope, store, "Entry added independently")["staged"]


def test_session_approval_does_not_cover_unattended_review(scope):
    store = MemoryStore()
    record_id = _memory_add(scope, store, "Proposed entry")["pending_id"]
    assert "Approved 1" in handle_pending_subcommand(
        wa.MEMORY, ["approve-session", record_id], memory_store=store, scope=scope)
    token = set_current_write_origin("background_review")
    try:
        assert _memory_add(scope, store, "Review entry")["staged"]
    finally:
        reset_current_write_origin(token)


def test_inherited_capture_does_not_grant_a_different_bound_session(scope):
    store = MemoryStore()
    record_id = _memory_add(scope, store, "Proposed entry")["pending_id"]
    assert "Approved 1" in handle_pending_subcommand(
        wa.MEMORY, ["approve-session", record_id], memory_store=store, scope=scope)
    with scoped_current_session_id("delegated-child-session"):
        assert _memory_add(scope, store, "Child entry")["staged"]
