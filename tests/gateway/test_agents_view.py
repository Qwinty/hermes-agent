"""The /agents presentation joins a unit's live activity to call-wide task indexes."""

from dataclasses import dataclass

from agent.subagents.background import _children_activity_from_token
from agent.subagents.progress import child_route_metadata, reasoning_effort_label
from gateway.subagent_status_view import agents_delegation_lines, agents_model_badge


@dataclass
class _Child:
    model: str
    reasoning_config: dict
    _delegate_route: dict


def test_grouped_model_map_tasks_keep_their_own_models_efforts_and_goals():
    deep = _Child("gpt-example", {"effort": "xhigh"}, {"backend": "model_map", "label": "deep"})
    inherited = _Child("inherited-model", {"enabled": False}, {})
    activity = _children_activity_from_token([(2, "read_file", 98), (4, None, 93)], 100)
    activity[0].update(child_route_metadata(deep))
    activity[1].update(child_route_metadata(inherited))
    text = "\n".join(agents_delegation_lines({
        "delegation_id": "unit-2", "status": "running", "task_indexes": [1, 3],
        "goals": ["Other unit", "Read the tests", "Still another unit", "Check the docs"],
        "children_activity": activity,
    }))
    assert "child 2" in text and "deep" in text and "gpt-example" in text and "[xhigh]" in text
    assert "read_file" in text and "Read the tests" in text
    assert "child 4" in text and "inherited-model" in text and "[none]" in text and "Check the docs" in text
    assert "Other unit" not in text and "Still another unit" not in text


def test_legacy_rows_keep_batch_activity_and_single_child_model():
    badge = agents_model_badge("parent", reasoning_effort_label({"effort": "medium"}))
    assert badge == " · \x60parent\x60 [medium]"
    assert "old-model" in agents_delegation_lines({
        "delegation_id": "legacy", "status": "running", "model": "old-model", "goal": "Validate routing",
    })[0]
    lines = agents_delegation_lines({
        "delegation_id": "legacy-batch", "status": "running", "goals": ["One", "Two"],
        "children_activity": _children_activity_from_token([(1, "read_file", 5), (2, None, 6)], 10),
    })
    assert "read_file" in lines[1] and "One" in lines[1]
    assert "Two" in lines[2]
