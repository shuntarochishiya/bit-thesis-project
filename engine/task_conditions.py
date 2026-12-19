"""Declarative runtime conditions for explicitly skippable, read-only steps."""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping


# These steps have no state effects and have a known result for the skipped case.
SKIPPABLE_STEPS = frozenset({
    ("combat_step", "calculate_damage"),
    ("combat_step", "calculate_target_reaction"),
})


def validate_condition(task: Mapping[str, Any]) -> None:
    if "when_result" not in task:
        return
    condition = task["when_result"]
    task_id = task.get("task_id")
    if (task.get("agent"), task.get("step")) not in SKIPPABLE_STEPS:
        raise ValueError(f"{task_id}: this step cannot be conditionally skipped")
    if not isinstance(condition, dict) or set(condition) != {"task_id", "path", "equals", "otherwise"}:
        raise ValueError(f"{task_id}: invalid when_result")
    if condition["task_id"] not in task.get("depends_on", []):
        raise ValueError(f"{task_id}: condition must reference a direct dependency")
    path = condition["path"]
    if not isinstance(path, list) or not path or not all(isinstance(p, str) and p for p in path):
        raise ValueError(f"{task_id}: condition path must contain field names")
    if type(condition["equals"]) not in (bool, str, int, type(None)):
        raise ValueError(f"{task_id}: condition equals must be a scalar")
    fallback = condition["otherwise"]
    if (not isinstance(fallback, dict) or type(fallback.get("success")) is not bool
        or not isinstance(fallback.get("message"), str)
        or fallback.get("state_updates") != {} or not isinstance(fallback.get("data"), dict)):
        raise ValueError(f"{task_id}: otherwise must be a result without state updates")


def skipped_result(task: Mapping[str, Any], completed: Mapping[str, Any],
                   action_blocked: bool = False) -> dict[str, Any] | None:
    """Return a declared result only for a known, successful dependency.

    Missing or failed inputs run the original tool so its normal handling remains
    available. Blocked actions also use the original tool's blocked response.
    """
    condition = task.get("when_result")
    if condition is None or action_blocked:
        return None
    source = completed.get(condition["task_id"])
    if not isinstance(source, dict) or source.get("success") is not True:
        return None
    value: Any = source
    for part in condition["path"]:
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    expected = condition["equals"]
    if type(value) is not type(expected) or value == expected:
        return None
    result = deepcopy(condition["otherwise"])
    result["condition_skipped"] = True
    return result
