"""Compile declarative composite agents into primitive DAG tasks."""
from __future__ import annotations

import copy
from typing import Any, Mapping

from engine.dag_scheduler import DAGScheduler


DEFAULT_COMPOSITES = {
    "tavern_preconditions": [
        {"task_id": "validate_location", "agent": "precondition", "check": "validate_location", "fallback": "safe_precondition_response", "depends_on": []},
        {"task_id": "check_player_resources", "agent": "precondition", "check": "check_player_resources", "fallback": "safe_precondition_response", "depends_on": []},
        {"task_id": "check_target_status", "agent": "precondition", "check": "check_target_status", "fallback": "safe_precondition_response", "depends_on": []},
    ],
}


class CompositeAgentCompiler:
    def __init__(self, definitions: Mapping[str, list[dict[str, Any]]] | None = None):
        self.definitions = copy.deepcopy(dict(DEFAULT_COMPOSITES if definitions is None else definitions))

    def expand(self, plan: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Expand each composite in its own scope, without modifying the input."""
        result = self._expand_scope(plan, ())
        DAGScheduler().validate_plan(result)
        return result

    @staticmethod
    def _validate_scope(plan: list[dict[str, Any]]) -> None:
        if not isinstance(plan, list) or not plan:
            if plan == []:
                return
            raise ValueError("A composite scope must be a list of tasks")
        ids: set[str] = set()
        for task in plan:
            if not isinstance(task, dict):
                raise ValueError("Composite tasks must be dictionaries")
            task_id = task.get("task_id")
            if not isinstance(task_id, str) or not task_id or task_id in ids:
                raise ValueError("Composite scope requires unique nonempty task IDs")
            ids.add(task_id)
        for task in plan:
            deps = task.get("depends_on", [])
            if not isinstance(deps, list) or any(
                not isinstance(dep, str) or dep not in ids for dep in deps
            ):
                raise ValueError(f"Invalid or external dependency in {task['task_id']!r}")
        DAGScheduler().validate_plan(plan)

    def _expand_scope(
        self, plan: list[dict[str, Any]], stack: tuple[str, ...]
    ) -> list[dict[str, Any]]:
        self._validate_scope(plan)
        plan = copy.deepcopy(plan)
        outputs: dict[str, list[str]] = {}
        replacements: dict[str, list[dict[str, Any]]] = {}
        for outer in plan:
            if outer.get("agent") != "composite":
                continue
            outer_id = outer["task_id"]
            name = outer.get("template")
            if not isinstance(name, str) or name not in self.definitions:
                raise ValueError(f"Unknown composite template {name!r} at {outer_id!r}")
            if name in stack:
                raise ValueError(f"Recursive composite template: {' -> '.join((*stack, name))}")
            definition = self.definitions[name]
            if not isinstance(definition, list) or not definition:
                raise ValueError(f"Composite {name!r} must have at least one child")
            children = self._expand_scope(definition, (*stack, name))
            depended_on = {dep for child in children for dep in child.get("depends_on", [])}
            outputs[outer_id] = [
                f"{outer_id}.{child['task_id']}" for child in children
                if child["task_id"] not in depended_on
            ]
            expanded = []
            for child in children:
                local_id = child["task_id"]
                deps = child.get("depends_on", [])
                child["task_id"] = f"{outer_id}.{local_id}"
                child["depends_on"] = [f"{outer_id}.{dep}" for dep in deps]
                if not deps:
                    child["depends_on"].extend(outer.get("depends_on", []))
                expanded.append(child)
            replacements[outer_id] = expanded

        result = []
        for task in plan:
            result.extend(replacements.get(task["task_id"], [task]))
        for task in result:
            deps = []
            for dep in task.get("depends_on", []):
                deps.extend(outputs.get(dep, [dep]))
            task["depends_on"] = list(dict.fromkeys(deps))
        self._validate_scope(result)
        return result
