"""Compile named composite agents into primitive DAG tasks before execution.

Composite nodes are planning-time macros, not executable agents. Expansion
preserves dependencies, namespaced IDs and the existing runtime contracts.
"""
from __future__ import annotations

import copy
from typing import Any, Mapping


# Built-in composition for the existing tavern service flow. Child operations
# are the same preconditions previously listed directly in task_templates.json.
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
        plan = copy.deepcopy(plan)
        ids = [task.get('task_id') for task in plan]
        if len(set(ids)) != len(ids) or any(not isinstance(i, str) or not i for i in ids):
            raise ValueError('Composite expansion requires unique nonempty task IDs')
        composite_nodes = {task['task_id']: task for task in plan if task.get('agent') == 'composite'}
        outputs: dict[str, list[str]] = {}
        replacements: dict[str, list[dict[str, Any]]] = {}
        for outer_id, outer in composite_nodes.items():
            definition_name = outer.get('template')
            if not isinstance(definition_name, str) or definition_name not in self.definitions:
                raise ValueError(f'Unknown composite template {definition_name!r} at {outer_id!r}')
            children = copy.deepcopy(self.definitions[definition_name])
            if not isinstance(children, list) or not children:
                raise ValueError(f'Composite {definition_name!r} must have at least one child')
            child_ids = [node.get('task_id') for node in children]
            if len(set(child_ids)) != len(child_ids) or any(not isinstance(i, str) or not i for i in child_ids):
                raise ValueError(f'Composite {definition_name!r} has invalid child IDs')
            child_set = set(child_ids)
            dependents: set[str] = set()
            for child in children:
                if child.get('agent') == 'composite':
                    raise ValueError('Nested composite agents are not supported yet')
                deps = child.get('depends_on', [])
                if not isinstance(deps, list) or any(dep not in child_set for dep in deps):
                    raise ValueError(f'Composite {definition_name!r} contains external dependency')
                dependents.update(deps)
            terminal_ids = [f'{outer_id}.{child_id}' for child_id in child_ids if child_id not in dependents]
            outputs[outer_id] = terminal_ids
            expanded_children = []
            for child in children:
                original_deps = child.get('depends_on', [])
                child['task_id'] = f"{outer_id}.{child['task_id']}"
                child['depends_on'] = [f'{outer_id}.{dep}' for dep in original_deps]
                if not original_deps:
                    child['depends_on'].extend(outer.get('depends_on', []))
                expanded_children.append(child)
            replacements[outer_id] = expanded_children
        result = []
        for task in plan:
            if task['task_id'] in replacements:
                result.extend(replacements[task['task_id']])
            else:
                result.append(task)
        for task in result:
            expanded_deps = []
            for dep in task.get('depends_on', []):
                expanded_deps.extend(outputs.get(dep, [dep]))
            task['depends_on'] = list(dict.fromkeys(expanded_deps))
        # Child names must not shadow existing IDs or another expanded child.
        final_ids = [task['task_id'] for task in result]
        if len(set(final_ids)) != len(final_ids):
            raise ValueError('Composite expansion introduced duplicate task IDs')
        return result
