"""Typed boundaries for the step tools used by the execution engine.

Agent method annotations define input types. Result envelopes and the data
fields consumed by the DAG are checked before the engine applies updates.
"""
from __future__ import annotations

import inspect
import types
from functools import lru_cache
from typing import Any, Union, get_args, get_origin, get_type_hints

from engine.tool_runtime import ToolRuntimeError


# Optional fields: blocked steps may omit data or return only part of it.
DATA_TYPES = {
    "combat_step.calculate_hit": {"hit": bool, "hit_roll": int | None},
    "combat_step.calculate_damage": {"damage": int},
    "combat_step.check_death": {"target_defeated": bool, "projected_health": int | None,
                               "health_key": str | None, "target_health_before": int | None},
    "combat_step.apply_combat_result": {"attack_applied": bool, "target_defeated": bool,
                                        "target_health_after": int | None},
    "combat_step.calculate_target_reaction": {"reaction_type": str, "retaliation_damage": int},
    "combat_step.apply_target_reaction": {"player_health_after": int | None, "reaction_applied": bool},
    "persuasion_step.analyze_relationship": {"relationship_score": int, "relationship_modifier": int},
    "persuasion_step.analyze_reputation": {"reputation_score": int, "reputation_modifier": int},
    "persuasion_step.calculate_persuasion_chance": {"persuasion_chance": int, "roll": int | None,
                                                   "persuasion_success": bool},
    "persuasion_step.apply_persuasion_result": {"social_action": str, "relationship_event": str | None,
                                                "persuasion_success": bool},
    "dialogue_step.analyze_npc_attitude": {"npc_attitude": str, "attitude_modifier": int,
                                           "episodic_memory_signal": dict},
    "dialogue_step.analyze_dialogue_context": {"dialogue_location": str, "dialogue_tone": str,
                                               "dialogue_topic": str},
    "dialogue_step.choose_dialogue_strategy": {"dialogue_strategy": str},
    "dialogue_step.apply_dialogue_result": {},
    "event_step.calculate_event_probabilities": {"event_probabilities": dict, "requested_location": str | None},
    "event_step.sample_event": {"selected_event": str},
    "event_step.check_event_plausibility": {"event_plausible": bool, "plausibility_reason": str},
    "event_step.detect_conflict": {"conflict_detected": bool, "conflict_participants": list[str],
                                   "conflict_reason": str, "conflict_severity": int, "conflict_type": str},
    "event_step.escalate_conflict": {"conflict_record": dict | None, "conflict_resolution_hint": str,
                                    "conflict_status": str, "escalated_conflict_severity": int},
    "event_step.apply_event_result": {"final_event": str},
    "event_step.generate_followup_event": {"followup_event": dict | None},
}


def validate_type(value: Any, expected: Any, path: str) -> None:
    if expected is Any:
        return
    origin = get_origin(expected)
    args = get_args(expected)
    if origin in (Union, types.UnionType):
        for option in args:
            try:
                validate_type(value, option, path)
                return
            except ToolRuntimeError:
                pass
        raise ToolRuntimeError(f"{path}: expected {expected}")
    if origin is list or expected is list:
        if not isinstance(value, list):
            raise ToolRuntimeError(f"{path}: expected list")
        if args:
            for index, item in enumerate(value):
                validate_type(item, args[0], f"{path}[{index}]")
        return
    if origin is dict or expected is dict:
        if not isinstance(value, dict):
            raise ToolRuntimeError(f"{path}: expected dict")
        if args:
            for key, item in value.items():
                validate_type(key, args[0], f"{path}.key")
                validate_type(item, args[1], f"{path}.value")
        return
    if expected in (int, float, bool, str, type(None)):
        valid = type(value) is expected
    elif isinstance(expected, type):
        valid = isinstance(value, expected)
    else:
        raise ToolRuntimeError(f"{path}: unsupported annotation {expected}")
    if not valid:
        raise ToolRuntimeError(f"{path}: expected {getattr(expected, '__name__', expected)}")


@lru_cache(maxsize=128)
def _hints(function):
    return get_type_hints(function)


class TypedToolRuntime:
    """Validate a registered tool call once, without retrying side effects."""

    def call(self, name: str, function, **inputs: Any) -> dict[str, Any]:
        if name not in DATA_TYPES:
            raise ToolRuntimeError(f"Unknown typed tool: {name}")
        signature = inspect.signature(function)
        try:
            bound = signature.bind(**inputs)
        except TypeError as error:
            raise ToolRuntimeError(f"{name}: {error}") from error
        bound.apply_defaults()
        hints = _hints(getattr(function, "__func__", function))
        for key, value in bound.arguments.items():
            if key not in hints:
                raise ToolRuntimeError(f"{name}: input {key} has no type annotation")
            validate_type(value, hints[key], f"{name}.input.{key}")
        return self.validate_result(name, function(**inputs))

    @staticmethod
    def validate_result(name: str, result: Any) -> dict[str, Any]:
        if not isinstance(result, dict):
            raise ToolRuntimeError(f"{name}: output must be a dict")
        for key, expected in (("success", bool), ("message", str), ("state_updates", dict)):
            if key not in result:
                raise ToolRuntimeError(f"{name}: missing output {key}")
            validate_type(result[key], expected, f"{name}.output.{key}")
        if "data" in result:
            validate_type(result["data"], dict, f"{name}.output.data")
            for key, expected in DATA_TYPES[name].items():
                if key in result["data"]:
                    validate_type(result["data"][key], expected, f"{name}.output.data.{key}")
        return result
