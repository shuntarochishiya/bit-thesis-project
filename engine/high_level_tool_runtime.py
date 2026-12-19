"""Contracts for high-level tools invoked by the execution engine.

Validation never retries a call. Some legacy agents have internal side effects;
output validation cannot undo those effects. Tavern validation runs inside its
existing atomic transaction, before the manager commits the returned updates.
"""
from __future__ import annotations

import inspect
from typing import Any

from engine.tool_runtime import ToolRuntimeError
from engine.typed_tool_runtime import validate_type


STATE = dict[str, Any]
TARGET = str | None
RESULT = {"success": bool, "message": str, "state_updates": STATE}

INPUTS = {
    "validation.execute": {"player_input": str, "intent": str, "target": TARGET, "game_state": STATE},
    "consequence.evaluate": {"player_input": str, "intent": str, "target": TARGET,
                             "game_state": STATE, "relevant_memory": list[str]},
    "combat.execute": {"game_state": STATE, "target": TARGET},
    "persuasion.execute": {"game_state": STATE},
    "dialogue.execute": {"game_state": STATE, "target": TARGET, "player_input": str,
                         "relevant_memory": list[Any] | None, "npc_context": STATE | None,
                         "consequence_result": STATE | None},
    "dialogue_generator.execute": {"dialogue_result": STATE, "game_state": STATE | None},
    "dialogue_validator.validate": {"generated_result": STATE, "dialogue_decision": STATE | None,
                                    "game_state": STATE | None},
    "exploration.execute": {"game_state": STATE, "player_input": str},
    "tavern.execute": {"game_state": STATE, "player_input": str},
    "narrative.generate": {"player_input": str, "intent": str, "target": TARGET,
                           "game_state": STATE, "execution_result": str, "memory_events": list[str]},
}

OUTPUTS = {name: RESULT for name in INPUTS}
OUTPUTS.update({
    "consequence.evaluate": {"allow_action": bool, "reason": str, "state_updates": STATE},
    "dialogue_generator.execute": {**RESULT, "player_response": str},
    "dialogue_validator.validate": {**RESULT, "player_response": str},
    "narrative.generate": str,
})


class HighLevelToolRuntime:
    """Check inputs before invocation and outputs before returning to the engine."""

    def call(self, name: str, function, **inputs: Any) -> Any:
        if name not in INPUTS:
            raise ToolRuntimeError(f"Unknown high-level tool: {name}")
        try:
            bound = inspect.signature(function).bind(**inputs)
        except TypeError as error:
            raise ToolRuntimeError(f"{name}: {error}") from error
        bound.apply_defaults()
        schema = INPUTS[name]
        for field, value in bound.arguments.items():
            if field not in schema:
                raise ToolRuntimeError(f"{name}: no input contract for {field}")
            validate_type(value, schema[field], f"{name}.input.{field}")

        result = function(**inputs)
        output = OUTPUTS[name]
        if output is str:
            validate_type(result, str, f"{name}.output")
            return result
        if not isinstance(result, dict):
            raise ToolRuntimeError(f"{name}: output must be a dict")
        for field, expected in output.items():
            if field not in result:
                raise ToolRuntimeError(f"{name}: missing output {field}")
            validate_type(result[field], expected, f"{name}.output.{field}")
        if "data" in result:
            validate_type(result["data"], STATE, f"{name}.output.data")
        return result
