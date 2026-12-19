"""Single-lock deterministic tavern transaction, including the NPC outbox.

The action is calculated from the manager's *current* state inside atomic_update,
not from the potentially stale DAG planning snapshot. Network/LLM calls must
never be made in this callback. A failed SQLite CAS propagates as an error;
never blindly replay a committed action after a timeout.
"""
from uuid import uuid4
from engine.high_level_tool_runtime import HighLevelToolRuntime


class TavernTransactionRejected(RuntimeError):
    """The manager rejected a computed tavern state update."""


def commit_tavern_action(manager, tavern_agent, player_input, target=None, tool_runtime=None):
    result_holder = {}

    def compute(current_state):
        runtime = tool_runtime or HighLevelToolRuntime()
        result = runtime.call("tavern.execute", tavern_agent.execute,
                              game_state=current_state, player_input=player_input)
        if not isinstance(result, dict) or not isinstance(result.get("state_updates"), dict):
            raise ValueError("TavernAgent returned an invalid action result")
        data = result.get("data") or {}
        updates = dict(result["state_updates"])

        # Ensure monetary results are internally consistent before committing.
        action = data.get("action_type")
        monetary = {"buy_drink", "buy_food", "rent_room", "leave_tip"}
        if action in monetary:
            old_gold = current_state["gold"]
            new_gold = updates.get("gold", old_gold)
            if result.get("success"):
                amount = data.get("tip_amount") if action == "leave_tip" else data.get("price")
                if not isinstance(amount, int) or isinstance(amount, bool) or amount <= 0:
                    raise ValueError("Successful tavern payment lacks a valid positive amount")
                if new_gold != old_gold - amount or new_gold < 0:
                    raise ValueError("Tavern payment does not match the charged amount")
            elif new_gold != old_gold:
                raise ValueError("Rejected tavern purchase cannot change gold")

        relationship_event = data.get("relationship_event")
        if result.get("success") and relationship_event and target:
            outbox = list(current_state.get("pending_npc_events", []))
            outbox.append({
                "id": f"npc_tx_{uuid4().hex}",
                "npc_id": target,
                "event_type": relationship_event,
                "related_entity": data.get("related_entity", "player"),
                "source": data.get("memory_source", "experienced"),
                "confidence": float(data.get("memory_confidence", 1.0)),
            })
            updates["pending_npc_events"] = outbox

        result_holder["value"] = result
        return updates

    committed = manager.atomic_update(
        compute,
        source="TavernAgent",
        reason=f"Tavern service: {tavern_agent.detect_service_action(player_input)}",
    )
    if not committed:
        raise TavernTransactionRejected("Tavern state transaction was rejected")
    return result_holder["value"]
