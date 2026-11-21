"""Bridge deterministic action outcomes to episodic and semantic memory.

Narrative memory records an *attempt*, not necessarily a completed action.
The Game State Manager, not historical records, remains authoritative for gold.
"""
from copy import deepcopy

MONETARY_TAVERN_ACTIONS = frozenset({"buy_drink", "buy_food", "rent_room", "leave_tip"})


def outcome_from_tavern_result(result):
    """Return trustworthy outcome metadata from a deterministic agent result.

    Refuse to classify arbitrary dialogue or non-monetary tavern services.
    """
    if not isinstance(result, dict):
        return None
    data = result.get("data") or {}
    if not isinstance(data, dict):
        return None
    action_type = data.get("action_type")
    if action_type not in MONETARY_TAVERN_ACTIONS:
        return None
    success = result.get("success")
    if not isinstance(success, bool):
        raise ValueError("Tavern transaction success must be boolean")
    status = "completed" if success else "refused"
    result_updates = result.get("state_updates") or {}
    if not isinstance(result_updates, dict):
        raise ValueError("Invalid tavern state updates")
    before = data.get("gold_before")
    after = data.get("gold_after")
    if before is not None and after is not None:
        if isinstance(before, bool) or isinstance(after, bool) or not isinstance(before, int) or not isinstance(after, int):
            raise ValueError("Invalid gold accounting in tavern result")
        if not success and before != after:
            raise ValueError("Refused tavern action claims gold deduction")
    if not success and ("gold" in result_updates and before is not None and result_updates["gold"] != before):
        raise ValueError("Refused tavern action cannot deduct gold")
    return {
        "type": "tavern_transaction",
        "action": action_type,
        "status": status,
        "completed": success,
        "gold_before": before,
        "gold_after": after,
    }


def annotate_service_memory(memory_system, memory_item, tavern_result):
    """Persist outcome metadata; return a copy enriched for vector embedding.

    In particular, the prefix *never* says a refused purchase happened. This
    function does not write game state or replay a transaction.
    """
    outcome = outcome_from_tavern_result(tavern_result)
    if outcome is None:
        return memory_item
    if not isinstance(memory_item, dict):
        raise TypeError("Memory event must be a dictionary")
    memory_item["action_outcome"] = outcome
    memory_system.save_memory()  # add_event() already saved the base event
    embedding_item = deepcopy(memory_item)
    status = "COMPLETED" if outcome["completed"] else "REFUSED (attempt only; no purchase)"
    embedding_item["system_result"] = (
        f"[Transaction status: {status}; action: {outcome['action']}]\n"
        + str(embedding_item.get("system_result") or "")
    )
    print(f"[MEMORY OUTCOME] action={outcome['action']} status={outcome['status']} "
          f"gold_before={outcome['gold_before']} gold_after={outcome['gold_after']}")
    return embedding_item
