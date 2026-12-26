"""Server-authoritative player inventory and consumable item actions."""
from collections import Counter
from uuid import UUID

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

MAX_HEALTH = 100
HEALING_POTION_RESTORE = 40

ITEMS = {
    "small knife": ("Small knife", "A basic weapon.", False),
    "map": ("Map", "A map of the surrounding area.", False),
    "bread": ("Bread", "Food. Its effect is not implemented yet.", False),
    "healing_potion": (
        "Healing potion",
        "Restores up to 40 HP. Cannot raise health above 100.",
        True,
    ),
    "travel_cloak": ("Travel cloak", "A travel cloak. Its effect is not implemented yet.", False),
}


def inventory_view(state):
    inventory = state.get("inventory", [])
    counts = Counter(str(item) for item in inventory)
    health = max(0, min(MAX_HEALTH, int(state.get("player_health", MAX_HEALTH))))
    result = []
    ordered_ids = list(ITEMS)
    ordered_ids.extend(sorted(item_id for item_id in counts if item_id not in ITEMS))
    for item_id in ordered_ids:
        quantity = counts.get(item_id, 0)
        if quantity <= 0:
            continue
        name, description, consumable = ITEMS.get(
            item_id,
            (item_id.replace("_", " ").title(), "No item action is configured yet.", False),
        )
        result.append({
            "id": item_id,
            "name": name,
            "description": description,
            "quantity": quantity,
            "usable": bool(consumable and health < MAX_HEALTH and health > 0),
        })
    return {
        "items": result,
        "player_health": health,
        "max_health": MAX_HEALTH,
    }


class UseItem(BaseModel):
    item_id: str
    request_id: UUID


def create_inventory_router(manager, turn_lock):
    router = APIRouter(prefix="/inventory")

    @router.get("")
    def get_inventory():
        with turn_lock:
            return inventory_view(manager.get_state())

    @router.post("/use")
    def use_item(data: UseItem):
        item_id = data.item_id.strip().lower()
        if item_id not in ITEMS:
            raise HTTPException(status_code=404, detail="Unknown inventory item")
        if item_id != "healing_potion":
            raise HTTPException(status_code=409, detail="This item cannot be used yet")

        request_key = str(data.request_id)
        outcome = {}

        def compute(state):
            receipts = dict(state.get("inventory_use_receipts", {}))
            previous = receipts.get(request_key)
            if previous is not None:
                if previous.get("item_id") != item_id:
                    raise HTTPException(
                        status_code=409,
                        detail="Request ID already used for another item",
                    )
                outcome.update(previous)
                outcome["replayed"] = True
                return {}

            health_before = int(state.get("player_health", MAX_HEALTH))
            if health_before <= 0:
                raise HTTPException(status_code=409, detail="A defeated player cannot use items")
            if health_before >= MAX_HEALTH:
                raise HTTPException(status_code=409, detail="Health is already full")

            inventory = list(state.get("inventory", []))
            try:
                inventory.remove(item_id)
            except ValueError:
                raise HTTPException(status_code=409, detail="No healing potion in inventory")

            health_after = min(MAX_HEALTH, health_before + HEALING_POTION_RESTORE)
            receipt = {
                "item_id": item_id,
                "request_id": request_key,
                "health_before": health_before,
                "health_after": health_after,
                "healed": health_after - health_before,
                "replayed": False,
            }
            receipts[request_key] = receipt
            receipts = dict(list(receipts.items())[-100:])
            events = list(state.get("recent_events", []))
            events.append({"type": "item_used", **receipt})
            outcome.update(receipt)
            return {
                "inventory": inventory,
                "player_health": health_after,
                "inventory_use_receipts": receipts,
                "recent_events": events[-100:],
            }

        with turn_lock:
            if not manager.atomic_update(
                compute,
                source="PlayerInventory",
                reason="Use healing potion",
            ):
                raise HTTPException(status_code=409, detail="Inventory state update rejected")
            state_after = manager.get_state()
            receipt = dict(outcome)
            healed = int(receipt.get("healed", 0))
            message = (
                f"Healing potion used. Restored {healed} HP."
                if not receipt.get("replayed")
                else f"Previous potion use confirmed. Restored {healed} HP."
            )
            return {
                "success": True,
                "message": message,
                "receipt": receipt,
                "inventory": inventory_view(state_after),
            }

    return router
