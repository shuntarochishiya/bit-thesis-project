"""Small server-authoritative shop for the Unity prototype."""
from uuid import UUID

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

# Prototype prices and quantities. State owns remaining quantities after first purchase.
ITEMS = {
    "bread": ("Bread", 5, 12),
    "healing_potion": ("Healing potion", 18, 5),
    "travel_cloak": ("Travel cloak", 25, 4),
}


def catalog(state):
    stock = state.get("shop_stock", {})
    discount = max(0, min(50, int(state.get("merchant_discount_percent", 0))))
    items = []
    for key, (name, price, initial) in ITEMS.items():
        items.append({"id": key, "name": name, "base_price": price,
                      "price": max(1, (price * (100 - discount) + 99) // 100),
                      "stock": stock.get(key, initial)})
    return {"items": items, "gold": state.get("gold", 0),
            "discount": discount, "available": not state.get("merchant_hostile", False)
            and state.get("merchant_health", 100) > 0
            and state.get("player_health", 100) > 0}


class Purchase(BaseModel):
    item_id: str
    request_id: UUID


def create_shop_router(manager, turn_lock):
    router = APIRouter(prefix="/shop")

    @router.get("/catalog")
    def get_catalog():
        with turn_lock:
            return catalog(manager.get_state())

    @router.post("/buy")
    def buy(data: Purchase):
        if data.item_id not in ITEMS:
            raise HTTPException(404, "Unknown item")
        key = str(data.request_id)
        result = {}

        def compute(state):
            receipts = dict(state.get("shop_receipts", {}))
            if key in receipts:
                if receipts[key]["item_id"] != data.item_id:
                    raise HTTPException(409, "Request ID already used for another item")
                result.update(receipts[key])
                return {}
            view = catalog(state)
            item = next(i for i in view["items"] if i["id"] == data.item_id)
            if not view["available"]:
                raise HTTPException(409, "Merchant is unavailable")
            if item["stock"] <= 0:
                raise HTTPException(409, "Out of stock")
            if view["gold"] < item["price"]:
                raise HTTPException(409, "Not enough gold")
            stock = dict(state.get("shop_stock", {}))
            stock[data.item_id] = item["stock"] - 1
            receipt = {"item_id": data.item_id, "price": item["price"],
                       "request_id": key}
            receipts[key] = receipt
            # Keep recent receipts for safe retries; older IDs are no longer deduplicated.
            receipts = dict(list(receipts.items())[-100:])
            events = list(state.get("recent_events", []))
            events.append({"type": "merchant_purchase", **receipt})
            result.update(receipt)
            return {"gold": view["gold"] - item["price"], "shop_stock": stock,
                    "inventory": list(state.get("inventory", [])) + [data.item_id],
                    "merchant_discount_percent": 0, "shop_receipts": receipts,
                    "recent_events": events[-100:]}

        with turn_lock:
            if not manager.atomic_update(compute, source="MerchantShop",
                                         reason="Purchase " + data.item_id):
                raise HTTPException(409, "State update rejected")
            return {"receipt": result, "catalog": catalog(manager.get_state())}

    return router
