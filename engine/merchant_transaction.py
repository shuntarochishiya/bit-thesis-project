"""Deterministic merchant sale; isolated from existing tavern transactions.

The caller provides a stable request_id; retries of the same purchase must not
charge twice, including after a process restart backed by SQLite.
"""

from __future__ import annotations

from typing import Any

# Prototype catalog, intentionally independent of TavernAgent drinks/rooms.
MERCHANT_CATALOG = {
    "rope": 10,
    "torch": 5,
    "healing_herb": 8,
}


class MerchantPurchaseRejected(ValueError):
    pass


def discounted_price(base_price: int, percent: int) -> int:
    """Integer coins, round up, never grant free items through a discount."""
    if type(base_price) is not int or base_price <= 0:
        raise ValueError("Invalid base price")
    if type(percent) is not int or not 0 <= percent <= 20:
        raise ValueError("Invalid discount")
    return max(1, (base_price * (100 - percent) + 99) // 100)


def catalog_for_state(state: dict[str, Any]) -> dict[str, Any]:
    discount = state.get("merchant_discount_percent", 0)
    return {
        "discount_percent": discount,
        "items": [
            {"item_id": key, "base_price": price,
             "price": discounted_price(price, discount)}
            for key, price in MERCHANT_CATALOG.items()
        ],
    }


def purchase_item(manager: Any, item_id: str, request_id: str) -> dict[str, Any]:
    """Atomic gold/inventory/offer update with durable idempotency receipts.

    Rejected purchases leave all game state untouched. A reused request_id
    for a DIFFERENT item is an error, rather than a second purchase.
    """
    if item_id not in MERCHANT_CATALOG:
        raise MerchantPurchaseRejected("Unknown merchant item")
    if not isinstance(request_id, str) or not 1 <= len(request_id) <= 128:
        raise MerchantPurchaseRejected("A stable request_id (1..128 characters) is required")

    result: dict[str, Any] = {}

    def compute(state: dict[str, Any]) -> dict[str, Any]:
        receipts = list(state.get("merchant_purchase_receipts", []))
        prior = next((r for r in receipts if r["request_id"] == request_id), None)
        if prior is not None:
            if prior["item_id"] != item_id:
                raise MerchantPurchaseRejected("request_id was used for another item")
            result.update({**prior, "replayed": True})
            return {}

        if state.get("merchant_hostile", False) or state.get("merchant_health", 100) <= 0:
            raise MerchantPurchaseRejected("The merchant cannot trade right now")

        discount = state.get("merchant_discount_percent", 0)
        base_price = MERCHANT_CATALOG[item_id]
        price = discounted_price(base_price, discount)
        gold = state["gold"]
        if gold < price:
            raise MerchantPurchaseRejected("Not enough gold")

        receipt = {
            "request_id": request_id,
            "item_id": item_id,
            "base_price": base_price,
            "discount_percent": discount,
            "paid_price": price,
            "gold_after": gold - price,
        }
        result.update({**receipt, "replayed": False})
        return {
            "gold": gold - price,
            "inventory": [*state["inventory"], item_id],
            "merchant_discount_percent": 0,
            "merchant_purchase_receipts": [*receipts, receipt],
        }

    accepted = manager.atomic_update(
        compute, source="MerchantTransaction", reason=f"Merchant purchase: {item_id}"
    )
    if not accepted:
        raise RuntimeError("Merchant purchase CAS transaction rejected")
    return result
