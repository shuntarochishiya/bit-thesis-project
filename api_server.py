from __future__ import annotations

from threading import Lock
from uuid import uuid4
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from orchestration.orchestration_agent import OrchestrationAgent
from reset_support import reset_dialogue, reset_all
from engine.merchant_transaction import (
    catalog_for_state, purchase_item, MerchantPurchaseRejected
)


app = FastAPI(
    title="DynAgentGame API",
    version="1.4.0",
    description="HTTP bridge between Unity and the DynAgentGame backend.",
)

game = OrchestrationAgent()
turn_lock = Lock()
BACKEND_INSTANCE_ID = uuid4().hex

# Locations currently supported by the prototype.
# Expand this set when new Unity scenes become real game locations.
ALLOWED_LOCATIONS = {
    "old forest",
    "village",
    "town",
    "market",
    "tavern",
    "prototype_hub",
}


class InteractionRequest(BaseModel):
    text: str = Field(..., min_length=1)
    target: str | None = None


class InteractionResponse(BaseModel):
    success: bool
    player_input: str
    requested_target: str | None
    response: str
    state: dict[str, Any]
    context: dict[str, Any]


class MerchantPurchaseRequest(BaseModel):
    item_id: str = Field(..., min_length=1)
    request_id: str = Field(..., min_length=1, max_length=128)


class LocationRequest(BaseModel):
    location: str = Field(..., min_length=1)


class ResetRequest(BaseModel):
    # None means return to the backend's default starting location.
    # Unity should send the location of the currently loaded scene.
    location: str | None = None


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "service": "DynAgentGame API", "instance_id": BACKEND_INSTANCE_ID}


@app.post("/interact", response_model=InteractionResponse)
def interact(data: InteractionRequest) -> InteractionResponse:
    player_input = data.text.strip()
    target_hint = data.target.strip().lower() if data.target else None

    if not player_input:
        raise HTTPException(status_code=400, detail="Player input cannot be empty.")

    try:
        with turn_lock:
            response = game.process_player_input(
                player_input,
                target_hint=target_hint,
            )
            state = dict(game.game_state_manager.get_state())
            context = dict(game.context_manager.get_context())
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Backend turn failed: {exc}",
        ) from exc

    return InteractionResponse(
        success=True,
        player_input=player_input,
        requested_target=target_hint,
        response=str(response),
        state=state,
        context=context,
    )


@app.post("/location")
def sync_location(data: LocationRequest) -> dict[str, Any]:
    """
    Synchronize a loaded Unity scene/location with authoritative Python state.

    This is an explicit scene-transition endpoint, not part of free-form
    dialogue. The location is validated against a backend whitelist and the
    mutation goes through GameStateManager.update_state so versioning and the
    audit log remain intact.
    """
    location = data.location.strip().lower()

    if location not in ALLOWED_LOCATIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported location: {location}",
        )

    try:
        with turn_lock:
            before = game.game_state_manager.get_state()
            previous_location = str(before.get("location", "")).strip().lower()

            if previous_location != location:
                game.game_state_manager.create_snapshot(
                    label=f"before Unity location sync: {previous_location} -> {location}"
                )

                game.game_state_manager.update_state(
                    {"location": location},
                    source="UnitySceneSync",
                    reason=f"Unity loaded location: {location}",
                )

            state_after = game.game_state_manager.get_state()

            # Let ContextManager observe the authoritative location change.
            # update_after_turn already contains the project's scene-transition
            # logic that clears stale targets/conversations when location changes.
            if previous_location != location:
                game.context_manager.update_after_turn(
                    player_input=f"[Unity scene sync: {location}]",
                    intent="scene_transition",
                    target=None,
                    system_result=f"Location synchronized to {location}.",
                    game_state=state_after,
                )

            context_after = game.context_manager.get_context()

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Location synchronization failed: {exc}",
        ) from exc

    return {
        "success": True,
        "previous_location": previous_location,
        "location": location,
        "state_version": game.game_state_manager.get_version(),
        "state": dict(state_after),
        "context": dict(context_after),
    }


@app.get("/merchant/catalog")
def merchant_catalog() -> dict[str, Any]:
    with turn_lock:
        return catalog_for_state(game.game_state_manager.get_state())


@app.post("/merchant/purchase")
def merchant_purchase(data: MerchantPurchaseRequest) -> dict[str, Any]:
    try:
        with turn_lock:
            receipt = purchase_item(
                game.game_state_manager,
                item_id=data.item_id,
                request_id=data.request_id,
            )
            state = game.game_state_manager.get_state()
    except MerchantPurchaseRejected as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        # Do not retry with a NEW request_id after a 500/timeout; check
        # /state or resend the SAME request_id once storage is healthy.
        raise HTTPException(status_code=500, detail="Merchant transaction failed") from exc
    return {"success": True, "receipt": receipt, "state": state}


@app.get("/state")
def get_state() -> dict[str, Any]:
    return {"state": dict(game.game_state_manager.get_state())}


@app.get("/context")
def get_context() -> dict[str, Any]:
    return {"context": dict(game.context_manager.get_context())}


@app.get("/debug/last-turn")
def get_last_turn_diagnostics() -> dict[str, Any]:
    """Return compact local-development diagnostics for the most recent turn.

    Semantic-memory contents and full game state are intentionally excluded.
    """
    with turn_lock:
        log = game.execution_logger.get_last_log()
        if not log:
            return {"available": False}

        return {
            "available": True,
            "recognized_intent": log.get("recognized_intent"),
            "target": log.get("target"),
            "executed_tasks": list(log.get("executed_tasks", [])),
            "fallbacks_used": list(log.get("fallbacks_used", [])),
            "errors": list(log.get("errors", [])),
            "consequence_decision": log.get("consequence_decision"),
            "persuasion_trace": list(log.get("persuasion_trace", [])),
            "task_timings": list(log.get("task_timings", [])),
            "social_response_timings": list(log.get("social_response_timings", [])),
            "ollama_calls": list(log.get("ollama_calls", [])),
            "conditional_skips": list(log.get("conditional_skips", [])),
            "dag_profile": log.get("dag_profile"),
            "state_changes": {
                key: value
                for key, value in log.get("state_changes", {}).items()
                if key in {
                    "merchant_discount_percent",
                    "relationship_with_merchant",
                    "merchant_hostile",
                    "player_reputation",
                    "world_mood",
                }
            },
        }


@app.get("/npc/{npc_id}")
def get_npc_state(npc_id: str) -> dict[str, Any]:
    npc_key = npc_id.strip().lower()

    if not npc_key:
        raise HTTPException(status_code=400, detail="NPC id cannot be empty.")

    all_states = game.npc_state_manager.get_all_states()
    npc_state = all_states.get(npc_key)

    if npc_state is None:
        raise HTTPException(status_code=404, detail=f"Unknown NPC: {npc_key}")

    return {"npc": npc_key, "state": npc_state}


@app.post("/reset/dialogue")
def reset_dialogue_endpoint() -> dict[str, Any]:
    """Debug endpoint: forget active conversations, preserve long-term memory."""
    try:
        with turn_lock:
            return reset_dialogue(game)
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Dialogue reset failed: {exc}",
        ) from exc


@app.post("/reset/all")
def reset_all_endpoint(data: ResetRequest) -> dict[str, Any]:
    """Debug endpoint: destructive new game reset. Do not expose publicly."""
    location = data.location.strip().lower() if data.location else None
    if location is not None and location not in ALLOWED_LOCATIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported location: {location}")

    try:
        with turn_lock:
            return reset_all(game, location=location)
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Full reset failed: {exc}",
        ) from exc


# Optional Unity shop endpoints.
from engine.shop_service import create_shop_router
app.include_router(create_shop_router(game.game_state_manager, turn_lock))
from engine.inventory_service import create_inventory_router
app.include_router(create_inventory_router(game.game_state_manager, turn_lock))

# Real-time Unity combat shares the same versioned state as inventory.
from engine.realtime_combat import create_realtime_combat_router
app.include_router(create_realtime_combat_router(game.game_state_manager, turn_lock))
