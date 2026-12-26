"""Server-authoritative hits for the Unity real-time prototype."""
from uuid import UUID
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel


class RespawnRequest(BaseModel):
    request_id: UUID


class HitRequest(BaseModel):
    attacker: str
    request_id: UUID


def create_realtime_combat_router(manager, turn_lock):
    router = APIRouter(prefix="/realtime-combat")

    @router.get("/state")
    def combat_state():
        state, version = manager.get_state_with_version()
        return {"state": state, "version": version}

    @router.post("/respawn-goblin")
    def respawn_goblin(data: RespawnRequest):
        request_id = str(data.request_id)
        outcome = {}

        def update(state):
            receipts = dict(state.get("goblin_respawn_receipts", {}))
            if request_id in receipts:
                outcome.update(replayed=True, revived=True)
                return {}
            if int(state.get("enemy_health", 0)) > 0:
                raise HTTPException(status_code=409, detail="Goblin is already alive")
            receipts[request_id] = True
            outcome.update(replayed=False, revived=True)
            # Keep player health, inventory, currency, relationships and memories intact.
            return {"enemy_health": 60, "goblin_respawn_receipts": receipts}

        with turn_lock:
            if not manager.atomic_update(update, source="UnityGoblinRespawn", reason="manual respawn"):
                raise HTTPException(status_code=409, detail="Respawn update rejected")
            state, version = manager.get_state_with_version()
        return {"result": outcome, "state": state, "version": version}

    @router.post("/hit")
    def hit(data: HitRequest):
        attacker = data.attacker.strip().lower()
        if attacker not in ("player", "goblin"):
            raise HTTPException(status_code=400, detail="Unknown attacker")
        request_id = str(data.request_id)
        outcome = {}

        def update(state):
            receipts = dict(state.get("realtime_combat_receipts", {}))
            if request_id in receipts:
                previous = receipts[request_id]
                if previous.get("attacker") != attacker:
                    raise HTTPException(status_code=409, detail="Request ID already used")
                outcome.update(previous)
                outcome["replayed"] = True
                return {}
            player = int(state.get("player_health", 0))
            enemy = int(state.get("enemy_health", 0))
            if player <= 0 or enemy <= 0:
                outcome.update(attacker=attacker, applied=False, damage=0)
                return {}
            damage = 15 if attacker == "player" else 8
            if attacker == "player":
                enemy = max(0, enemy - damage)
            else:
                player = max(0, player - damage)
            outcome.update(attacker=attacker, applied=True, damage=damage, replayed=False)
            receipts[request_id] = dict(outcome)
            return {"player_health": player, "enemy_health": enemy,
                    "realtime_combat_receipts": receipts}

        with turn_lock:
            if not manager.atomic_update(update, source="UnityRealtimeCombat", reason=attacker + " hit"):
                raise HTTPException(status_code=409, detail="Combat update rejected")
            state, version = manager.get_state_with_version()
        return {"result": outcome, "state": state, "version": version}

    return router
