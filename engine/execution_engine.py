from engine.transaction_memory_outcome import annotate_service_memory
from engine.atomic_tavern_transaction import commit_tavern_action
from typing import Dict, Any, List, Callable
from uuid import uuid4
import copy
import time
from contextlib import contextmanager

from state.game_state_manager import GameStateManager
from state.npc_state_manager import NPCStateManager
from memory.memory_system import MemorySystem
from memory.world_rumor_memory import WorldRumorMemory
from memory.semantic_memory import SemanticMemorySystem
from engine.execution_logger import ExecutionLogger
from engine.fallback_manager import FallbackManager
from engine.dag_scheduler import DAGScheduler, evaluate_readonly_batch
from engine.unified_dag_dispatcher import UnifiedDAGDispatcher
from engine.tool_runtime import ToolRuntime, PRECONDITION_SPEC
from engine.typed_tool_runtime import TypedToolRuntime
from engine.task_conditions import skipped_result
from engine.high_level_tool_runtime import HighLevelToolRuntime

from agents.combat_agent import CombatAgent
from agents.persuasion_agent import PersuasionAgent
from agents.dialogue_agent import DialogueAgent
from agents.dialogue_generator_agent import DialogueGeneratorAgent
from agents.exploration_agent import ExplorationAgent
from agents.narrative_agent import NarrativeGenerationAgent
from agents.tavern_agent import TavernAgent
from agents.consequence_agent import ConsequenceAgent
from agents.precondition_agent import PreconditionAgent
from agents.action_validation_agent import ActionValidationAgent
from agents.combat_step_agent import CombatStepAgent
from agents.persuasion_step_agent import PersuasionStepAgent
from agents.dialogue_step_agent import DialogueStepAgent
from agents.event_agent import EventAgent
from agents.dialogue_validator_agent import DialogueValidatorAgent


class ExecutionEngine:
    """
    Dynamic execution engine.

    It executes tasks according to the DAG created from task_templates.json.
    Semantic memory retrieval and consequence evaluation are executed as
    normal DAG nodes.

    Deterministic agents may provide the final player-facing response directly.
    NarrativeGenerationAgent is used only when no deterministic response was
    produced by the executed plan.
    """

    def __init__(
        self,
        game_state_manager: GameStateManager,
        memory_system: MemorySystem,
        semantic_memory_system: SemanticMemorySystem,
        execution_logger: ExecutionLogger,
        fallback_manager: FallbackManager,
        consequence_agent: ConsequenceAgent,
        combat_agent: CombatAgent,
        combat_step_agent: CombatStepAgent,
        tavern_agent: TavernAgent,
        event_agent: EventAgent,
        persuasion_agent: PersuasionAgent,
        persuasion_step_agent: PersuasionStepAgent,
        exploration_agent: ExplorationAgent,
        dialogue_agent: DialogueAgent,
        dialogue_step_agent: DialogueStepAgent,
        precondition_agent: PreconditionAgent,
        narrative_agent: NarrativeGenerationAgent,
        npc_state_manager: NPCStateManager | None = None,
        dialogue_generator_agent: DialogueGeneratorAgent | None = None,
        dialogue_validator_agent: DialogueValidatorAgent | None = None
    ):
        self.game_state_manager = game_state_manager
        self.npc_state_manager = npc_state_manager
        self.dag_scheduler = DAGScheduler()
        self.memory_system = memory_system
        self.world_rumors = WorldRumorMemory(memory_system.memory_path)
        self.semantic_memory_system = semantic_memory_system
        self.execution_logger = execution_logger
        self.fallback_manager = fallback_manager
        self.consequence_agent = consequence_agent
        self.precondition_agent = precondition_agent
        self.tool_runtime = ToolRuntime()
        self.typed_tool_runtime = TypedToolRuntime()
        self.high_level_tool_runtime = HighLevelToolRuntime()

        self.tavern_agent = tavern_agent
        self.event_agent = event_agent
        self.combat_agent = combat_agent
        self.combat_step_agent = combat_step_agent
        self.persuasion_agent = persuasion_agent
        self.persuasion_step_agent = persuasion_step_agent
        self.exploration_agent = exploration_agent
        self.dialogue_agent = dialogue_agent
        self.dialogue_step_agent = dialogue_step_agent
        self.narrative_agent = narrative_agent
        self.dialogue_generator_agent = (
            dialogue_generator_agent
            or DialogueGeneratorAgent()
        )
        self.dialogue_validator_agent = (
            dialogue_validator_agent
            or DialogueValidatorAgent(debug=True)
        )

    def reconcile_pending_npc_events(self) -> int:
        """Best-effort delivery of committed NPC events, without replaying gold.

        Safe for duplicate delivery because NPCStateManager uses event_id.
        Returns the number of acknowledged events in this pass.
        """
        if self.npc_state_manager is None:
            return 0
        delivered = 0
        pending = list(self.game_state_manager.get_state().get("pending_npc_events", []))
        for event in pending:
            event_id = event["id"]
            try:
                self.npc_state_manager.apply_relationship_event(
                    npc_id=event["npc_id"],
                    event_type=event["event_type"],
                    related_entity=event.get("related_entity", "player"),
                    source=event.get("source", "experienced"),
                    confidence=float(event.get("confidence", 1.0)),
                    event_id=event_id,
                )
                # Keep the legacy GameState hostility flag aligned with the
                # richer NPC state before acknowledging the durable event.
                # If synchronization fails, leave the event queued for retry.
                if not self._sync_npc_hostility_to_game_state(event["npc_id"]):
                    continue
            except Exception as npc_error:
                print(
                    "[NPC SECONDARY UPDATE FAILED] "
                    f"event remains queued; target={event['npc_id']}; "
                    f"event={event['event_type']}; "
                    f"error={type(npc_error).__name__}: {npc_error}"
                )
                continue

            # Acknowledgement uses fresh CAS and does not replay the purchase.
            # A failed acknowledgement is safe: a later retry is idempotent.
            for _ in range(3):
                current, version = self.game_state_manager.get_state_with_version()
                queue = current.get("pending_npc_events", [])
                if not any(item.get("id") == event_id for item in queue):
                    delivered += 1
                    break
                new_queue = [item for item in queue if item.get("id") != event_id]
                if self.game_state_manager.update_state(
                    {"pending_npc_events": new_queue},
                    source="ExecutionEngine",
                    reason=f"Acknowledge NPC event {event_id}",
                    expected_version=version,
                ):
                    delivered += 1
                    break
        return delivered

    def _sync_npc_hostility_to_game_state(self, npc_id: str, retries: int = 3) -> bool:
        """Synchronize the legacy hostility flag from NPCStateManager.

        ``trust`` and ``relationship_with_*`` are retained as separate scores:
        NPC profiles may intentionally initialize them differently, so this
        method does not force numeric equality.
        """
        if self.npc_state_manager is None or not npc_id:
            return False

        try:
            initial_npc_state = self.npc_state_manager.get_state(npc_id)
        except (KeyError, ValueError):
            return False

        canonical_id = str(initial_npc_state.get("npc_id", npc_id)).strip().lower()
        game_field = f"{canonical_id}_hostile"
        if canonical_id not in {"merchant", "bartender"}:
            return True

        for _ in range(max(1, int(retries))):
            try:
                npc_state = self.npc_state_manager.get_state(canonical_id)
            except (KeyError, ValueError):
                return False
            desired_hostility = bool(npc_state.get("hostile", False))
            current, version = self.game_state_manager.get_state_with_version()
            if game_field not in current:
                return True
            if bool(current.get(game_field, False)) == desired_hostility:
                return True
            accepted = self.game_state_manager.update_state(
                {game_field: desired_hostility},
                source="ExecutionEngine",
                reason=f"Synchronize {canonical_id} hostility from NPCStateManager",
                expected_version=version,
            )
            if accepted:
                return True
        return False

    def _queue_npc_relationship_event(
        self,
        npc_id: str,
        event_type: str,
        related_entity: str = "player",
        source: str = "experienced",
        confidence: float = 1.0,
        event_id: str | None = None,
    ) -> bool:
        """Durably queue and reconcile a direct NPC relationship event.

        The queue is written before the NPC update. NPCStateManager's event ID
        makes delivery idempotent, so a restart can safely resume an event
        committed on only one side of the state boundary.
        """
        if self.npc_state_manager is None:
            return False

        event = {
            "id": str(event_id or f"npc_rel_{uuid4().hex}"),
            "npc_id": npc_id,
            "event_type": event_type,
            "related_entity": related_entity,
            "source": source,
            "confidence": float(confidence),
        }

        for _ in range(3):
            current, version = self.game_state_manager.get_state_with_version()
            pending = list(current.get("pending_npc_events", []))
            if not any(item.get("id") == event["id"] for item in pending):
                pending.append(event)
            accepted = self.game_state_manager.update_state(
                {"pending_npc_events": pending},
                source="ExecutionEngine",
                reason=f"Queue NPC relationship event: {event_type}",
                expected_version=version,
            )
            if accepted:
                break
        else:
            print(
                "[NPC RELATIONSHIP EVENT QUEUE FAILED] "
                f"target={npc_id}; event={event_type}"
            )
            return False

        self.reconcile_pending_npc_events()
        remaining = self.game_state_manager.get_state().get("pending_npc_events", [])
        return not any(item.get("id") == event["id"] for item in remaining)

    def apply_state_updates(
        self,
        updates: Dict[str, Any],
        source: str,
        reason: str,
        snapshot_id: int,
        expected_version: int | None = None,
    ) -> None:
        """Commit validated updates atomically using GameStateManager CAS.

        The snapshot_id parameter is retained for compatibility with existing
        callers. Rejected updates are never committed, so an automatic rollback
        is not needed and could overwrite a concurrent successful update.
        """
        if not updates:
            return

        accepted = self.game_state_manager.update_state(
            updates,
            source=source,
            reason=reason,
            expected_version=expected_version,
        )
        if not accepted:
            current_version = self.game_state_manager.get_state_with_version()[1]
            raise RuntimeError(
                f"State update rejected for {source}: CAS version conflict "
                f"or invalid state (expected_version={expected_version}, "
                f"current_version={current_version})."
            )

    @staticmethod
    def _context_target_after_turn(intent: str, target: str | None) -> str | None:
        """
        Only NPCs may remain as active targets between turns.

        Exploration targets such as "tavern" are locations and must not leak
        into active_target. Dialogue/persuasion/combat targets may persist.
        """
        npc_targets = {"bartender", "merchant", "enemy"}

        if intent in {"dialogue_action", "persuasion_action", "combat_action", "tavern_action"}:
            if target in npc_targets:
                return target

        return None

    def _attach_working_dialogue_memory(
        self,
        dialogue_decision: Dict[str, Any],
        target: str | None,
        limit: int = 3,
        player_input: str = "",
    ) -> Dict[str, Any]:
        """
        Attach recent NPC-specific conversation turns to the structured
        dialogue decision before it reaches DialogueGeneratorAgent.
        """
        if not isinstance(dialogue_decision, dict):
            return dialogue_decision

        history = self.memory_system.retrieve_dialogue_history(
            target=target,
            limit=limit,
        )

        data = dialogue_decision.setdefault("data", {})
        if not isinstance(data, dict):
            data = {}
            dialogue_decision["data"] = data

        dialogue_context = data.setdefault("dialogue_context", {})
        if not isinstance(dialogue_context, dict):
            dialogue_context = {}
            data["dialogue_context"] = dialogue_context

        dialogue_context["conversation_history"] = history
        dialogue_context["prior_session_memories"] = (
            self.memory_system.retrieve_prior_session_dialogue(
                target=target, player_input=player_input, limit=2,
            )
        )
        # Share public narrative rumors with local NPCs, but never transfer
        # one NPC's private conversations or personal episodic memories.
        rumor_store = getattr(self, "world_rumors", None)
        dialogue_context["world_rumors"] = (
            rumor_store.prepare_for_npc(
                str(target or "").lower(), player_input,
                location=str(self.game_state_manager.get_state().get("location", "")),
            )
            if rumor_store is not None else []
        )
        self._turn_rumor_links = list(dialogue_context["world_rumors"])
        dialogue_context["player_input"] = player_input
        dialogue_context["target"] = target
        return dialogue_decision

    def _retrieve_npc_episodic_memory(
        self,
        target: str | None,
        limit: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve NPC-specific episodic memories about the player.

        These records are personal NPC knowledge, not authoritative world facts.
        """
        if self.npc_state_manager is None or not target:
            return []

        try:
            return self.npc_state_manager.retrieve_memories(
                npc_id=target,
                related_entity="player",
                limit=limit,
                min_importance=0,
                min_confidence=0.0,
            )
        except TypeError:
            # Backward compatibility with the older NPCStateManager signature.
            return self.npc_state_manager.retrieve_memories(
                npc_id=target,
                related_entity="player",
                limit=limit,
            )
        except Exception:
            return []

    def _build_npc_dialogue_context(self, target: str | None) -> Dict[str, Any]:
        """Provide the NPC's actual profile and runtime state to dialogue agents.

        Unknown targets and optional NPC simulation do not interrupt the
        existing deterministic dialogue fallback.
        """
        if self.npc_state_manager is None or not target:
            return {}
        try:
            context = self.npc_state_manager.build_simulation_context(target)
            return context if isinstance(context, dict) else {}
        except (KeyError, ValueError):
            return {}

    @staticmethod
    def _is_npc_apology(player_input: str) -> bool:
        """Return True when the player's dialogue is an explicit apology."""
        text = (player_input or "").strip().lower()
        apology_markers = (
            "sorry",
            "apologize",
            "apologise",
            "my apologies",
            "forgive me",
            "pardon me",
            "my mistake",
            "i regret",
        )
        return any(marker in text for marker in apology_markers)

    @contextmanager
    def _profile_social_response_stage(self, stage: str):
        """Time a nested social-dialogue stage, including exceptions."""
        start = time.perf_counter()
        try:
            yield
        finally:
            self.execution_logger.add_social_response_timing(
                stage, time.perf_counter() - start
            )

    def _build_npc_social_response(
        self,
        target: str,
        player_input: str,
        execution_context: Dict[str, Any],
        deterministic_result: Dict[str, Any],
        snapshot_id: int,
    ) -> str:
        """
        Generate an NPC reply for persuasion/intimidation through the normal
        DialogueAgent -> DialogueGeneratorAgent -> DialogueValidatorAgent path.

        NarrativeGenerationAgent must not invent locations or scene details for
        NPC social interactions.
        """
        with self._profile_social_response_stage("episodic_memory"):
            episodic_memories = self._retrieve_npc_episodic_memory(target, limit=5)

        relevant_memory: List[Any] = list(
            execution_context.get("semantic_memory_results", [])
        )
        relevant_memory.extend(episodic_memories)

        outcome_note = deterministic_result.get("message", "")
        if outcome_note:
            relevant_memory.append(
                f"Deterministic social-action outcome: {outcome_note}"
            )

        social_consequence = dict(
            execution_context.get("consequence_result", {})
        )
        social_consequence["social_action_result"] = deterministic_result.get(
            "data",
            {},
        )
        social_consequence["system_note"] = outcome_note

        _, social_state_version = self.game_state_manager.get_state_with_version()

        with self._profile_social_response_stage("dialogue_decision"):
            dialogue_decision = self.high_level_tool_runtime.call("dialogue.execute", self.dialogue_agent.execute,
                game_state=self.game_state_manager.get_state(),
                target=target,
                player_input=player_input,
                relevant_memory=relevant_memory,
                consequence_result=social_consequence,
                npc_context=self._build_npc_dialogue_context(target),
            )

        dialogue_decision = self._attach_working_dialogue_memory(
            dialogue_decision=dialogue_decision,
            target=target,
        player_input=player_input,
        )

        # Explicitly expose episodic memory to the generator context as well.
        data = dialogue_decision.setdefault("data", {})
        if isinstance(data, dict):
            dialogue_context = data.setdefault("dialogue_context", {})
            if isinstance(dialogue_context, dict):
                dialogue_context["episodic_memories"] = episodic_memories
                dialogue_context["social_action_outcome"] = outcome_note

        with self._profile_social_response_stage("dialogue_generation"):
            generated_result = self.high_level_tool_runtime.call("dialogue_generator.execute", self.dialogue_generator_agent.execute,
                dialogue_result=dialogue_decision,
                game_state=self.game_state_manager.get_state(),
            )

        generated_data = generated_result.get("data")
        if isinstance(generated_data, dict):
            self.execution_logger.add_ollama_calls(generated_data.get("ollama_calls", []))

        with self._profile_social_response_stage("dialogue_validation"):
            validated_result = self.high_level_tool_runtime.call("dialogue_validator.validate", self.dialogue_validator_agent.validate,
                generated_result=generated_result,
                dialogue_decision=dialogue_decision,
                game_state=self.game_state_manager.get_state(),
            )

        with self._profile_social_response_stage("dialogue_state_updates"):
            self.apply_state_updates(
                updates=dialogue_decision.get("state_updates", {}),
                source="DialogueAgent",
                reason=dialogue_decision.get(
                    "message",
                    "Structured NPC social response",
                ),
                snapshot_id=snapshot_id,
                expected_version=social_state_version,
            )

        return validated_result.get(
            "player_response",
            validated_result.get("message", outcome_note),
        )

    def build_blocked_action_result(self, execution_context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Creates a standard result when ConsequenceAgent blocks an action.
        """

        consequence_result = execution_context["consequence_result"]

        return {
            "success": False,
            "message": consequence_result.get(
                "reason",
                "The action was blocked by previous consequences."
            ),
            "state_updates": {}
        }

    @staticmethod
    def _build_exploration_movement_text(
        player_input: str,
        requested_location: str | None
    ) -> str:
        """Builds a short exploration description without calling an LLM."""

        text = (player_input or "").lower()
        location = (requested_location or "the area").lower()

        if location == "old forest":
            if "deeper" in text:
                return "You go deeper into the forest."
            if any(word in text for word in ("enter", "inside", "into")):
                return "You enter the old forest."
            return "You explore the old forest."

        if location == "forest road":
            if any(word in text for word in ("continue", "follow", "forward")):
                return "You continue along the forest road."
            return "You walk along the forest road."

        if location == "old ruins":
            if any(word in text for word in ("enter", "inside")):
                return "You enter the old ruins."
            return "You approach the old ruins."

        if location == "village":
            return "You make your way toward the village."

        if location == "valley":
            return "You continue into the valley."

        if location == "riverbank":
            return "You walk toward the riverbank."

        if location == "tavern":
            if any(word in text for word in ("leave", "exit", "outside")):
                return "You leave the tavern."
            if any(word in text for word in ("enter", "inside", "into", "go to")):
                return "You enter the tavern."
            return "You are in the tavern."

        return f"You explore {location}."

    @staticmethod
    def _build_combat_response(
        target: str,
        combat_context: Dict[str, Any],
        blocked_reason: str = ""
    ) -> str:
        """Builds the final player-facing combat text without an LLM."""

        if combat_context.get("reaction_type") == "blocked":
            return blocked_reason or "The combat action was blocked."

        target_name = {
            "enemy": "enemy",
            "merchant": "merchant",
            "bartender": "bartender"
        }.get(target, target or "target")

        hit = bool(combat_context.get("hit"))
        damage = int(combat_context.get("damage") or 0)
        defeated = bool(combat_context.get("target_defeated"))
        remaining_health = combat_context.get("target_health_after")
        reaction_type = combat_context.get("reaction_type", "none")
        retaliation_damage = int(combat_context.get("retaliation_damage") or 0)

        parts: List[str] = []

        if hit:
            parts.append(f"You hit the {target_name} for {damage} damage.")
            if defeated:
                parts.append(f"The {target_name} is defeated.")
            elif remaining_health is not None:
                parts.append(
                    f"The {target_name} has {remaining_health} health remaining."
                )
        else:
            parts.append(f"You attack the {target_name}, but miss.")

        if reaction_type == "counterattack":
            parts.append(
                f"The {target_name} retaliates and deals "
                f"{retaliation_damage} damage to you."
            )
        elif reaction_type == "call_for_help":
            parts.append("The merchant recoils and calls for help.")
            parts.append("The merchant is now hostile and refuses to trust you.")
        elif reaction_type == "flee":
            parts.append("The wounded merchant panics and flees from you.")
        elif reaction_type == "turn_tavern_hostile":
            parts.append("The bartender becomes hostile and calls the tavern to action.")
            parts.append("The room turns against you.")

        return " ".join(parts)

    def _print_task_timing(
        self,
        task_id: str,
        agent_type: str,
        elapsed_seconds: float
    ) -> None:
        """Print and retain the same measured task timing."""

        self.execution_logger.add_task_timing(task_id, agent_type, elapsed_seconds)
        print(
            f"[TASK TIME] "
            f"{task_id:<35} "
            f"{agent_type:<22} "
            f"{elapsed_seconds:>8.3f}s"
        )

    def _print_turn_profile(
        self,
        turn_started: float,
        task_timings: List[Dict[str, Any]],
        architecture_trace: Dict[str, Any] | None = None,
    ) -> None:
        """Print and retain the measured DAG wall-clock profile."""

        total_seconds = time.perf_counter() - turn_started
        self.execution_logger.set_dag_profile(total_seconds)

        print("\n" + "-" * 72)
        print("[TURN PROFILE SUMMARY]")

        if task_timings:
            sorted_timings = sorted(
                task_timings,
                key=lambda item: item["seconds"],
                reverse=True
            )

            for item in sorted_timings:
                print(
                    f"{item['agent']:<22} "
                    f"{item['task_id']:<35} "
                    f"{item['seconds']:>8.3f}s"
                )
        else:
            print("No DAG tasks were executed.")

        print("-" * 72)
        print(f"TOTAL TURN TIME: {total_seconds:.3f}s")
        print("-" * 72 + "\n")

        if architecture_trace is not None:
            task_count = architecture_trace["task_count"]
            parallel_count = architecture_trace["parallel_preconditions"]
            print("[ARCHITECTURE TRACE] completion")
            print(f"  Executed tasks: {len(task_timings)}/{task_count}")
            print(f"  Fallbacks used: {architecture_trace['fallbacks']}")
            print(f"  Precondition parallel batches: {parallel_count}")
            print(f"  Precondition scheduler events: {architecture_trace['precondition_events']}")
            print(f"  Peak in-flight preconditions: {architecture_trace['precondition_peak_running']}")
            print(f"  Parallel read-only batches: {architecture_trace['parallel_readonly_batches']}")
            print(f"  Peak in-flight read-only tasks: {architecture_trace['readonly_peak_running']}")
            print(f"  Measured turn time: {total_seconds:.3f}s")
            print("[/ARCHITECTURE TRACE]\n")

    def _run_precondition_check(
        self,
        task: Dict[str, Any],
        game_state: Dict[str, Any],
        player_input: str,
        intent: str,
        target: str,
    ):
        methods = {
            "validate_location": "validate_location",
            "check_player_resources": "check_player_resources",
            "check_target_status": "check_target_status",
        }
        check_name = task.get("check")
        method_name = methods.get(check_name)
        if method_name is None:
            raise ValueError(f"Unknown precondition check: {check_name}")

        # Resolve only the selected operation; test doubles and specialized
        # agents need not implement unrelated precondition methods.
        check_function = getattr(self.precondition_agent, method_name)
        inputs = {
            "intent": intent,
            "target": target,
            "game_state": game_state,
            "player_input": player_input,
        }
        return self.tool_runtime.call(
            PRECONDITION_SPEC,
            lambda **kwargs: check_function(
                kwargs["intent"], kwargs["target"],
                kwargs["game_state"], kwargs["player_input"],
            ),
            inputs,
        )


    def _retrieve_semantic_for_turn(self, player_input: str, intent: str, target: str, task_id: str) -> Any:
        'Read-only memory lookup with the existing retry policy.'
        npc_scope = target if intent in {"dialogue_action", "persuasion_action"} and target else None
        for attempt in range(1, 3):
            try:
                result = self.semantic_memory_system.retrieve_relevant_events(
                    query=player_input, k=5, npc_id=npc_scope)
                if attempt > 1:
                    print(f"[RETRY SUCCESS] {task_id} attempt={attempt}")
                return result
            except (TimeoutError, ConnectionError, OSError) as error:
                print(f"[RETRY] {task_id} attempt={attempt}/2 error={type(error).__name__}: {error}")
                if attempt == 2:
                    raise
                time.sleep(0.15)

    def execute_plan(
        self,
        plan: List[Dict[str, Any]],
        player_input: str,
        intent: str,
        target: str
    ) -> str:
        turn_started = time.perf_counter()
        task_timings: List[Dict[str, Any]] = []

        print("\n" + "=" * 72)
        print("[TURN PROFILE START]")
        print(f"Input:  {player_input}")
        print(f"Intent: {intent}")
        print(f"Target: {target}")
        print("=" * 72)

        completed_tasks = {}
        execution_result = "No specific game action was executed."
        player_response: str | None = None

        execution_levels = self.dag_scheduler.build_execution_levels(plan)
        formatted_execution_levels = self.dag_scheduler.format_execution_levels(execution_levels)
        self.execution_logger.set_dag_execution_levels(formatted_execution_levels)

        # Observable architecture trace: scheduling estimates are explicitly
        # distinct from measured task timings reported after execution.
        composite_groups: Dict[str, List[str]] = {}
        for task in plan:
            task_id = task["task_id"]
            if "." in task_id:
                parent_id, _ = task_id.split(".", 1)
                composite_groups.setdefault(parent_id, []).append(task_id)
        scores = self.dag_scheduler.critical_path_scores(plan)
        architecture_trace: Dict[str, Any] = {
            "task_count": len(plan), "fallbacks": 0, "parallel_preconditions": 0,
            "precondition_events": 0, "precondition_peak_running": 0,
            "parallel_readonly_batches": 0, "readonly_peak_running": 0,
        }
        print("[ARCHITECTURE TRACE] planned")
        print(f"  Tasks: {len(plan)}; DAG levels: {len(execution_levels)}")
        print(f"  Composite groups: {', '.join(composite_groups) if composite_groups else 'none'}")
        for parent_id, child_ids in composite_groups.items():
            print(f"  Expanded {parent_id}: {', '.join(child_ids)}")
        if scores:
            print(f"  Estimated critical path cost: {max(scores.values()):.2f} (relative units)")
        for level_number, level in enumerate(execution_levels, 1):
            print(f"  Level {level_number}: {', '.join(task['task_id'] for task in level)}")
        print("[/ARCHITECTURE TRACE]")

        # Retry events from earlier committed turns before this turn starts.
        self.reconcile_pending_npc_events()

        snapshot_id = self.game_state_manager.create_snapshot(
            label=f"Before action | intent={intent} | target={target} | input={player_input}"
        )

        state_before_turn = self.game_state_manager.get_state()

        execution_context: Dict[str, Any] = {
            "semantic_memory_results": [],
            "npc_episodic_memory_results": [],
            "precondition_results": [],
            "combat_context": {
                "hit": False,
                "hit_roll": None,
                "damage": 0,
                "target_defeated": False,
                "projected_health": None,
                "health_key": None,
                "target_health_before": None,
                "target_health_after": None,
                "attack_applied": False,
                "reaction_type": "none",
                "retaliation_damage": 0,
                "player_health_after": None,
                "reaction_applied": False,
                "npc_attack_memory_recorded": False
            },
            "consequence_result": {
                "allow_action": True,
                "reason": "No consequence evaluation has been performed yet.",
                "reaction_modifier": "neutral",
                "state_updates": {},
                "system_note": ""
            },
            "persuasion_context": {
                "relationship_score": 0,
                "relationship_modifier": 0,
                "reputation_score": 0,
                "reputation_modifier": 0,
                "persuasion_chance": 0,
                "roll": None,
                "persuasion_success": False,
                "social_action": "persuasion",
                "relationship_event": None,
                "related_entity": "player",
                "memory_source": "experienced",
                "memory_confidence": 1.0
            },
            "dialogue_context": {
                "npc_attitude": "neutral",
                "attitude_modifier": 0,
                "dialogue_topic": "general_conversation",
                "dialogue_tone": "neutral",
                "dialogue_location": None,
                "dialogue_strategy": "neutral_response"
            },
            "event_context": {
                "event_probabilities": {},
                # For exploration, IntentRecognitionAgent already resolved
                # the requested destination. Preserve it through the event DAG.
                "requested_location": target if intent == "exploration_action" else None,
                "selected_event": None,
                "event_plausible": True,
                "plausibility_reason": "",
                "conflict_detected": False,
                "conflict_type": "none",
                "conflict_severity": 0,
                "conflict_participants": [],
                "conflict_reason": "",
                "conflict_status": "none",
                "escalated_conflict_severity": 0,
                "conflict_resolution_hint": "none",
                "conflict_record": None,
                "final_event": None,
                "event_message": "",
                "followup_event": None
            },
            "action_blocked": False
        }

        # Dependency-driven batches; stateful task execution remains on the main thread.
        unified_dispatcher = UnifiedDAGDispatcher(self.dag_scheduler)
        for level in unified_dispatcher.iter_batches(plan, completed_tasks):
            # Compute read-only checks with event-driven scheduling;
            # commit results on main thread in original DAG order.
            # Run independent reads concurrently; commit on main engine thread.
            safe_tasks = [task for task in level if task["agent"] in {"precondition", "semantic_memory"}]
            prepared_readonly: Dict[str, Any] = {}
            if len(safe_tasks) >= 2:
                level_state = self.game_state_manager.get_state()

                def compute_readonly(task: Dict[str, Any]) -> Any:
                    try:
                        if task["agent"] == "precondition":
                            return self._run_precondition_check(
                                task=task, game_state=copy.deepcopy(level_state),
                                player_input=player_input, intent=intent, target=target)
                        return self._retrieve_semantic_for_turn(
                            player_input, intent, target, task["task_id"])
                    except Exception as error:
                        return error  # Handle via existing fallback on main thread.

                precondition_ids = {t["task_id"] for t in safe_tasks if t["agent"] == "precondition"}
                if len(precondition_ids) >= 2:
                    architecture_trace["parallel_preconditions"] += 1
                architecture_trace["parallel_readonly_batches"] += 1
                print(f"[DAG PARALLEL] Running {len(safe_tasks)} independent read-only tasks")
                batch = evaluate_readonly_batch(
                    scheduler=self.dag_scheduler, level=safe_tasks,
                    compute=compute_readonly, max_workers=4,
                    resource_limits={"precondition": 4, "semantic_memory": 1})
                prepared_readonly = batch.results
                running_preconditions = peak_preconditions = 0
                for event in batch.events:
                    if event["task_id"] in precondition_ids:
                        architecture_trace["precondition_events"] += 1
                        if event["event"] == "started":
                            running_preconditions += 1
                            peak_preconditions = max(peak_preconditions, running_preconditions)
                        elif event["event"] in {"completed", "failed"}:
                            running_preconditions -= 1
                architecture_trace["precondition_peak_running"] = max(
                    architecture_trace["precondition_peak_running"], peak_preconditions)
                architecture_trace["readonly_peak_running"] = max(
                    architecture_trace["readonly_peak_running"], batch.peak_running)
                print("[EVENT-DRIVEN READONLY]")
                for event in batch.events:
                    print(f"  +{event['offset_seconds']:.4f}s {event['event']}: {event['task_id']}")
                print(f"  Peak in-flight: {batch.peak_running}")
                print(f"  Batch evaluation: {batch.elapsed_seconds:.4f}s")
                print("[/EVENT-DRIVEN READONLY]")

            for task in level:
                task_id = task["task_id"]
                agent_type = task["agent"]
                fallback_name = task.get("fallback", "generic_fallback")
                task_started = time.perf_counter()
                task_timing_recorded = False

                self.execution_logger.add_executed_task(task_id, agent_type)

                try:
                    dependencies = task.get("depends_on", [])

                    for dependency in dependencies:
                        if dependency not in completed_tasks:
                            raise Exception(
                                f"Task {task_id} depends on {dependency}, "
                                f"but it was not completed."
                            )

                    game_state, state_version = self.game_state_manager.get_state_with_version()

                    if agent_type == "validation":
                        # Validate the action contract before any gameplay effects.
                        # Target availability and resources belong to PreconditionAgent.
                        validation_result = self.high_level_tool_runtime.call("validation.execute", ActionValidationAgent().execute,
                            player_input=player_input,
                            intent=intent,
                            target=target,
                            game_state=game_state,
                        )
                        if not validation_result.get("success", False):
                            raise ValueError(validation_result.get(
                                "message", "Action validation failed."
                            ))
                        execution_result = validation_result["message"]
                        completed_tasks[task_id] = validation_result

                    elif agent_type == "precondition":
                        if task_id in prepared_readonly:
                            result = prepared_readonly.pop(task_id)
                            if isinstance(result, Exception):
                                raise result
                        else:
                            result = self._run_precondition_check(
                                task=task,
                                game_state=game_state,
                                player_input=player_input,
                                intent=intent,
                                target=target,
                            )

                        execution_context["precondition_results"].append(result)

                        if not result["success"]:
                            execution_context["action_blocked"] = True
                            execution_context["consequence_result"] = {
                                "allow_action": False,
                                "reason": result["message"],
                                "reaction_modifier": "blocked_by_precondition",
                                "state_updates": {},
                                "system_note": (
                                    f"Action blocked by precondition check: "
                                    f"{result.get('precondition_type')}"
                                )
                            }

                            execution_result = result["message"]

                        else:
                            execution_result = result["message"]

                        completed_tasks[task_id] = result

                    elif agent_type == "semantic_memory":
                        if task_id in prepared_readonly:
                            semantic_memory_results = prepared_readonly.pop(task_id)
                            if isinstance(semantic_memory_results, Exception):
                                raise semantic_memory_results
                        else:
                            semantic_memory_results = self._retrieve_semantic_for_turn(
                                player_input, intent, target, task_id)

                        execution_context["semantic_memory_results"] = semantic_memory_results
                        self.execution_logger.set_semantic_memory_results(semantic_memory_results)

                        execution_result = "Semantic memory retrieval completed."

                        completed_tasks[task_id] = {
                            "success": True,
                            "message": execution_result,
                            "state_updates": {}
                        }

                    elif agent_type == "npc_memory":
                        # Context-dependent DAG node. NPCStateManager returns
                        # independent copies of NPC-specific personal memories.
                        episodic = self._retrieve_npc_episodic_memory(
                            target=target,
                            limit=5,
                        )
                        execution_context["npc_episodic_memory_results"] = episodic
                        execution_result = (
                            f"Retrieved {len(episodic)} personal NPC memories."
                        )
                        completed_tasks[task_id] = {
                            "success": True,
                            "message": execution_result,
                            "state_updates": {},
                        }

                    elif agent_type == "consequence":
                        # If a precondition already blocked the action,
                        # do not overwrite the blocking reason.
                        if execution_context["action_blocked"]:
                            consequence_result = execution_context["consequence_result"]

                            self.execution_logger.set_consequence_decision(consequence_result)

                            execution_result = consequence_result["reason"]

                            completed_tasks[task_id] = {
                                "success": False,
                                "message": execution_result,
                                "state_updates": {}
                            }

                        else:
                            current_state = self.game_state_manager.get_state()

                            print("[CONSEQUENCE DEBUG] intent:", intent)
                            print("[CONSEQUENCE DEBUG] target:", target)
                            print("[CONSEQUENCE DEBUG] merchant_hostile:", current_state.get("merchant_hostile"))
                            print("[CONSEQUENCE DEBUG] merchant_health:", current_state.get("merchant_health"))
                            print("[CONSEQUENCE DEBUG] relevant_memory:", execution_context["semantic_memory_results"])

                            consequence_result = self.high_level_tool_runtime.call("consequence.evaluate", self.consequence_agent.evaluate,
                                player_input=player_input,
                                intent=intent,
                                target=target,
                                game_state=current_state,
                                relevant_memory=execution_context["semantic_memory_results"]
                            )

                            execution_context["consequence_result"] = consequence_result
                            self.execution_logger.set_consequence_decision(consequence_result)

                            if consequence_result.get("state_updates"):
                                self.apply_state_updates(
                                    updates=consequence_result["state_updates"],
                                    source="ConsequenceAgent",
                                    reason=consequence_result.get(
                                        "reason",
                                        "Consequence-based state update"
                                    ),
                                    snapshot_id=snapshot_id,
                                    expected_version=state_version,
                                )

                            # ConsequenceAgent may update NPCStateManager directly
                            # while evaluating social context. Mirror the legacy
                            # GameState hostility flag after those NPC updates so
                            # both state views agree before later DAG tasks read it.
                            if (
                                self.npc_state_manager is not None
                                and str(target or "").strip().lower()
                                in {"merchant", "bartender"}
                            ):
                                if not self._sync_npc_hostility_to_game_state(target):
                                    print(
                                        "[NPC STATE SYNC PENDING] "
                                        f"target={target}; source=ConsequenceAgent"
                                    )

                            if not consequence_result.get("allow_action", True):
                                execution_context["action_blocked"] = True
                                execution_result = consequence_result.get(
                                    "reason",
                                    "The action was blocked by ConsequenceAgent."
                                )
                            else:
                                execution_result = consequence_result.get(
                                    "system_note",
                                    "Consequence evaluation completed."
                                )

                            completed_tasks[task_id] = {
                                "success": consequence_result.get("allow_action", True),
                                "message": execution_result,
                                "state_updates": consequence_result.get("state_updates", {})
                            }

                    elif agent_type == "combat_step":
                        step_name = task.get("step")
                        combat_context = execution_context["combat_context"]

                        if step_name == "calculate_hit":
                            result = self.typed_tool_runtime.call("combat_step.calculate_hit", self.combat_step_agent.calculate_hit,
                                action_blocked=execution_context["action_blocked"]
                            )

                        elif step_name == "calculate_damage":
                            result = skipped_result(
                                task, completed_tasks, execution_context["action_blocked"]
                            )
                            if result is None:
                                result = self.typed_tool_runtime.call(
                                    "combat_step.calculate_damage", self.combat_step_agent.calculate_damage,
                                    hit=combat_context["hit"],
                                    action_blocked=execution_context["action_blocked"]
                                )
                            else:
                                result = self.typed_tool_runtime.validate_result(
                                    "combat_step.calculate_damage", result
                                )
                                self.execution_logger.add_conditional_skip(task_id, task["when_result"]["task_id"])


                        elif step_name == "check_death":
                            result = self.typed_tool_runtime.call("combat_step.check_death", self.combat_step_agent.check_death,
                                game_state=game_state,
                                target=target,
                                hit=combat_context["hit"],
                                damage=combat_context["damage"],
                                action_blocked=execution_context["action_blocked"]
                            )

                        elif step_name == "apply_combat_result":
                            result = self.typed_tool_runtime.call("combat_step.apply_combat_result", self.combat_step_agent.apply_combat_result,
                                game_state=game_state,
                                target=target,
                                hit=combat_context["hit"],
                                damage=combat_context["damage"],
                                target_defeated=combat_context["target_defeated"],
                                action_blocked=execution_context["action_blocked"],
                                blocked_reason=execution_context["consequence_result"].get(
                                    "reason",
                                    "The combat action was blocked."
                                )
                            )

                            self.apply_state_updates(
                                updates=result["state_updates"],
                                source="CombatStepAgent",
                                reason=result["message"],
                                snapshot_id=snapshot_id,
                                expected_version=state_version,
                            )

                        elif step_name == "calculate_target_reaction":
                            result = skipped_result(
                                task, completed_tasks, execution_context["action_blocked"]
                            )
                            if result is None:
                                result = self.typed_tool_runtime.call(
                                    "combat_step.calculate_target_reaction", self.combat_step_agent.calculate_target_reaction,
                                    game_state=game_state,
                                    target=target,
                                    hit=combat_context["hit"],
                                    target_defeated=combat_context["target_defeated"],
                                    action_blocked=execution_context["action_blocked"]
                                )
                            else:
                                result = self.typed_tool_runtime.validate_result(
                                    "combat_step.calculate_target_reaction", result
                                )
                                self.execution_logger.add_conditional_skip(task_id, task["when_result"]["task_id"])


                        elif step_name == "apply_target_reaction":
                            result = self.typed_tool_runtime.call("combat_step.apply_target_reaction", self.combat_step_agent.apply_target_reaction,
                                game_state=game_state,
                                target=target,
                                reaction_type=combat_context["reaction_type"],
                                retaliation_damage=combat_context["retaliation_damage"],
                                action_blocked=execution_context["action_blocked"]
                            )

                            self.apply_state_updates(
                                updates=result["state_updates"],
                                source="CombatStepAgent",
                                reason=result["message"],
                                snapshot_id=snapshot_id,
                                expected_version=state_version,
                            )

                            # A completed attack against a persistent social NPC
                            # is also a personal episodic event. Record it only
                            # after deterministic combat/reaction state changes
                            # have been applied successfully.
                            if (
                                not execution_context["action_blocked"]
                                and target in {"merchant", "bartender"}
                                and self.npc_state_manager is not None
                                and not combat_context.get("npc_attack_memory_recorded", False)
                            ):
                                self._queue_npc_relationship_event(
                                    npc_id=target,
                                    event_type="attacked",
                                    event_id=f"turn_{snapshot_id}_{target}_attacked",
                                    related_entity="player",
                                    source="experienced",
                                    confidence=1.0,
                                )
                                combat_context["npc_attack_memory_recorded"] = True

                        else:
                            raise Exception(f"Unknown combat step: {step_name}")

                        if "data" in result:
                            combat_context.update(result["data"])

                        if step_name == "apply_target_reaction":
                            player_response = self._build_combat_response(
                                target=target,
                                combat_context=combat_context,
                                blocked_reason=execution_context["consequence_result"].get(
                                    "reason",
                                    "The combat action was blocked."
                                )
                            )

                        execution_result = result["message"]
                        completed_tasks[task_id] = result

                    elif agent_type == "combat":
                        if execution_context["action_blocked"]:
                            result = self.build_blocked_action_result(execution_context)
                        else:
                            result = self.high_level_tool_runtime.call("combat.execute", self.combat_agent.execute, game_state=game_state, target=target)

                        self.apply_state_updates(
                            updates=result["state_updates"],
                            source="CombatAgent",
                            reason=result["message"],
                            snapshot_id=snapshot_id,
                            expected_version=state_version,
                        )

                        execution_result = result["message"]
                        completed_tasks[task_id] = result

                    elif agent_type == "persuasion_step":
                        step_name = task.get("step")
                        persuasion_context = execution_context["persuasion_context"]

                        if step_name == "analyze_relationship":
                            result = self.typed_tool_runtime.call("persuasion_step.analyze_relationship", self.persuasion_step_agent.analyze_relationship,
                                game_state=game_state,
                                target=target,
                                relevant_memory=execution_context["semantic_memory_results"],
                                action_blocked=execution_context["action_blocked"]
                            )

                        elif step_name == "analyze_reputation":
                            result = self.typed_tool_runtime.call("persuasion_step.analyze_reputation", self.persuasion_step_agent.analyze_reputation,
                                game_state=game_state,
                                relevant_memory=execution_context["semantic_memory_results"],
                                action_blocked=execution_context["action_blocked"]
                            )

                        elif step_name == "calculate_persuasion_chance":
                            result = self.typed_tool_runtime.call("persuasion_step.calculate_persuasion_chance", self.persuasion_step_agent.calculate_persuasion_chance,
                                relationship_score=persuasion_context["relationship_score"],
                                reputation_score=persuasion_context["reputation_score"],
                                action_blocked=execution_context["action_blocked"]
                            )

                        elif step_name == "apply_persuasion_result":
                            result = self.typed_tool_runtime.call("persuasion_step.apply_persuasion_result", self.persuasion_step_agent.apply_persuasion_result,
                                game_state=game_state,
                                target=target,
                                persuasion_success=persuasion_context["persuasion_success"],
                                persuasion_chance=persuasion_context["persuasion_chance"],
                                roll=persuasion_context["roll"],
                                player_input=player_input,
                                action_blocked=execution_context["action_blocked"],
                                blocked_reason=execution_context["consequence_result"].get(
                                    "reason",
                                    "The persuasion action was blocked."
                                )
                            )

                            self.apply_state_updates(
                                updates=result["state_updates"],
                                source="PersuasionStepAgent",
                                reason=result["message"],
                                snapshot_id=snapshot_id,
                                expected_version=state_version,
                            )

                            # Record the deterministic outcome before optional
                            # LLM dialogue generation can fail or time out.
                            self.execution_logger.add_persuasion_trace(
                                task_id=task_id,
                                step=step_name,
                                result=result,
                                action_blocked=execution_context["action_blocked"],
                                blocked_reason=execution_context["consequence_result"].get(
                                    "reason", ""
                                ),
                            )

                            result_data = result.get("data", {})
                            relationship_event = result_data.get(
                                "relationship_event"
                            )

                            # Persist meaningful social events in the NPC's
                            # personal episodic memory. The deterministic
                            # relationship table also updates trust/fear/anger/
                            # stress in NPCStateManager.
                            if (
                                relationship_event
                                and self.npc_state_manager is not None
                                and target
                            ):
                                self._queue_npc_relationship_event(
                                    npc_id=target,
                                    event_type=relationship_event,
                                    event_id=f"turn_{snapshot_id}_{target}_{relationship_event}",
                                    related_entity=result_data.get(
                                        "related_entity",
                                        "player",
                                    ),
                                    source=result_data.get(
                                        "memory_source",
                                        "experienced",
                                    ),
                                    confidence=float(
                                        result_data.get(
                                            "memory_confidence",
                                            1.0,
                                        )
                                    ),
                                )

                            # Persuasion/intimidation is an NPC social
                            # interaction. Produce speech with the same dialogue
                            # pipeline used by dialogue_action instead of the
                            # legacy NarrativeGenerationAgent.
                            player_response = self._build_npc_social_response(
                                target=target,
                                player_input=player_input,
                                execution_context=execution_context,
                                deterministic_result=result,
                                snapshot_id=snapshot_id,
                            )

                        else:
                            raise Exception(f"Unknown persuasion step: {step_name}")

                        if step_name != "apply_persuasion_result":
                            self.execution_logger.add_persuasion_trace(
                                task_id=task_id,
                                step=step_name,
                                result=result,
                                action_blocked=execution_context["action_blocked"],
                                blocked_reason=execution_context["consequence_result"].get(
                                    "reason", ""
                                ),
                            )

                        if "data" in result:
                            persuasion_context.update(result["data"])

                        execution_result = result["message"]
                        completed_tasks[task_id] = result

                    elif agent_type == "persuasion":
                        if execution_context["action_blocked"]:
                            result = self.build_blocked_action_result(execution_context)
                        else:
                            result = self.high_level_tool_runtime.call("persuasion.execute", self.persuasion_agent.execute, game_state=game_state)

                        self.apply_state_updates(
                            updates=result["state_updates"],
                            source="PersuasionAgent",
                            reason=result["message"],
                            snapshot_id=snapshot_id,
                            expected_version=state_version,
                        )

                        execution_result = result["message"]
                        completed_tasks[task_id] = result

                    elif agent_type == "dialogue_step":
                        step_name = task.get("step")
                        dialogue_context = execution_context["dialogue_context"]

                        if step_name == "analyze_npc_attitude":
                            result = self.typed_tool_runtime.call("dialogue_step.analyze_npc_attitude", self.dialogue_step_agent.analyze_npc_attitude,
                                game_state=game_state,
                                target=target,
                                relevant_memory=(
                                    execution_context["semantic_memory_results"]
                                    + execution_context["npc_episodic_memory_results"]
                                ),
                                action_blocked=execution_context["action_blocked"]
                            )

                        elif step_name == "analyze_dialogue_context":
                            result = self.typed_tool_runtime.call("dialogue_step.analyze_dialogue_context", self.dialogue_step_agent.analyze_dialogue_context,
                                game_state=game_state,
                                target=target,
                                player_input=player_input,
                                relevant_memory=execution_context["semantic_memory_results"],
                                action_blocked=execution_context["action_blocked"]
                            )

                        elif step_name == "choose_dialogue_strategy":
                            result = self.typed_tool_runtime.call("dialogue_step.choose_dialogue_strategy", self.dialogue_step_agent.choose_dialogue_strategy,
                                npc_attitude=dialogue_context["npc_attitude"],
                                dialogue_topic=dialogue_context["dialogue_topic"],
                                dialogue_tone=dialogue_context["dialogue_tone"],
                                target=target,
                                action_blocked=execution_context["action_blocked"]
                            )

                        elif step_name == "apply_dialogue_result":
                            step_result = self.typed_tool_runtime.call("dialogue_step.apply_dialogue_result", self.dialogue_step_agent.apply_dialogue_result,
                                game_state=game_state,
                                target=target,
                                npc_attitude=dialogue_context["npc_attitude"],
                                dialogue_topic=dialogue_context["dialogue_topic"],
                                dialogue_tone=dialogue_context["dialogue_tone"],
                                dialogue_strategy=dialogue_context["dialogue_strategy"],
                                action_blocked=execution_context["action_blocked"],
                                blocked_reason=execution_context["consequence_result"].get(
                                    "reason",
                                    "The dialogue action was blocked."
                                )
                            )

                            self.apply_state_updates(
                                updates=step_result["state_updates"],
                                source="DialogueStepAgent",
                                reason=step_result["message"],
                                snapshot_id=snapshot_id,
                                expected_version=state_version,
                            )

                            # Persist an explicit apology as a personal NPC event.
                            # Do this before DialogueAgent builds its decision so the
                            # current reply can already see the updated memory/beliefs.
                            if (
                                not execution_context["action_blocked"]
                                and self.npc_state_manager is not None
                                and target
                                and self._is_npc_apology(player_input)
                            ):
                                self._queue_npc_relationship_event(
                                    npc_id=target,
                                    event_type="apologized",
                                    event_id=f"turn_{snapshot_id}_{target}_apologized",
                                    related_entity="player",
                                    source="experienced",
                                    confidence=1.0,
                                )

                            # DialogueStepAgent performs deterministic analysis,
                            # while DialogueAgent creates the structured NPC
                            # decision used by the LLM dialogue generator.
                            decision_state = self.game_state_manager.get_state()

                            dialogue_relevant_memory: List[Any] = list(
                                execution_context["semantic_memory_results"]
                            )
                            dialogue_relevant_memory.extend(
                                self._retrieve_npc_episodic_memory(
                                    target=target,
                                    limit=5,
                                )
                            )

                            dialogue_decision = self.high_level_tool_runtime.call("dialogue.execute", self.dialogue_agent.execute,
                                game_state=decision_state,
                                target=target,
                                player_input=player_input,
                                relevant_memory=dialogue_relevant_memory,
                                consequence_result=execution_context[
                                    "consequence_result"
                                ],
                                npc_context=self._build_npc_dialogue_context(target),
                            )

                            dialogue_decision = self._attach_working_dialogue_memory(
                                dialogue_decision=dialogue_decision,
                                target=target,
                            player_input=player_input,
                            )

                            generated_result = self.high_level_tool_runtime.call("dialogue_generator.execute", self.dialogue_generator_agent.execute,
                                dialogue_result=dialogue_decision,
                                game_state=self.game_state_manager.get_state()
                            )

                            validated_result = self.high_level_tool_runtime.call("dialogue_validator.validate", self.dialogue_validator_agent.validate,
                                generated_result=generated_result,
                                dialogue_decision=dialogue_decision,
                                game_state=self.game_state_manager.get_state()
                            )

                            result = validated_result
                            player_response = validated_result["player_response"]
                            execution_result = validated_result["message"]

                            self.apply_state_updates(
                                updates=dialogue_decision.get(
                                    "state_updates",
                                    {}
                                ),
                                source="DialogueAgent",
                                reason=dialogue_decision.get(
                                    "message",
                                    "Structured dialogue decision"
                                ),
                                snapshot_id=snapshot_id,
                                expected_version=self.game_state_manager.get_state_with_version()[1],
                            )


                        else:
                            raise Exception(f"Unknown dialogue step: {step_name}")

                        if "data" in result:
                            dialogue_context.update(result["data"])

                        execution_result = result["message"]
                        completed_tasks[task_id] = result

                    elif agent_type == "dialogue":
                        # Backward-compatible direct dialogue path.
                        if (
                            not execution_context["action_blocked"]
                            and self.npc_state_manager is not None
                            and target
                            and self._is_npc_apology(player_input)
                        ):
                            self._queue_npc_relationship_event(
                                npc_id=target,
                                event_type="apologized",
                                event_id=f"turn_{snapshot_id}_{target}_apologized",
                                related_entity="player",
                                source="experienced",
                                confidence=1.0,
                            )

                        dialogue_relevant_memory: List[Any] = list(
                            execution_context["semantic_memory_results"]
                        )
                        dialogue_relevant_memory.extend(
                            self._retrieve_npc_episodic_memory(
                                target=target,
                                limit=5,
                            )
                        )

                        dialogue_decision = self.high_level_tool_runtime.call("dialogue.execute", self.dialogue_agent.execute,
                            game_state=game_state,
                            target=target,
                            player_input=player_input,
                            relevant_memory=dialogue_relevant_memory,
                            consequence_result=execution_context[
                                "consequence_result"
                            ],
                            npc_context=self._build_npc_dialogue_context(target),
                        )

                        dialogue_decision = self._attach_working_dialogue_memory(
                            dialogue_decision=dialogue_decision,
                            target=target,
                        player_input=player_input,
                        )

                        self.apply_state_updates(
                            updates=dialogue_decision.get(
                                "state_updates",
                                {}
                            ),
                            source="DialogueAgent",
                            reason=dialogue_decision.get(
                                "message",
                                "Structured dialogue decision"
                            ),
                            snapshot_id=snapshot_id,
                            expected_version=state_version,
                        )

                        result = self.high_level_tool_runtime.call("dialogue_generator.execute", self.dialogue_generator_agent.execute,
                            dialogue_result=dialogue_decision,
                            game_state=self.game_state_manager.get_state()
                        )
                        result = self.high_level_tool_runtime.call("dialogue_validator.validate", self.dialogue_validator_agent.validate,
                            generated_result=result,
                            dialogue_decision=dialogue_decision,
                            game_state=self.game_state_manager.get_state(),
                        )

                        execution_result = result.get(
                            "message",
                            ""
                        )
                        player_response = result.get(
                            "player_response",
                            execution_result
                        )
                        completed_tasks[task_id] = result

                    elif agent_type == "event_step":
                        step_name = task.get("step")
                        event_context = execution_context["event_context"]

                        if step_name == "calculate_event_probabilities":
                            result = self.typed_tool_runtime.call("event_step.calculate_event_probabilities", self.event_agent.calculate_event_probabilities,
                                game_state=game_state,
                                player_input=player_input,
                                requested_location=target,
                                relevant_memory=execution_context["semantic_memory_results"]
                            )

                        elif step_name == "sample_event":
                            result = self.typed_tool_runtime.call("event_step.sample_event", self.event_agent.sample_event,
                                event_probabilities=event_context["event_probabilities"]
                            )

                        elif step_name == "check_event_plausibility":
                            result = self.typed_tool_runtime.call("event_step.check_event_plausibility", self.event_agent.check_event_plausibility,
                                selected_event=event_context["selected_event"],
                                requested_location=event_context["requested_location"],
                                game_state=game_state,
                                relevant_memory=execution_context["semantic_memory_results"]
                            )

                        elif step_name == "detect_conflict":
                            result = self.typed_tool_runtime.call("event_step.detect_conflict", self.event_agent.detect_conflict,
                                selected_event=event_context["selected_event"],
                                event_plausible=event_context["event_plausible"],
                                game_state=game_state,
                                player_input=player_input,
                                relevant_memory=execution_context["semantic_memory_results"]
                            )

                        elif step_name == "escalate_conflict":
                            result = self.typed_tool_runtime.call("event_step.escalate_conflict", self.event_agent.escalate_conflict,
                                conflict_detected=event_context["conflict_detected"],
                                conflict_type=event_context["conflict_type"],
                                conflict_severity=event_context["conflict_severity"],
                                conflict_participants=event_context["conflict_participants"],
                                conflict_reason=event_context["conflict_reason"],
                                game_state=game_state,
                                player_input=player_input
                            )

                        elif step_name == "apply_event_result":
                            result = self.typed_tool_runtime.call("event_step.apply_event_result", self.event_agent.apply_event_result,
                                selected_event=event_context["selected_event"],
                                event_plausible=event_context["event_plausible"],
                                requested_location=event_context["requested_location"],
                                plausibility_reason=event_context["plausibility_reason"],
                                game_state=game_state,
                                conflict_detected=event_context["conflict_detected"],
                                conflict_record=event_context["conflict_record"]
                            )

                            self.apply_state_updates(
                                updates=result["state_updates"],
                                source="EventAgent",
                                reason=result["message"],
                                snapshot_id=snapshot_id,
                                expected_version=state_version,
                            )

                            event_context["event_message"] = result["message"]

                            movement_message = self._build_exploration_movement_text(
                                player_input=player_input,
                                requested_location=event_context["requested_location"]
                            )

                            final_event = result.get("data", {}).get(
                                "final_event",
                                "nothing_special"
                            )

                            if final_event == "nothing_special":
                                player_response = movement_message
                            else:
                                player_response = (
                                    f"{movement_message} {result['message']}"
                                ).strip()

                        elif step_name == "generate_followup_event":
                            result = self.typed_tool_runtime.call("event_step.generate_followup_event", self.event_agent.generate_followup_event,
                                final_event=event_context["final_event"],
                                conflict_detected=event_context["conflict_detected"],
                                conflict_type=event_context["conflict_type"],
                                conflict_status=event_context["conflict_status"],
                                conflict_severity=event_context["escalated_conflict_severity"],
                                game_state=game_state,
                                requested_location=event_context.get("requested_location"),
                            )

                            self.apply_state_updates(
                                updates=result["state_updates"],
                                source="EventAgent",
                                reason=result["message"],
                                snapshot_id=snapshot_id,
                                expected_version=state_version,
                            )

                        else:
                            raise Exception(f"Unknown event step: {step_name}")

                        if "data" in result:
                            event_context.update(result["data"])

                        execution_result = result["message"]
                        completed_tasks[task_id] = result

                    elif agent_type == "exploration":
                        if execution_context["action_blocked"]:
                            result = self.build_blocked_action_result(execution_context)
                        else:
                            result = self.high_level_tool_runtime.call("exploration.execute", self.exploration_agent.execute,
                                game_state,
                                player_input=player_input
                            )

                        self.apply_state_updates(
                            updates=result["state_updates"],
                            source="ExplorationAgent",
                            reason=result["message"],
                            snapshot_id=snapshot_id,
                            expected_version=state_version,
                        )

                        execution_result = result["message"]

                        # ExplorationAgent is deterministic and its message is
                        # already suitable for the player. A later event step
                        # may replace this response with a more specific one.
                        player_response = result["message"]
                        completed_tasks[task_id] = result

                    elif agent_type == "tavern":
                        if execution_context["action_blocked"]:
                            result = self.build_blocked_action_result(execution_context)
                        else:
                            result = commit_tavern_action(
                                self.game_state_manager,
                                self.tavern_agent,
                                player_input,
                                target=target,
                                tool_runtime=self.high_level_tool_runtime,
                            )
                            if result.get("success") and result.get("data", {}).get("relationship_event"):
                                self.reconcile_pending_npc_events()

                        execution_result = result["message"]
                        player_response = result["message"]
                        completed_tasks[task_id] = result

                    elif agent_type == "memory":
                        state_after_action = self.game_state_manager.get_state()

                        memory_item = self.memory_system.add_event(
                            player_input=player_input,
                            intent=intent,
                            target=target,
                            system_result=player_response or execution_result,
                            state_before=state_before_turn,
                            state_after=state_after_action
                        )

                        if intent in {"dialogue_action", "persuasion_action"}:
                            # Narrative rumors are separate from mechanically
                            # completed events and don't change game state.
                            # Reuse the EXACT topic selected for generation.
                            # Selecting a second time during memory write can
                            # silently create a different rumor ID or advance
                            # the pool without ever telling the selected story.
                            remembered = getattr(self, "_turn_rumor_links", [])
                            rumor_ids = self.world_rumors.record_dialogue(
                                target, player_input, player_response or execution_result,
                                delivered=remembered,
                            )
                            for rumor_id in rumor_ids:
                                record = next((r for r in self.world_rumors.rumors
                                               if r.get("rumor_id") == rumor_id), {})
                                print("[WORLD RUMOR] rumor_id=" + rumor_id
                                      + " event_source=" + str(record.get("source_type", "unknown"))
                                      + " pool_event_id=" + str(record.get("pool_event_id"))
                                      + " origin_npc=" + str(record.get("origin_npc"))
                                      + " status=" + str(record.get("status")))

                        semantic_event = annotate_service_memory(
                            self.memory_system,
                            memory_item,
                            completed_tasks.get("execute_tavern_action") if intent == "tavern_action" else None,
                        )
                        self.semantic_memory_system.add_event(semantic_event)

                        memory_event_for_log = (
                            f"Player input: {player_input}. "
                            f"Intent: {intent}. "
                            f"Target: {target}. "
                            f"System result: {player_response or execution_result}"
                        )

                        self.execution_logger.set_memory_event(memory_event_for_log)

                        completed_tasks[task_id] = {
                            "success": True,
                            "message": "Memory and semantic memory updated.",
                            "state_updates": {}
                        }

                    elif agent_type == "narrative":
                        final_state = self.game_state_manager.get_state()

                        # Deterministic agents already produced a complete
                        # player-facing response. Keep the narrative node in
                        # old DAG templates for compatibility, but bypass the
                        # LLM call whenever such a response exists.
                        if player_response is not None:
                            context_updates: Dict[str, Any] = {
                                "active_intent": intent,
                                "active_target": self._context_target_after_turn(intent, target),
                            }

                            if intent == "exploration_action" and target:
                                context_updates["active_location"] = target
                                context_updates["active_conversation"] = None
                            elif intent in {"dialogue_action", "persuasion_action", "tavern_action"}:
                                context_updates["active_conversation"] = (
                                    self._context_target_after_turn(intent, target)
                                )

                            self.apply_state_updates(
                                updates=context_updates,
                                source="ExecutionEngine",
                                reason="Update active interaction context",
                                snapshot_id=snapshot_id,
                                expected_version=self.game_state_manager.get_state_with_version()[1],
                            )
                            final_state = self.game_state_manager.get_state()

                            self.execution_logger.finish_turn(
                                state_after=final_state,
                                final_response=player_response
                            )

                            completed_tasks[task_id] = {
                                "success": True,
                                "message": player_response,
                                "state_updates": {},
                                "narrative_bypassed": True
                            }

                            task_elapsed = time.perf_counter() - task_started
                            task_timings.append({
                                "task_id": task_id,
                                "agent": agent_type,
                                "seconds": task_elapsed
                            })
                            task_timing_recorded = True
                            self._print_task_timing(
                                task_id=task_id,
                                agent_type=agent_type,
                                elapsed_seconds=task_elapsed
                            )
                            self._print_turn_profile(
                                turn_started=turn_started,
                                task_timings=task_timings,
                                architecture_trace=architecture_trace,
                            )

                            return player_response

                        recent_memory = self.memory_system.retrieve_recent_events()

                        combined_memory = (
                            recent_memory
                            + execution_context["semantic_memory_results"]
                            + [
                                f"Precondition results: {execution_context['precondition_results']}",
                                f"Consequence decision: {execution_context['consequence_result']}",
                                f"Event context: {execution_context['event_context']}"
                            ]
                        )

                        narrative = self.high_level_tool_runtime.call("narrative.generate", self.narrative_agent.generate,
                            player_input=player_input,
                            intent=intent,
                            target=target,
                            game_state=final_state,
                            execution_result=execution_result,
                            memory_events=combined_memory
                        )

                        self.execution_logger.finish_turn(
                            state_after=final_state,
                            final_response=narrative
                        )

                        completed_tasks[task_id] = narrative

                        task_elapsed = time.perf_counter() - task_started
                        task_timings.append({
                            "task_id": task_id,
                            "agent": agent_type,
                            "seconds": task_elapsed
                        })
                        task_timing_recorded = True
                        self._print_task_timing(
                            task_id=task_id,
                            agent_type=agent_type,
                            elapsed_seconds=task_elapsed
                        )
                        self._print_turn_profile(
                            turn_started=turn_started,
                            task_timings=task_timings,
                            architecture_trace=architecture_trace,
                        )

                        return narrative

                    else:
                        raise Exception(f"Unknown agent type: {agent_type}")

                except Exception as error:
                    error_message = str(error)

                    self.execution_logger.add_error(task_id, error_message)
                    architecture_trace["fallbacks"] += 1
                    self.execution_logger.add_fallback(task_id, fallback_name)

                    fallback_result = self.fallback_manager.handle_fallback(
                        fallback_name=fallback_name,
                        task_id=task_id,
                        agent_type=agent_type,
                        game_state=self.game_state_manager.get_state(),
                        error_message=error_message
                    )

                    self.apply_state_updates(
                        updates=fallback_result["state_updates"],
                        source="FallbackManager",
                        reason=fallback_result["message"],
                        snapshot_id=snapshot_id,
                        expected_version=self.game_state_manager.get_state_with_version()[1],
                    )

                    execution_result = fallback_result["message"]
                    completed_tasks[task_id] = fallback_result

                    # A failed fallback is terminal for this turn. In particular,
                    # downstream tasks must not consume missing intermediate data
                    # simply because the failed task_id exists in completed_tasks.
                    # Do not roll back the entire snapshot here: earlier tasks
                    # may already have committed gameplay/NPC/memory changes.
                    if not fallback_result.get("success", False):
                        final_state = self.game_state_manager.get_state()
                        self.execution_logger.finish_turn(
                            state_after=final_state,
                            final_response=execution_result
                        )
                        task_elapsed = time.perf_counter() - task_started
                        task_timings.append({
                            "task_id": task_id,
                            "agent": agent_type,
                            "seconds": task_elapsed
                        })
                        task_timing_recorded = True
                        self._print_task_timing(
                            task_id=task_id,
                            agent_type=agent_type,
                            elapsed_seconds=task_elapsed
                        )
                        self._print_turn_profile(
                            turn_started=turn_started,
                            task_timings=task_timings,
                            architecture_trace=architecture_trace,
                        )
                        return execution_result

                    if agent_type == "narrative":
                        final_state = self.game_state_manager.get_state()

                        self.execution_logger.finish_turn(
                            state_after=final_state,
                            final_response=execution_result
                        )

                        task_elapsed = time.perf_counter() - task_started
                        task_timings.append({
                            "task_id": task_id,
                            "agent": agent_type,
                            "seconds": task_elapsed
                        })
                        task_timing_recorded = True
                        self._print_task_timing(
                            task_id=task_id,
                            agent_type=agent_type,
                            elapsed_seconds=task_elapsed
                        )
                        self._print_turn_profile(
                            turn_started=turn_started,
                            task_timings=task_timings,
                            architecture_trace=architecture_trace,
                        )

                        return execution_result

                finally:
                    if not task_timing_recorded:
                        task_elapsed = time.perf_counter() - task_started
                        task_timings.append({
                            "task_id": task_id,
                            "agent": agent_type,
                            "seconds": task_elapsed
                        })
                        self._print_task_timing(
                            task_id=task_id,
                            agent_type=agent_type,
                            elapsed_seconds=task_elapsed
                        )

        # Keep persistent interaction context semantically clean.
        # Locations belong in active_location; only NPCs belong in active_target.
        context_updates: Dict[str, Any] = {
            "active_intent": intent,
            "active_target": self._context_target_after_turn(intent, target),
        }

        if intent == "exploration_action" and target:
            context_updates["active_location"] = target
            context_updates["active_conversation"] = None
        elif intent in {"dialogue_action", "persuasion_action", "tavern_action"}:
            npc_target = self._context_target_after_turn(intent, target)
            context_updates["active_conversation"] = npc_target

        self.apply_state_updates(
            updates=context_updates,
            source="ExecutionEngine",
            reason="Update active interaction context",
            snapshot_id=snapshot_id,
            expected_version=self.game_state_manager.get_state_with_version()[1],
        )

        final_state = self.game_state_manager.get_state()

        final_response = player_response or execution_result

        self.execution_logger.finish_turn(
            state_after=final_state,
            final_response=final_response
        )

        self._print_turn_profile(
            turn_started=turn_started,
            task_timings=task_timings,
            architecture_trace=architecture_trace,
        )

        return final_response
