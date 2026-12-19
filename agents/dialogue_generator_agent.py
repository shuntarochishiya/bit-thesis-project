from __future__ import annotations

from typing import Any, Dict, List, Optional
import time
import os
import re

import requests

from agents.dialogue_validator_agent import DialogueValidatorAgent
from memory.world_rumor_memory import excessive_shared_overlap, narrative_anchor, selected_pool_alignment
from agents.world_facts import (
    grounded_reply, grounded_followup_reply, is_context_followup,
    is_news_question, is_news_followup, is_stock_question, news_followup_anchor,
    grounded_news_reply, confirmed_shipments, format_verified_events, _verified_stock,
    missing_investigation_topic, information_request_kind, information_response_issue,
    creative_followup_anchor, missing_followup_subject,
)


class DialogueGeneratorAgent:
    """
    Generates the final first-person NPC reply with an LLM.

    Responsibilities:
    - receive a structured decision from DialogueAgent;
    - build a grounded prompt from NPC state, personality and memory;
    - call Ollama;
    - validate the generated reply;
    - preserve deterministic state updates;
    - return a safe fallback if generation fails.

    This agent must not:
    - calculate combat;
    - change inventory;
    - invent completed actions;
    - directly modify game state;
    - decide whether an action is allowed.
    """

    DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
    DEFAULT_MODEL = "qwen2.5:3b"

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        ollama_url: str = DEFAULT_OLLAMA_URL,
        timeout: int = 180,
        max_memory_items: int = 3,
        debug: bool = True
    ) -> None:
        self.model_name = model_name
        self.ollama_url = ollama_url
        self.timeout = timeout
        self.max_memory_items = max_memory_items
        self.debug = debug

    def execute(
        self,
        dialogue_result: Dict[str, Any],
        game_state: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Converts a structured DialogueAgent result into a final NPC reply.

        Parameters
        ----------
        dialogue_result:
            Result returned by DialogueAgent.

        game_state:
            Current global game state. It is used only as read-only
            context for the prompt.

        Returns
        -------
        Dict[str, Any]
            Final result containing player_response, response_source,
            model metadata and the original deterministic state updates.
        """
        game_state = game_state or {}

        if not isinstance(dialogue_result, dict):
            return self._build_error_result(
                dialogue_result={},
                error="DialogueGeneratorAgent received an invalid result."
            )

        success = bool(dialogue_result.get("success", False))
        data = dialogue_result.get("data", {})

        if not isinstance(data, dict):
            data = {}

        if not success:
            return self._handle_unsuccessful_decision(
                dialogue_result=dialogue_result,
                data=data
            )

        generate_dialogue = bool(
            data.get("generate_dialogue", True)
        )

        if not generate_dialogue:
            return self._handle_non_generated_result(
                dialogue_result=dialogue_result,
                data=data
            )

        dialogue_context = data.get(
            "dialogue_context",
            {}
        )

        if not isinstance(dialogue_context, dict):
            dialogue_context = {}

        target = str(dialogue_context.get("target", ""))
        player_input = str(dialogue_context.get("player_input", ""))
        history = dialogue_context.get("conversation_history", [])

        relevant_memories, memory_diagnostics = self._collect_prompt_memory_context(
            dialogue_context=dialogue_context,
            player_input=player_input,
            target=target,
        )
        prompt = self._build_prompt(
            dialogue_result=dialogue_result,
            data=data,
            dialogue_context=dialogue_context,
            game_state=game_state,
            relevant_memories=relevant_memories,
        )

        has_personal_beliefs = bool(
            dialogue_context.get("relevant_semantic_beliefs", [])
        )

        response_source = (
            "llm_with_memory"
            if relevant_memories or has_personal_beliefs
            else "llm"
        )

        # A claim about a past sale is a factual question, not an invitation
        # to invent a shared memory. When there is no supporting NPC-specific
        # record, answer deterministically instead of trusting an LLM to deny it.
        # This guard is deliberately limited to past-sale claims.
        refuses = bool(data.get("refuses_conversation") or dialogue_context.get("hostile"))
        refuses = refuses or str(data.get("npc_intent", "")).lower() in {
            "refuse_trade", "refuse_conversation", "order_player_to_leave", "avoid_player"
        }
        if self._is_unverified_personal_sale(dialogue_context) and not refuses:
            if self.debug:
                print("[NPC MEMORY GUARD] Unverified personal sale; using grounded reply.")
            return self._build_success_result(
                dialogue_result=dialogue_result,
                generated_reply=self._generate_fallback_reply(data, dialogue_context),
                response_source="deterministic_fallback",
                generation_time=0.0,
                prompt=prompt,
                relevant_memories=relevant_memories,
                validation={
                    "valid": True,
                    "reason": "Unverified past sale handled without LLM generation.",
                },
                memory_diagnostics=memory_diagnostics,
            )

        # LLM-first: news, stock questions, and contextual follow-ups all reach
        # Ollama. Grounding facts are supplied in the prompt and checked again
        # after generation. Only errors/unsafe output use deterministic text.
        start_time = time.perf_counter()
        ollama_calls: List[Dict[str, Any]] = []

        def call_model(text: str, attempt: str) -> str:
            profile: Dict[str, Any] = {
                "attempt": attempt,
                "prompt_mode": "repair" if attempt == "repair" else (
                    "compact_social" if text.startswith("Speak as the ") else "standard"
                ),
            }
            ollama_calls.append(profile)
            started = time.perf_counter()
            try:
                reply = self._call_ollama(text, profile=profile)
                profile["status"] = "ok"
                return reply
            except Exception as error:
                profile["status"] = "error"
                profile["error_type"] = type(error).__name__
                raise
            finally:
                profile["wall_seconds"] = round(time.perf_counter() - started, 6)

        try:
            generated_reply = call_model(prompt, "initial")

            # Keep a complete portion of the model's answer when possible.
            # Do not replace ordinary unpunctuated dialogue unnecessarily.
            if self._reply_looks_truncated(generated_reply):
                salvaged = self._salvage_complete_reply(generated_reply)
                if salvaged and self._validate_reply(
                    salvaged, data, dialogue_context
                )["valid"]:
                    if self.debug:
                        print("[NPC REPLY] Removed incomplete trailing text.")
                    generated_reply = salvaged
                    response_source = "llm_salvaged"
                else:
                    if self.debug:
                        print("[NPC REPLY] No complete valid reply; using contextual fallback.")
                    generated_reply = (
                        grounded_followup_reply(game_state, target, player_input, history)
                        or grounded_reply(game_state, target, player_input)
                        or self._truncation_fallback(data, dialogue_context)
                    )
                    response_source = "deterministic_fallback"

            generation_time = round(
                time.perf_counter() - start_time,
                3
            )

            validation = self._validate_reply(
                generated_reply=generated_reply,
                data=data,
                dialogue_context=dialogue_context,
            )
            # The same factual/role validator that ExecutionEngine uses must
            # also run here. Otherwise invalid LLM output gets replaced by a
            # canned response without giving the model a chance to correct it.
            def check_full(reply: str) -> Dict[str, Any]:
                local = self._validate_reply(reply, data, dialogue_context)
                if not local["valid"]:
                    return local
                request_issue = information_response_issue(
                    information_request_kind(player_input, target), reply,
                    game_state, target,
                )
                if request_issue:
                    return {"valid": False, "reason": request_issue}
                if self._looks_like_old_transaction_receipt(reply):
                    return {"valid": False, "reason": "Repeated a mechanical transaction receipt as NPC dialogue."}
                # A pool event is a creative seed, not a lexical contract.
                # Semantic rephrasings (whispers, echoes, eerie laughter, etc.)
                # must never trigger an expensive retry or canned fallback.
                # Narrative continuity is checked separately for explicit
                # follow-ups, while game mechanics remain strictly validated.
                if not selected_pool_alignment(reply, dialogue_context.get("world_rumors", [])) and self.debug:
                    print("[NPC RUMOR] Soft topic mismatch (no retry): creative retelling retained.")
                for rumor in dialogue_context.get("world_rumors", []):
                    if (isinstance(rumor, dict) and rumor.get("knowledge") == "shared_rumor"
                            and rumor.get("origin_npc") != target
                            and excessive_shared_overlap(reply, rumor.get("origin_version", ""))):
                        return {"valid": False, "reason": "Copied another NPC's rumor wording. Retell the same subject with your own phrasing and perspective."}
                if missing_followup_subject(player_input, history, reply):
                    return {
                        "valid": False,
                        "reason": "The player asked to expand the previous topic. Start with that "
                                  "subject before introducing any other ideas or rumors.",
                    }
                checked = DialogueValidatorAgent(debug=False).validate(
                    {"success": True, "player_response": reply, "data": {}},
                    dialogue_decision=dialogue_result,
                    game_state=game_state,
                )
                status = checked.get("data", {}).get("dialogue_validation", {})
                if not status.get("valid", False):
                    return {"valid": False, "reason": "; ".join(status.get("errors", []))}
                return {"valid": True, "reason": ""}

            validation = check_full(generated_reply) if response_source != "deterministic_fallback" else validation
            if not validation["valid"] and response_source != "deterministic_fallback":
                if self.debug:
                    print(f"[NPC REPLY] Rejected first LLM draft: {validation['reason']}")
                    print(f"[NPC REPLY] Rejected draft text: {generated_reply[:500]!r}")
                # Build a fresh, compact prompt rather than repeating the
                # entire history (which can include the very bad answer that
                # caused the failure). This also saves prompt-evaluation time.
                repair_prompt = self._build_repair_prompt(
                    data, dialogue_context, game_state, validation["reason"]
                )
                repaired = call_model(repair_prompt, "repair")
                if self._reply_looks_truncated(repaired):
                    repaired = self._salvage_complete_reply(repaired)
                repair_validation = check_full(repaired)
                if repair_validation["valid"]:
                    generated_reply = repaired
                    validation = repair_validation
                    response_source = "llm_repaired"
                else:
                    if self.debug:
                        print(f"[NPC REPLY] Repair rejected: {repair_validation['reason']}")
                        print(f"[NPC REPLY] Rejected repair text: {repaired[:500]!r}")
                    generated_reply = (
                        grounded_followup_reply(game_state, target, player_input, history)
                        or grounded_reply(game_state, target, player_input)
                        or self._truncation_fallback(data, dialogue_context)
                    )
                    response_source = "deterministic_fallback"
                    validation = {"valid": True, "reason": "Both LLM drafts rejected; safe fallback."}
            generation_time = round(time.perf_counter() - start_time, 3)

            return self._build_success_result(
                dialogue_result=dialogue_result,
                generated_reply=generated_reply,
                response_source=response_source,
                generation_time=generation_time,
                prompt=prompt,
                relevant_memories=relevant_memories,
                validation=validation,
                memory_diagnostics=memory_diagnostics,
                ollama_calls=ollama_calls,
            )

        except Exception as error:
            generation_time = round(
                time.perf_counter() - start_time,
                3
            )

            fallback_reply = (
                grounded_followup_reply(game_state, target, player_input, history)
                or grounded_reply(game_state, target, player_input)
                or self._generate_fallback_reply(data, dialogue_context)
            ) if not refuses else self._generate_fallback_reply(data, dialogue_context)

            if self.debug:
                print(
                    "[DEBUG] Dialogue generation failed: "
                    f"{error}"
                )

            return self._build_success_result(
                dialogue_result=dialogue_result,
                generated_reply=fallback_reply,
                response_source="deterministic_fallback",
                generation_time=generation_time,
                prompt=prompt,
                relevant_memories=relevant_memories,
                validation={
                    "valid": False,
                    "reason": str(error)
                },
                generation_error=str(error),
                memory_diagnostics=memory_diagnostics,
                ollama_calls=ollama_calls,
            )

    @staticmethod
    def _looks_like_old_transaction_receipt(reply: str) -> bool:
        """Reject only mechanical UI phrasing, never natural recollections.

        'I remember your mead' is fine; 'You order mead for 5 coins' is not.
        """
        return bool(re.search(
            r"\byou (?:order|ordered|purchase|purchased|buy|bought)\s+.{1,70}?"
            r"\s+for\s+\d+\s+coins?\b|\byou now have\s+\d+\s+coins?\b",
            reply or "", re.I,
        ))

    def _build_repair_prompt(
        self,
        data: Dict[str, Any],
        context: Dict[str, Any],
        game_state: Dict[str, Any],
        failure_reason: str,
    ) -> str:
        """Retry with verified facts, NOT a second copy of bad memories.

        Applicable to every NPC; no merchant-specific dialogue script.
        """
        target = str(context.get("target", "NPC"))
        player_input = str(context.get("player_input", ""))
        personality = context.get("personality") or context.get("profile", {}).get("personality", {})
        request_kind = information_request_kind(player_input, target)
        voice = context.get("voice") or context.get("profile", {}).get("voice", "")
        facts = [
            f"Role: {target}",
            f"Role restrictions: {self._role_guidance(target)}",
            f"Personality: {self._format_value(personality)}",
            f"Characteristic speaking style: {voice or 'Follow the NPC personality.'}",
            f"Relationship: trust={context.get('trust', 'unknown')}, hostile={context.get('hostile', False)}",
            f"Current location: {game_state.get('location', 'unknown')}",
            f"Confirmed public events: {format_verified_events(game_state, target)}",
        ]
        if request_kind in {"stock_overview", "stock_updates"}:
            stock = _verified_stock(game_state, target)
            facts.append("Verified stock: " + ("unknown" if stock is None else str(stock)))
            facts.append("Confirmed deliveries: " + str(confirmed_shipments(game_state, target)))
        if request_kind == "world_news":
            facts.append("Rumor topic guidance: " + grounded_news_reply(game_state, target))
        for link in context.get("world_rumors", [])[:2]:
            if isinstance(link, dict):
                facts.append("Shared topic to retell from YOUR perspective: " +
                             str(link.get("story_anchor") or narrative_anchor(link.get("story", ""), link.get("pool_event_id")))[:250])
        history = context.get("conversation_history", [])
        anchor = creative_followup_anchor(player_input, history)
        if anchor:
            facts.append("Prior rumor being discussed (unconfirmed): " + str(anchor.get("npc", ""))[:240])
        facts_text = "\n".join(facts)
        return (
            "Speak as a lively, believable fantasy NPC directly to the player. "
            "Your PREVIOUS answer was unsuitable: " + failure_reason + ". "
            "Try a fresh response, NOT a technical disclaimer or paraphrase of your prior answer. "
            "Answer the player's actual latest question in your own words. "
            "You may invent imaginative wares, rumors, places and stories. Do not claim "
            "a mechanical transaction, inventory transfer, or quest completion "
            "unless the game state authorizes it. Stay on the conversation subject. "
            "No narration or role labels. Keep it to 1-3 natural sentences.\n" +
            facts_text + "\nPlayer: " + player_input + "\nNPC:"
        )

    # =========================================================
    # Prompt construction
    # =========================================================

    @staticmethod
    def _is_memory_recall_question(player_input: str) -> bool:
        """Recognize questions that ask the NPC to recall an earlier statement.

        These requests must be answered from the conversation record, not by
        extending the story with newly generated details.
        """
        text = str(player_input or "").strip().lower()
        patterns = (
            r"\bwho\s+(?:was|were)\s+i\s+(?:looking for|asking about|talking about)\b",
            r"\bwhere\s+(?:was|were)\s+(?:he|she|they|the\s+[\w'-]+)\s+(?:last\s+)?(?:seen|spotted|reported)\b",
            r"\bwhat\s+did\s+i\s+(?:tell|say|mention|ask)\s+you\b",
            r"\bwhat\s+did\s+you\s+tell\s+me\b",
            r"\bwhat\s+(?:was|were)\s+(?:the\s+)?(?:rumou?r|story|report|lead)\b",
            r"\bwhere\s+did\s+i\s+say\b",
            r"\bremind\s+me\b",
            r"\bwhat\s+do\s+you\s+remember\s+about\b",
            r"\bwhat\s+(?:was|were)\s+(?:the\s+)?(?:name|place|location|last\s+known\s+whereabouts)\b",
        )
        return any(re.search(pattern, text, re.I) for pattern in patterns)

    @staticmethod
    def _format_provenance_guidance(
        recall_question: bool,
        creative_rumor_request: bool,
    ) -> str:
        """Explain how each supplied context source may be used as evidence."""
        lines = [
            "Evidence provenance is mandatory:",
            "- Verified world state and completed public events are facts only when explicitly listed in their dedicated sections.",
            "- Player statements are PLAYER-REPORTED leads, not independent confirmation; attribute them to the player or to the report they mentioned.",
            "- Earlier NPC dialogue records what you previously said, not proof that those claims were true. Never promote your own generated details into confirmed facts.",
            "- NPC personal memories carry source/confidence: experienced or witnessed means direct observation; heard means hearsay; inferred means a hypothesis. Preserve that distinction and uncertainty.",
            "- Semantic interaction summaries and personal beliefs provide context, not independent proof of world events.",
            "- Preserve rumor status. Unconfirmed or shared rumors must remain clearly presented as rumors, not verified events.",
        ]
        if recall_question:
            lines.append(
                "MEMORY-RECALL MODE: answer only what the player previously stated or what verified records explicitly establish. If the source is the player's report, say so. Do not add times, motives, missions, sightings, companions, routes, or other details absent from the source. If something is unknown, say you do not know."
            )
        elif creative_rumor_request:
            lines.append(
                "CREATIVE RUMOR MODE: inventing story details is allowed, but present the invented material as hearsay or an unconfirmed rumor; do not claim firsthand knowledge or change mechanical state."
            )
        else:
            lines.append(
                "FACTUAL-LEAD MODE: when discussing a named person, quest, report, sighting, or location, do not invent concrete circumstances. You may offer a clearly labelled possibility, but distinguish it from what is actually known."
            )
        return "\n".join(lines)

    @staticmethod
    def _is_social_discount_request(player_input: str) -> bool:
        """Distinguish a discount negotiation from a request for stock."""
        text = str(player_input or "").lower()
        if re.search(r"\b(?:stock|inventory|wares|goods|items?|sell|selling|available|shipments?|deliveries)\b", text):
            return False
        return bool(
            re.search(r"\bdiscount\b", text)
            and re.search(r"\b(?:negotiate|ask for|give me|offer me|can you|could you|would you)\b", text)
        )

    def _build_prompt(
        self,
        dialogue_result: Dict[str, Any],
        data: Dict[str, Any],
        dialogue_context: Dict[str, Any],
        game_state: Dict[str, Any],
        relevant_memories: Optional[List[str]] = None,
    ) -> str:
        target = str(
            dialogue_context.get(
                "target",
                data.get("target", "unknown NPC")
            )
        )

        player_input = str(
            dialogue_context.get(
                "player_input",
                ""
            )
        ).strip()

        profile = dialogue_context.get(
            "profile",
            {}
        )

        if not isinstance(profile, dict):
            profile = {}

        npc_state = dialogue_context.get(
            "npc_state",
            {}
        )

        if not isinstance(npc_state, dict):
            npc_state = {}

        personality = dialogue_context.get(
            "personality",
            profile.get("personality", {})
        )

        goals = dialogue_context.get(
            "goals",
            profile.get("goals", [])
        )

        npc_intent = str(
            data.get(
                "npc_intent",
                "answer_player"
            )
        )

        emotion = str(
            data.get(
                "emotion",
                dialogue_context.get(
                    "emotion",
                    "neutral"
                )
            )
        )

        tone = str(
            data.get(
                "tone",
                "conversational"
            )
        )

        topic = str(
            data.get(
                "topic",
                "player_request"
            )
        )

        reaction_style = str(
            data.get(
                "reaction_style",
                "neutral"
            )
        )

        response_length = str(
            data.get(
                "response_length",
                "medium"
            )
        )

        current_goal = str(
            data.get(
                "current_goal",
                dialogue_context.get(
                    "current_goal",
                    "respond appropriately"
                )
            )
        )

        allow_trade = bool(
            data.get(
                "allow_trade",
                False
            )
        )

        refuses_conversation = bool(
            data.get(
                "refuses_conversation",
                False
            )
        )

        memories = (
            list(relevant_memories)
            if relevant_memories is not None
            else self._collect_relevant_memories(
                dialogue_context, player_input=player_input, target=target
            )
        )
        memory_text = self._format_memories(memories)

        semantic_beliefs = dialogue_context.get(
            "relevant_semantic_beliefs",
            []
        )
        belief_text = self._format_semantic_beliefs(
            semantic_beliefs
        )

        conversation_history = dialogue_context.get(
            "conversation_history",
            []
        )
        conversation_text = self._format_conversation_history(
            conversation_history
        )
        story_links = dialogue_context.get("world_rumors", [])
        story_lines = []
        for link in story_links[:2]:
            if not isinstance(link, dict):
                continue
            story_lines.append(
                f"- {link.get('rumor_id')} [pool_event_id={link.get('pool_event_id') or 'none'}]: "
                f"{str(link.get('story_anchor') or narrative_anchor(link.get('story', ''), link.get('pool_event_id')))[:300]} "
                f"[origin={link.get('origin_npc')}, "
                f"status={link.get('status')}, "
                f"knowledge={link.get('knowledge')}, "
                f"your_version={str(link.get('npc_version') or 'not yet told')[:180]}]"
            )
        linked_stories = "\n".join(story_lines)
        older_dialogue = dialogue_context.get("prior_session_memories", [])
        older_dialogue_text = (
            self._format_conversation_history(older_dialogue)
            if older_dialogue else ""
        )
        # A recall question is not an invitation to embellish the previous
        # story. It must take priority over creative follow-up handling.
        recall_question = self._is_memory_recall_question(player_input)

        # A tavern purchase is a side action, not a new dialogue topic. Give
        # Qwen the earlier news turn explicitly when the player resumes it.
        news_anchor = (
            None if recall_question
            else creative_followup_anchor(player_input, conversation_history)
        )
        if recall_question:
            followup_guidance = (
                "The player is asking you to recall information from the earlier conversation. "
                "Answer only from the player's recorded statements and explicitly verified records. "
                "Attribute player-reported leads to the player/report; your previous dialogue is not "
                "independent evidence. Do not embellish the answer with new plot details."
            )
        elif news_anchor:
            anchor_reply = str(news_anchor.get("npc") or "")[:350]
            followup_guidance = (
                "This is a follow-up to an EARLIER NPC story or report, even "
                "if a drink purchase or other service happened in between. "
                "Continue THAT topic, not the drink order. Earlier NPC words: "
                + repr(anchor_reply)
                + ". The player is reacting to that story; respond to their "
                  "intention naturally. This is NOT a quest acceptance or a "
                  "confirmed event. Inventing new details of the SAME story is allowed. "
                "If the player says they will investigate, acknowledge the "
                "specific earlier rumor rather than asking what they mean."
            )
        elif is_context_followup(player_input, conversation_history):
            followup_guidance = (
                "This is a follow-up to the last substantive NPC conversation "
                "(not an intervening service transaction). Address that "
                "specific topic directly. Earlier NPC claims are not world facts."
            )
        else:
            followup_guidance = ""
        personality_text = self._format_value(personality)
        goals_text = self._format_value(goals)
        voice_text = str(dialogue_context.get("voice") or profile.get("voice") or "Follow the NPC personality.")

        world_context = self._build_world_context(
            game_state
        )
        verified_event_text = format_verified_events(game_state, target)
        verified_stock = _verified_stock(game_state, target) if target == "merchant" else None
        stock_text = (
            "Not supplied / unknown" if verified_stock is None
            else (", ".join(verified_stock) if verified_stock else "Confirmed empty")
        )

        # Read-only facts for the model. These are NOT generated responses.
        # Even a stock/news request must pass through Ollama.
        fact_guidance = ""
        request_kind = information_request_kind(player_input, target)
        # A negotiation can mention "price" without asking for inventory.
        # Only disambiguate when the engine already supplied a social outcome.
        # Keep the original classification outside this opt-in experiment.
        social_discount = (
            os.environ.get("NPC_COMPACT_SOCIAL_PROMPT", "0") == "1"
            and target.lower() == "merchant"
            and bool(dialogue_context.get("social_action_outcome"))
            and self._is_social_discount_request(player_input)
        )
        if social_discount and request_kind == "stock_overview":
            request_kind = None
        if request_kind == "world_news" and not recall_question:
            fact_guidance = (
                "The player is asking for news: tell a vivid, specific rumor "
                "in your own character voice. Lead with what supposedly happened, "
                "where, or to whom; give a memorable concrete detail and a reason "
                "someone would care. Improvise people, places, motives and mysteries. "
                "Keep uncertainty natural, without repetitively disclaiming that "
                "nothing is proven or asking the player to supply the story. "
                "A rumor is not a mechanically completed game event."
            )
        elif request_kind == "stock_updates":
            shipments = confirmed_shipments(game_state, target)
            fact_guidance = (
                "The player is asking about NEW DELIVERIES, not the full catalog. "
                + ("No completed deliveries are recorded in mechanical state. " if not shipments
                   else "Recorded deliveries: " + str(shipments[-2:])[:400] + ". ")
                + "Answer the delivery question directly. Stories about other "
                  "possible shipments are fine, but do not mark a delivery complete."
            )
        elif request_kind == "stock_overview":
            fact_guidance = (
                "The player asks what is AVAILABLE FOR SALE IN GENERAL, not what "
                "was recently delivered. Do NOT answer with news about shipments. "
                + ("Freely describe colorful goods you might carry and entice "
                   "the player to browse. A spoken offer is not an inventory "
                   "transfer or completed sale. Do not mention missing records. "
                   if verified_stock is None else
                   "Recorded inventory: " + stock_text + ". You may "
                   "offer imaginative goods conversationally; only the recorded "
                   "inventory can be transferred by a purchase action. ")
                + "Respond to their latest request rather than repeating your previous answer."
            )
        elif not recall_question and is_news_followup(player_input, conversation_history):
            fact_guidance = (
                "The player is following up on an EARLIER NPC report or rumor. "
                "Begin by developing the previous story rather than switching "
                "subjects. You can invent imaginative details, but do not "
                "execute game events through dialogue."
            )
        role_guidance = self._role_guidance(target)

        # Keep the prompt compact. Past event records can contain full game-state
        # snapshots; those belong to the memory system, not the LLM's dialogue.
        follow_up = bool(conversation_history)
        opening_rule = (
            "Continue the conversation directly. Do NOT greet the player again, "
            "say welcome back, or repeat an introduction."
            if follow_up else
            "A brief greeting is allowed only if the player greets you."
        )
        # Assemble only relevant context sections, instead of repeating fixed
        # instructions and empty memory placeholders on every Qwen request.
        context_sections = []
        if world_context != "- No additional verified world facts.":
            context_sections.append("Current world state:\n" + world_context)
        if verified_event_text != "- No confirmed public events are known to this NPC.":
            context_sections.append("Completed public events:\n" + verified_event_text)
        if target == "merchant" and verified_stock is not None:
            context_sections.append("Mechanically available inventory: " + stock_text)
        if conversation_history:
            context_sections.append("Recent dialogue:\n" + conversation_text)
        if followup_guidance:
            context_sections.append(followup_guidance)
        if older_dialogue_text:
            context_sections.append(
                "Older conversations recalled with THIS NPC (not the current session):\n"
                + older_dialogue_text
            )
        if linked_stories:
            selected = next((link for link in story_links if isinstance(link, dict)
                             and link.get("pool_event_id")), None)
            if selected and not recall_question:
                # The chosen event is the central plot of THIS answer, not
                # merely an optional example among remembered conversations.
                context_sections.insert(0,
                    "STORY ASSIGNMENT FOR THIS TURN (highest narrative priority):\n"
                    + "Selected event ID: " + str(selected.get("pool_event_id")) + "\n"
                    + "Core situation (the subject you must actually tell): "
                    + str(selected.get("pool_template") or selected.get("story_anchor") or "")
                    + "\nWrite a fresh, vivid rumor in your own NPC voice, with "
                    + "the CORE SITUATION as the main incident. Explicitly describe "
                    + "what happened or may have happened to the people or place "
                    + "in that situation. Invent names, locations, motives and "
                    + "unusual details freely, but those additions must DEVELOP "
                    + "the core incident, not replace it with another adventure. "
                    + "For example, a person in danger remains a person in danger, "
                    + "not merely someone traveling with valuables. "
                    + "This is an unconfirmed rumor, not a completed game action.")
            else:
                context_sections.append(
                    ("Rumor context for recall (preserve its recorded status):\n" if recall_question
                     else "Shared public rumors (not completed events):\n") + linked_stories
                )
        creative_rumor_request = (
            request_kind == "world_news" or bool(linked_stories)
        ) and not recall_question
        # Opt-in experiment for straightforward social actions only. Preserve
        # all assembled context and use the original prompt for complex topics.
        compact_social = (
            os.environ.get("NPC_COMPACT_SOCIAL_PROMPT", "0") == "1"
            and bool(dialogue_context.get("social_action_outcome"))
            and not recall_question and not creative_rumor_request
            and not request_kind and not followup_guidance and not story_links
        )
        if compact_social:
            context_sections.append(
                "Evidence: only explicitly verified world facts and completed public events are facts. "
                "Player reports and prior NPC dialogue are unverified. Personal memories retain their "
                "source and confidence: experienced/witnessed is direct, heard is hearsay, inferred "
                "is a hypothesis. Semantic summaries and beliefs are context. Keep rumors uncertain."
            )
        else:
            context_sections.append(
                self._format_provenance_guidance(
                    recall_question=recall_question,
                    creative_rumor_request=creative_rumor_request,
                )
            )
        if memories:
            context_sections.append("Relevant past interactions:\n" + memory_text)
        if semantic_beliefs:
            context_sections.append("Personal beliefs:\n" + belief_text)
        if fact_guidance:
            context_sections.append("Current request guidance: " + fact_guidance)

        # Explicitly selected rumor outranks unrelated historical dialogue.
        # A recall question takes priority and must not trigger free invention.
        rumor_rule = (
            "Selected rumor ID and subject are the anchor. Keep the SAME subject; "
            "invent details freely, but don't switch to another event. "
            "Different NPCs may know the same topic independently. "
            "For shared_rumor, retell in YOUR voice rather than copying another NPC."
            if linked_stories and not recall_question else ""
        )
        context_block = "\n".join(context_sections)
        rumor_rule_line = "- " + rumor_rule if rumor_rule else ""
        if compact_social:
            return f"""Speak as the {target} in a fantasy RPG, in first person.
Role: {role_guidance}
Personality: {personality_text}; voice: {voice_text}; goals: {goals_text}.
Emotion: {emotion}; tone: {tone}; trust={dialogue_context.get('trust', 'unknown')}; hostile={dialogue_context.get('hostile', False)}.
Decision: {npc_intent}; topic: {topic}; trade_allowed={allow_trade}; refusing={refuses_conversation}.
{context_block}
Social outcome: {dialogue_context.get('social_action_outcome')}
Answer the latest player input directly in 1-3 lively sentences. {opening_rule}
Respect the decision and recorded outcome. Never invent changes to money, inventory, quests, health or events. Past receipts are not new transactions. No labels, narration or system explanations.
Player: {player_input}
NPC:""".strip()
        return f"""You are the {target} in a fantasy RPG. Reply as this NPC, in first person.
Role: {role_guidance}
Personality: {personality_text}; voice: {voice_text}; goals: {goals_text}.
Emotion: {emotion}; tone: {tone}; trust={dialogue_context.get('trust', 'unknown')}; hostile={dialogue_context.get('hostile', False)}.
NPC decision: {npc_intent}; topic: {topic}; trade_allowed={allow_trade}; refusing={refuses_conversation}.
{context_block}
Rules:
- Answer the player's latest question directly, in character. {opening_rule}
- Usually 1-3 lively sentences; tell more when asked. Keep established story details consistent.
- When following up, continue the last substantive story, even after a service transaction.
{rumor_rule_line}
- Creative invention is welcome for explicit rumor/story requests and selected rumor seeds; frame invented details as unconfirmed hearsay. For factual questions about named people, quests, reports, sightings, locations or prior player statements, do not invent concrete details; offer clearly labelled speculation only. Speech never changes mechanical state.
- Do not claim money, inventory, quests, health, or completed events changed unless given a real action result.
- Past service receipts are NOT NPC dialogue or new purchases; never repeat transaction messages.
- No speaker labels, narration, system explanations or technical disclaimers.
Player: {player_input}
NPC:""".strip()

    @staticmethod
    def _stale_stock_answer(memory: str) -> bool:
        """Filter prior delivery-only dialogue, not actual recorded events."""
        text = str(memory or "")
        # Retrieved event records distinguish player input from the generated
        # response. Only dialogue with a misleading delivery-only response is
        # ignored; other episodic memories remain available.
        if "Event type: dialogue" not in text or "System result:" not in text:
            return False
        response = text.split("System result:", 1)[1].split("State changes:", 1)[0]
        return bool(re.search(
            r"\b(?:no|not|haven't|have not|can't|cannot)\b.{0,100}"
            r"\b(?:deliver(?:y|ies)|shipments?|restock|arrivals?)\b",
            response, re.IGNORECASE | re.DOTALL,
        ))

    @staticmethod
    def _role_guidance(target: str) -> str:
        role = str(target or "").strip().lower()
        guidance = {
            "merchant": (
                "You sell goods and negotiate prices. You are not the bartender "
                "or innkeeper; you do not serve drinks or invent customers "
                "waiting for drinks. You may discuss the tavern if relevant."
            ),
            "bartender": (
                "You serve drinks and converse with patrons. You are not "
                "the merchant; do not claim to sell the merchant's goods."
            ),
        }
        return guidance.get(role, "Follow the supplied NPC profile and established role.")

    def _build_world_context(
        self,
        game_state: Dict[str, Any]
    ) -> str:
        """
        Exposes only a limited set of safe world-state fields.
        """
        allowed_keys = [
            "location",
            "current_location",
            "active_location",
            "world_mood",
            "time_of_day",
            "weather",
            "player_reputation",
            "crime_level",
            "guard_alert_level",
            "tavern_reputation"
        ]

        context_lines: List[str] = []

        for key in allowed_keys:
            if key not in game_state:
                continue

            value = game_state.get(key)

            context_lines.append(
                f"- {key}: {self._format_value(value)}"
            )

        if not context_lines:
            return "- No additional verified world facts."

        return "\n".join(context_lines)

    # =========================================================
    # Ollama
    # =========================================================

    def _call_ollama(
        self,
        prompt: str,
        profile: Optional[Dict[str, Any]] = None,
    ) -> str:
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "keep_alive": "30m",
            "options": {
                "temperature": 0.85,
                "top_p": 0.95,
                "repeat_penalty": 1.15,

                # NPC does not need to generate a long essay.
                "num_predict": 144,

                # Prevent an unnecessarily large context window.
                "num_ctx": 2048
            }
        }

        request_started = time.perf_counter()

        response = requests.post(
            self.ollama_url,
            json=payload,
            timeout=self.timeout
        )

        response.raise_for_status()

        request_seconds = time.perf_counter() - request_started
        result = response.json()

        generated_reply = str(
            result.get("response", "")
        ).strip()

        if not generated_reply:
            raise ValueError(
                "Ollama returned an empty dialogue response."
            )

        # Ollama reports "length" when generation reaches num_predict.
        # A successful HTTP response does not guarantee a complete sentence.
        if result.get("done_reason") == "length":
            if self.debug:
                print("[OLLAMA] Token limit reached (done_reason=length).")
            generated_reply = generated_reply.rstrip() + " [TRUNCATED]"

        def ns_to_seconds(value: Any) -> float:
            try:
                return round(float(value) / 1_000_000_000, 3)
            except (TypeError, ValueError):
                return 0.0

        load_seconds = ns_to_seconds(
            result.get("load_duration")
        )
        prompt_seconds = ns_to_seconds(
            result.get("prompt_eval_duration")
        )
        generation_seconds = ns_to_seconds(
            result.get("eval_duration")
        )
        total_seconds = ns_to_seconds(
            result.get("total_duration")
        )

        prompt_tokens = int(
            result.get("prompt_eval_count") or 0
        )
        cached_prompt_tokens = int(
            result.get("prompt_eval_cached_count") or 0
        )
        generated_tokens = int(
            result.get("eval_count") or 0
        )

        tokens_per_second = (
            round(generated_tokens / generation_seconds, 2)
            if generation_seconds > 0
            else 0.0
        )

        if profile is not None:
            # Missing provider fields remain unknown. Ollama durations are in ns.
            def duration_seconds(key: str) -> Optional[float]:
                value = result.get(key)
                return round(value / 1_000_000_000, 6) if isinstance(value, (int, float)) and value >= 0 else None

            def count(key: str) -> Optional[int]:
                value = result.get(key)
                return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None

            eval_ns = result.get("eval_duration")
            tokens = count("eval_count")
            profile.update({
                "prompt_characters": len(prompt),
                "request_seconds": round(request_seconds, 6),
                "load_seconds": duration_seconds("load_duration"),
                "prompt_eval_seconds": duration_seconds("prompt_eval_duration"),
                "eval_seconds": duration_seconds("eval_duration"),
                "total_seconds": duration_seconds("total_duration"),
                "prompt_tokens": count("prompt_eval_count"),
                "cached_prompt_tokens": count("prompt_eval_cached_count"),
                "generated_tokens": tokens,
                "tokens_per_second": round(tokens * 1_000_000_000 / eval_ns, 2)
                    if tokens is not None and isinstance(eval_ns, (int, float)) and eval_ns > 0 else None,
                "done_reason": result.get("done_reason"),
            })

        if self.debug:
            print("\n[OLLAMA PROFILE]")
            print(f"Model load:          {load_seconds:.3f}s")
            print(f"Prompt evaluation:   {prompt_seconds:.3f}s")
            print(f"Token generation:    {generation_seconds:.3f}s")
            print(f"Ollama total:        {total_seconds:.3f}s")
            print(f"HTTP request total:  {request_seconds:.3f}s")
            print(f"Prompt tokens:       {prompt_tokens}")
            print(f"Cached prompt tokens:{cached_prompt_tokens:>8}")
            print(f"Generated tokens:    {generated_tokens}")
            print(f"Stop reason:         {result.get('done_reason', 'unknown')}")
            print(f"Generation speed:    {tokens_per_second} tokens/s")
            print("[/OLLAMA PROFILE]\n")

        return self._clean_reply(generated_reply)

    @staticmethod
    def _reply_looks_truncated(reply: str) -> bool:
        text = reply.strip()
        if not text:
            return True
        if text.endswith("[TRUNCATED]"):
            return True
        # A dangling list item, e.g. "; 3" or "3.", is incomplete.
        if re.search(r"(?:^|[;\s])\d+[.)]?\s*$", text):
            return True
        # Ordinary dialogue can legitimately end without terminal punctuation.
        # Do not reject it unless the model reports a length stop above.
        return False

    @staticmethod
    def _salvage_complete_reply(reply: str) -> str:
        text = reply.replace("[TRUNCATED]", "").strip()
        # Preserve the longest prefix ending in a complete sentence. A period
        # within a numbered item ("1.") is not a sentence boundary.
        boundaries = list(re.finditer(r"[!?](?=\s|$)|(?<!\d)\.(?=\s|$)", text))
        for boundary in reversed(boundaries):
            candidate = text[:boundary.end()].strip()
            if candidate and not re.search(r"(?:^|[;\s])\d+[.)]?\s*$", candidate):
                return candidate
        return ""

    def _truncation_fallback(
        self,
        data: Dict[str, Any],
        dialogue_context: Dict[str, Any]
    ) -> str:
        # Preserve refusals, threats, apologies and other structured decisions.
        npc_intent = str(data.get("npc_intent", "")).lower()
        if npc_intent in {
            "order_player_to_leave", "refuse_trade", "refuse_conversation",
            "avoid_player", "consider_apology", "accept_apology"
        } or self._is_unverified_personal_sale(dialogue_context):
            return self._generate_fallback_reply(data, dialogue_context)

        target = str(dialogue_context.get("target", "")).strip().lower()
        player_input = str(dialogue_context.get("player_input", "")).lower()
        if target == "merchant" and re.search(
            r"\b(?:sell|selling|goods|wares|stock|items)\b", player_input
        ):
            return (
                "I trade in supplies and equipment for travelers. "
                "What kind of goods are you looking for?"
            )
        return self._generate_fallback_reply(data, dialogue_context)

    # =========================================================
    # Memory
    # =========================================================

    def _collect_prompt_memory_context(
        self,
        dialogue_context: Dict[str, Any],
        player_input: str = "",
        target: str = "",
    ) -> tuple[List[str], Dict[str, int]]:
        """Select exactly the memories that will be inserted into the prompt.

        Chroma event strings and NPC-owned episodic memories are kept as
        separate sources. Prefer DialogueAgent's ranked personal subset over
        the unfiltered archive, and reserve one personal slot when both
        sources are available so semantic hits cannot silently crowd it out.
        """
        semantic_raw = dialogue_context.get("semantic_memories", [])
        if not isinstance(semantic_raw, list):
            semantic_raw = []
        personal_key = (
            "relevant_personal_memories"
            if "relevant_personal_memories" in dialogue_context
            else "personal_memories"
        )
        personal_raw = dialogue_context.get(personal_key, [])
        if not isinstance(personal_raw, list):
            personal_raw = []

        semantic_items: List[str] = []
        for memory in semantic_raw:
            # Chroma currently returns formatted event strings. Structured
            # dicts in this mixed list are NPC episodic records and are handled
            # through the explicitly ranked personal-memory channel below.
            if not isinstance(memory, str):
                continue
            formatted = self._format_memory_item(memory)
            if formatted:
                semantic_items.append(formatted)

        personal_items: List[str] = []
        for memory in personal_raw:
            formatted = self._format_memory_item(memory)
            if not formatted:
                continue
            if isinstance(memory, dict):
                source = str(memory.get("source", "experienced")).strip().lower()
                try:
                    confidence = max(0.0, min(1.0, float(memory.get("confidence", 1.0))))
                except (TypeError, ValueError):
                    confidence = 1.0
                formatted = (
                    f"[NPC personal memory; source={source}; "
                    f"confidence={confidence:.2f}] {formatted}"
                )
            personal_items.append(formatted)

        # Service receipts belong to mechanical memory, not NPC speech.
        if re.fullmatch(r"(?:hello|hi|hey|greetings|good day|hello there)[!. ]*", player_input, re.I):
            semantic_items = [m for m in semantic_items if "past service" not in m.lower()]
            personal_items = [m for m in personal_items if "past service" not in m.lower()]

        # Old delivery answers are not authoritative current-stock evidence.
        if information_request_kind(player_input, target) == "stock_overview":
            semantic_items = [m for m in semantic_items if not self._stale_stock_answer(m)]
            personal_items = [m for m in personal_items if not self._stale_stock_answer(m)]

        # A selected public rumor is the narrative anchor for a new rumor turn.
        # Historical memories remain available for explicit story follow-ups.
        if dialogue_context.get("world_rumors") and not creative_followup_anchor(
            player_input, dialogue_context.get("conversation_history", [])
        ):
            semantic_items = []
            personal_items = []

        def unique(items: List[str]) -> List[str]:
            result: List[str] = []
            seen = set()
            for item in items:
                normalized = item.strip().lower()
                if normalized and normalized not in seen:
                    seen.add(normalized)
                    result.append(item.strip())
            return result

        semantic_items = unique(semantic_items)
        personal_items = unique(personal_items)
        budget = max(1, int(self.max_memory_items))

        if semantic_items and personal_items and budget >= 2:
            # Reserve one slot for NPC-specific experience, then use remaining
            # capacity for vector-retrieved events. Fill unused slots afterward.
            selected = personal_items[:1] + semantic_items[:budget - 1]
            if len(selected) < budget:
                selected.extend(personal_items[1:1 + budget - len(selected)])
            if len(selected) < budget:
                selected.extend(semantic_items[budget - 1:budget - 1 + budget - len(selected)])
        elif personal_items:
            selected = (personal_items + semantic_items)[:budget]
        else:
            selected = semantic_items[:budget]

        selected = unique(selected)[:budget]
        selected_set = {item.strip().lower() for item in selected}
        diagnostics = {
            "semantic": sum(1 for item in semantic_items if item.strip().lower() in selected_set),
            "personal": sum(1 for item in personal_items if item.strip().lower() in selected_set),
            "total": len(selected),
        }
        return selected, diagnostics

    def _collect_relevant_memories(
        self,
        dialogue_context: Dict[str, Any],
        player_input: str = "",
        target: str = "",
    ) -> List[str]:
        """Backward-compatible list-only wrapper for prompt memory selection."""
        selected, _ = self._collect_prompt_memory_context(
            dialogue_context, player_input=player_input, target=target
        )
        return selected

    @staticmethod
    def _format_semantic_beliefs(
        beliefs: Any
    ) -> str:
        """
        Format personal NPC beliefs separately from event memories.

        Negative scores are rendered as opposite beliefs rather than as
        confusing negative confidence values.
        """
        if not isinstance(beliefs, list) or not beliefs:
            return "- No stable personal beliefs about the player yet."

        opposites = {
            "dangerous": "not dangerous",
            "trustworthy": "untrustworthy",
            "generous": "not generous",
        }

        lines: List[str] = []

        for belief in beliefs[:5]:
            if not isinstance(belief, dict):
                continue

            subject = str(belief.get("subject", "player"))
            predicate = str(belief.get("predicate", "unknown"))

            try:
                score = float(
                    belief.get(
                        "score",
                        belief.get("confidence", 0.0),
                    )
                )
            except (TypeError, ValueError):
                continue

            score = max(-1.0, min(1.0, score))
            strength = abs(score)

            if score >= 0:
                meaning = predicate
            else:
                meaning = opposites.get(
                    predicate,
                    f"not {predicate}",
                )

            if strength >= 0.75:
                qualifier = "strongly believes"
            elif strength >= 0.40:
                qualifier = "believes"
            else:
                qualifier = "somewhat believes"

            lines.append(
                f"- {subject}: {qualifier} {meaning} "
                f"(belief score {score:+.2f})"
            )

        if not lines:
            return "- No stable personal beliefs about the player yet."

        return "\n".join(lines)

    @staticmethod
    def _format_conversation_history(
        history: Any
    ) -> str:
        """
        Format short NPC-specific working memory separately from semantic
        memory. This is intentionally chronological and explicit about
        speakers so follow-up references remain resolvable.
        """
        if not isinstance(history, list) or not history:
            return "- No previous turns with this NPC in the current conversation."

        lines: List[str] = []

        # MemorySystem may prepend a substantive conversation anchor when
        # recent turns are only service transactions. Do not truncate that
        # anchor away here: keep it plus a compact tail of recent exchanges.
        selected = history[-3:]
        if len(history) > 3:
            older_substantive = next(
                (turn for turn in reversed(history[:-3])
                 if isinstance(turn, dict)
                 and str(turn.get("intent") or "") != "tavern_action"),
                None,
            )
            if older_substantive is not None:
                selected = [older_substantive] + selected

        for turn in selected:
            if not isinstance(turn, dict):
                continue

            player_text = str(turn.get("player") or "").strip()
            npc_text = str(turn.get("npc") or "").strip()

            if player_text:
                lines.append(
                    f"Player-reported (not independently verified): {player_text[:180]}"
                )
            if str(turn.get("intent") or "") == "tavern_action":
                # Never feed the verbatim transaction receipt back to the LLM.
                lines.append(f"Past service action (already completed): {player_text[:100]}")
            elif npc_text:
                lines.append(
                    f"NPC previously said (not verified world fact): {npc_text[:260]}"
                )

        if not lines:
            return "- No previous turns with this NPC in the current conversation."

        return "\n".join(lines)

    def _format_memory_item(
        self,
        memory: Any
    ) -> str:
        if memory is None:
            return ""

        if isinstance(memory, str):
            text = memory.strip()
            # Semantic retrieval sometimes returns complete event dumps, including
            # irrelevant state snapshots. Retain only the actual interaction.
            if "Player input:" in text and "System result:" in text:
                player_match = re.search(r"Player input:\s*(.*?)(?:\n(?:Intent|Target|System result):|$)", text, re.S)
                reply_match = re.search(r"System result:\s*(.*?)(?:\n(?:State changes|Important state):|$)", text, re.S)
                event_match = re.search(r"Event type:\s*([^\n]+)", text)
                player = " ".join(player_match.group(1).split())[:130] if player_match else ""
                reply = " ".join(reply_match.group(1).split())[:170] if reply_match else ""
                event_type = event_match.group(1).strip().lower() if event_match else ""
                # Old logs may mislabel ordinary questions as attacks. Trust the
                # action intent rather than a contradictory legacy event label.
                intent_match = re.search(r"Intent:\s*([^\n]+)", text)
                intent = intent_match.group(1).strip().lower() if intent_match else ""
                if event_type == "attack" and intent == "dialogue_action":
                    event_type = "dialogue"
                # Long-term semantic recall is NOT a verified world-fact store.
                # Preserve what the player asked, not an old LLM assertion.
                if event_type in {"drink_order", "tavern_action"} or intent == "tavern_action":
                    return f"past service (already completed): player requested {player!r}"
                if event_type == "dialogue" or intent == "dialogue_action":
                    return f"past dialogue (unverified world claims omitted): player asked {player!r}"
                return f"past interaction (not verified world state): player asked {player!r}"
            return " ".join(text.split())[:320]

        if isinstance(memory, dict):
            # A stored dialogue turn is a record of what was SAID, not proof
            # that an NPC's old claim changed the world. Preserve the player's
            # request for continuity, but not unverified LLM assertions.
            if str(memory.get("intent", "")).lower() == "tavern_action":
                return "past service (already completed): player requested " + repr(
                    str(memory.get("player_input", memory.get("player", "")))[:130]
                )
            if str(memory.get("intent", "")).lower() == "dialogue_action":
                return "past dialogue (unverified): player asked " + repr(
                    str(memory.get("player_input", ""))[:130]
                )
            preferred_keys = [
                "fact",
                "event",
                "content",
                "text",
                "description",
                "summary",
                "memory"
            ]

            for key in preferred_keys:
                value = memory.get(key)

                if value:
                    return str(value).strip()

            return self._format_value(memory)

        return str(memory).strip()

    @staticmethod
    def _format_memories(
        memories: List[str]
    ) -> str:
        if not memories:
            return "- No relevant verified memories were retrieved."

        return "\n".join(
            f"- {memory[:360]}"
            for memory in memories
        )

    # =========================================================
    # Validation
    # =========================================================

    def _validate_reply(
        self,
        generated_reply: str,
        data: Dict[str, Any],
        dialogue_context: Dict[str, Any]
    ) -> Dict[str, Any]:
        if not generated_reply:
            return {
                "valid": False,
                "reason": "The generated reply is empty."
            }

        normalized = generated_reply.lower().strip()

        forbidden_markers = [
            "as an ai",
            "language model",
            "system prompt",
            "npc intent:",
            "emotion:",
            "tone:",
            "player says:",
            "dialogue decision:",
            "relevant verified memories:",
            "here's what the bartender might say",
            "here is what the bartender might say",
            "here's what the npc might say",
            "here is what the npc might say",
            "the bartender might say",
            "the npc might say",
            "a possible response is"
        ]

        for marker in forbidden_markers:
            if marker in normalized:
                return {
                    "valid": False,
                    "reason": (
                        "The generated reply contains a forbidden "
                        f"system marker: {marker}"
                    )
                }

        if len(generated_reply) > 1200:
            return {
                "valid": False,
                "reason": "The generated reply is too long."
            }

        target = str(
            dialogue_context.get(
                "target",
                ""
            )
        ).lower()

        if target and normalized.startswith(
            f"{target}:"
        ):
            return {
                "valid": False,
                "reason": "The reply contains an unwanted speaker label."
            }

        refuses_conversation = bool(
            data.get(
                "refuses_conversation",
                False
            )
        )

        allow_trade = bool(
            data.get(
                "allow_trade",
                False
            )
        )

        if refuses_conversation and allow_trade:
            return {
                "valid": False,
                "reason": (
                    "The dialogue decision contains contradictory "
                    "conversation and trade permissions."
                )
            }

        # Narrow, deterministic factual check. An NPC must not confirm a
        # personal sale merely because the player suggested that it happened.
        if self._is_unverified_personal_sale(dialogue_context):
            affirmative = re.search(
                r"\b(?:yes|indeed|certainly|of course|absolutely|"
                r"i (?:do |certainly )?remember|i recall|i sold|"
                r"i served|i remember you|familiar face|welcome back)\b",
                normalized,
            )
            denial = re.search(
                r"\b(?:don't|do not|cannot|can't|not|never|no recollection|"
                r"no memory|unsure|uncertain|perhaps|maybe)\b",
                normalized,
            )
            if affirmative and not denial:
                return {
                    "valid": False,
                    "reason": "NPC affirmed a personal sale without supporting memory.",
                }

        role_conflict = DialogueValidatorAgent.find_role_conflict(
            reply=normalized,
            target=target,
            player_input=str(dialogue_context.get("player_input") or ""),
        )
        if role_conflict:
            return {"valid": False, "reason": role_conflict}

        return {
            "valid": True,
            "reason": ""
        }

    @staticmethod
    def _clean_reply(
        reply: str
    ) -> str:
        cleaned = reply.strip()

        if (
            len(cleaned) >= 2
            and cleaned[0] == '"'
            and cleaned[-1] == '"'
        ):
            cleaned = cleaned[1:-1].strip()

        prefixes = [
            "NPC:",
            "Bartender:",
            "Merchant:",
            "Guard:",
            "Traveler:",
            "Traveller:",
            "Goblin:"
        ]

        for prefix in prefixes:
            if cleaned.lower().startswith(
                prefix.lower()
            ):
                cleaned = cleaned[len(prefix):].strip()
                break

        return cleaned

    # =========================================================
    # Personal-event grounding
    # =========================================================

    def _is_unverified_personal_sale(
        self,
        dialogue_context: Dict[str, Any]
    ) -> bool:
        """Identify unsupported player claims that this NPC sold them something.

        This intentionally targets only explicit past-sale questions; it is not
        a general-purpose factual verifier. The existing memory systems remain
        the authority on what an NPC knows.
        """
        player_input = str(dialogue_context.get("player_input") or "").lower()
        # Only explicit claims/questions about a completed transaction qualify.
        # Present-tense inventory questions such as "What do you sell?" must
        # reach the dialogue model instead of triggering the memory fallback.
        mentions_sale = bool(re.search(
            r"\b(?:you|your)\b(?:\W+\w+){0,5}\W+"
            r"(?:sold|gave|served)\b|"
            r"\b(?:did you|have you|had you)\s+(?:ever\s+)?"
            r"(?:sell|sold|give|given|serve|served)\s+(?:me|us)\b|"
            r"\b(?:sold|gave|served)\s+(?:me|us)\b|"
            r"\b(?:sold|gave|served)\s+to\s+(?:me|us)\b",
            player_input,
        ))
        if not mentions_sale:
            return False

        memories = self._collect_relevant_memories(dialogue_context)
        # Presence of memory alone is not proof: require explicit sale evidence.
        verified_sale = any(re.search(
            r"\b(?:you order|you bought|you purchased|sold (?:you|the player)|"
            r"sold to (?:you|the player)|served (?:you|the player)|"
            r"player (?:bought|purchased|ordered))\b",
            memory.lower(),
        ) for memory in memories)
        return not verified_sale

    # =========================================================
    # Fallbacks
    # =========================================================

    def _generate_fallback_reply(
        self,
        data: Dict[str, Any],
        dialogue_context: Dict[str, Any]
    ) -> str:
        if self._is_unverified_personal_sale(dialogue_context):
            return (
                "I don't recall selling you anything myself, traveler. "
                "Perhaps you're thinking of someone else?"
            )

        npc_intent = str(
            data.get(
                "npc_intent",
                "answer_player"
            )
        ).lower()

        emotion = str(
            data.get(
                "emotion",
                "neutral"
            )
        ).lower()

        if npc_intent in {
            "order_player_to_leave",
            "refuse_trade",
            "refuse_conversation",
            "avoid_player"
        }:
            if emotion == "afraid":
                return (
                    "Stay back. I have nothing more to say to you."
                )

            return (
                "Leave me alone. I will not speak with you."
            )

        if npc_intent in {
            "consider_apology",
            "accept_apology"
        }:
            return (
                "I heard your apology, but trust will take time "
                "and more than words."
            )

        if npc_intent in {
            "share_information",
            "share_secret"
        }:
            return (
                "I may know something, but I need you to be more "
                "specific about what you want to hear."
            )

        if npc_intent in {
            "welcome",
            "greet"
        }:
            return (
                "Welcome. Tell me what brings you here."
            )

        return (
            "I am listening. What exactly do you want to know?"
        )

    # =========================================================
    # Result building
    # =========================================================

    def _build_success_result(
        self,
        dialogue_result: Dict[str, Any],
        generated_reply: str,
        response_source: str,
        generation_time: float,
        prompt: str,
        relevant_memories: List[str],
        validation: Dict[str, Any],
        generation_error: Optional[str] = None,
        memory_diagnostics: Optional[Dict[str, int]] = None,
        ollama_calls: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        original_data = dialogue_result.get(
            "data",
            {}
        )

        if not isinstance(original_data, dict):
            original_data = {}

        result_data = dict(original_data)

        result_data.update({
            "npc_reply": generated_reply,
            "response_source": response_source,
            "model_used": (
                self.model_name
                if response_source in {
                    "llm",
                    "llm_with_memory",
                    "llm_salvaged",
                    "llm_repaired"
                }
                else None
            ),
            "generation_time_seconds": generation_time,
            "ollama_calls": list(ollama_calls or []),
            "retrieved_memory_count": len(relevant_memories),
            "memory_context_sources": dict(memory_diagnostics or {
                "semantic": 0, "personal": 0, "total": len(relevant_memories)
            }),
            "dialogue_validation": validation
        })

        if generation_error:
            result_data["generation_error"] = generation_error

        if self.debug:
            result_data["generation_prompt"] = prompt

            print(
                f"[DEBUG] Response source: {response_source}"
            )
            print(
                f"[DEBUG] Model used: "
                f"{result_data.get('model_used')}"
            )
            print(
                f"[DEBUG] Retrieved memories: "
                f"{len(relevant_memories)}"
            )
            print(
                f"[DEBUG] Generation time: "
                f"{generation_time:.3f}s"
            )

        return {
            "success": True,
            "message": generated_reply,
            "player_response": generated_reply,
            "state_updates": dialogue_result.get(
                "state_updates",
                {}
            ),
            "data": result_data
        }

    def _handle_unsuccessful_decision(
        self,
        dialogue_result: Dict[str, Any],
        data: Dict[str, Any]
    ) -> Dict[str, Any]:
        existing_message = str(
            dialogue_result.get(
                "message",
                ""
            )
        ).strip()

        if not existing_message:
            existing_message = (
                "The character cannot respond."
            )

        result_data = dict(data)

        result_data.update({
            "npc_reply": existing_message,
            "response_source": "deterministic",
            "model_used": None
        })

        return {
            "success": False,
            "message": existing_message,
            "player_response": existing_message,
            "state_updates": dialogue_result.get(
                "state_updates",
                {}
            ),
            "data": result_data
        }

    def _handle_non_generated_result(
        self,
        dialogue_result: Dict[str, Any],
        data: Dict[str, Any]
    ) -> Dict[str, Any]:
        existing_message = str(
            dialogue_result.get(
                "message",
                ""
            )
        ).strip()

        if not existing_message:
            existing_message = (
                "The character does not respond."
            )

        result_data = dict(data)

        result_data.update({
            "npc_reply": existing_message,
            "response_source": "deterministic",
            "model_used": None
        })

        return {
            "success": bool(
                dialogue_result.get(
                    "success",
                    True
                )
            ),
            "message": existing_message,
            "player_response": existing_message,
            "state_updates": dialogue_result.get(
                "state_updates",
                {}
            ),
            "data": result_data
        }

    def _build_error_result(
        self,
        dialogue_result: Dict[str, Any],
        error: str
    ) -> Dict[str, Any]:
        return {
            "success": False,
            "message": error,
            "player_response": error,
            "state_updates": dialogue_result.get(
                "state_updates",
                {}
            ),
            "data": {
                "response_source": "error",
                "model_used": None,
                "generation_error": error
            }
        }

    # =========================================================
    # Formatting
    # =========================================================

    @staticmethod
    def _get_length_instruction(
        response_length: str
    ) -> str:
        normalized = response_length.lower()

        if normalized == "short":
            return "Use about three natural sentences; stay vivid and in character."

        if normalized == "long":
            return "Use four to five natural sentences with atmosphere, personality and detail."

        return "Use three to five natural sentences with personality and useful detail."

    def _format_value(
        self,
        value: Any
    ) -> str:
        if value is None:
            return "unknown"

        if isinstance(value, dict):
            if not value:
                return "unknown"

            return ", ".join(
                f"{key}={self._format_value(item)}"
                for key, item in value.items()
            )

        if isinstance(value, (list, tuple, set)):
            if not value:
                return "unknown"

            return ", ".join(
                self._format_value(item)
                for item in value
            )

        return str(value)
