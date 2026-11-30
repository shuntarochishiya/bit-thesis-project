"""Controlled memory-on/off experiment with the project's real MemorySystem.

Run: python -m experiments.benchmark_memory --runs 10 --output experiments/results
Optional isolated Chroma track: append --semantic (requires langchain-chroma).
No game saves are modified. No LLM responses are generated or graded.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import re
import shutil
import statistics
import tempfile
import time
from pathlib import Path

from memory.memory_system import MemorySystem

PROBES = (
    ("working_bartender", "working", "bartender", "Tell me more", "moonlit bell", True),
    ("working_merchant", "working", "merchant", "Tell me more", "silver compass", True),
    ("prior_bartender", "prior", "bartender", "Do you remember the moonlit bell?", "moonlit bell", True),
    ("prior_merchant", "prior", "merchant", "Do you remember the silver compass?", "silver compass", True),
    ("npc_isolation", "prior", "merchant", "Do you remember the moonlit bell?", "moonlit bell", False),
    ("irrelevant_recall", "prior", "bartender", "Do you remember the crimson orchard?", "crimson orchard", False),
)
CSV_FIELDS = ("run", "mode", "probe", "latency_ms", "expected_present", "observed_present", "correct")


def populate_fixture(path: Path) -> MemorySystem:
    memory = MemorySystem(memory_path=str(path))
    empty = {"gold": 50, "location": "prototype_hub"}
    def event(target: str, question: str, answer: str, intent: str = "dialogue_action"):
        memory.add_event(question, intent, target, answer, empty, empty)
    event("bartender", "What happened to the moonlit bell?", "The moonlit bell rang beneath the eastern bridge.")
    event("merchant", "Where is the silver compass?", "I sold the silver compass near the western gate.")
    event("", "We moved to a new scene.", "Location synchronized.", "scene_transition")
    event("bartender", "Can we continue the moonlit bell story?", "Yes, the moonlit bell is still missing.")
    event("merchant", "Could we discuss the silver compass?", "The silver compass belongs to the mapmaker.")
    return memory


def retrieve(memory: MemorySystem, kind: str, target: str, query: str, enabled: bool) -> list[dict]:
    if not enabled:
        return []
    if kind == "working":
        return memory.retrieve_dialogue_history(target, limit=3)
    if kind == "prior":
        return memory.retrieve_prior_session_dialogue(target, query, limit=3)
    raise ValueError(f"Unknown retrieval kind: {kind}")


def _contains(rows: list[dict], marker: str) -> bool:
    return any(marker in (row.get("npc", "") + " " + row.get("player", "")).lower() for row in rows)


def memory_trials(runs: int, warmups: int) -> list[dict]:
    if runs < 1 or warmups < 0:
        raise ValueError("runs must be >= 1 and warmups >= 0")
    rows = []
    with tempfile.TemporaryDirectory(prefix="thesis_memory_benchmark_") as directory:
        path = Path(directory) / "memory.json"
        populate_fixture(path)
        # Reload from disk: memory is tested after a simulated backend restart.
        memory = MemorySystem(memory_path=str(path))
        for rep in range(-warmups, runs):
            # Alternate mode order to reduce order-related bias.
            modes = ("with_memory", "without_memory") if rep % 2 == 0 else ("without_memory", "with_memory")
            for mode in modes:
                for name, kind, target, query, marker, expected in PROBES:
                    start = time.perf_counter()
                    result = retrieve(memory, kind, target, query, mode == "with_memory")
                    elapsed = (time.perf_counter() - start) * 1000
                    observed = _contains(result, marker)
                    # Without memory the baseline has no evidence. On positive
                    # cases that is a miss, not a successful invented answer.
                    correct = observed == expected
                    if rep >= 0:
                        rows.append({"run": rep + 1, "mode": mode, "probe": name,
                                     "latency_ms": elapsed, "expected_present": expected,
                                     "observed_present": observed, "correct": correct})
    return rows


def summarize(rows: list[dict]) -> dict:
    summary = {}
    for mode in ("without_memory", "with_memory"):
        subset = [row for row in rows if row["mode"] == mode]
        lat = sorted(row["latency_ms"] for row in subset)
        if not lat:
            raise ValueError("No trials for mode " + mode)
        summary[mode] = {
            "trials": len(subset),
            "accuracy": sum(row["correct"] for row in subset) / len(subset),
            "positive_recall": sum(row["observed_present"] for row in subset if row["expected_present"]) /
                               sum(row["expected_present"] for row in subset),
            "false_positive_count": sum(row["observed_present"] for row in subset if not row["expected_present"]),
            "mean_latency_ms": statistics.mean(lat),
            "median_latency_ms": statistics.median(lat),
            "p95_latency_ms": lat[max(0, math.ceil(.95 * len(lat)) - 1)],
        }
    return summary


class LocalHashEmbeddings:
    """Deterministic lexical embedding solely for local Chroma wiring tests.

    Does NOT represent Ollama/Qwen embedding quality or genuine semantic recall.
    """
    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * 256
        for word in re.findall(r"[a-z]+", text.lower()):
            index = int.from_bytes(hashlib.sha256(word.encode()).digest()[:4], "big") % 256
            vector[index] += 1.0
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


def close_semantic_memory(memory) -> None:
    """Release the isolated Chroma client before deleting its Windows temp DB.

    Newer Chroma clients expose close(). Older versions require stopping the
    underlying System. The latter is safe here because this benchmark creates
    a unique temporary persist directory that is not shared with the game.
    """
    if memory is None:
        return

    vector_store = getattr(memory, "vector_store", None)
    client = getattr(vector_store, "_client", None)
    closed = False

    close = getattr(client, "close", None)
    if callable(close):
        try:
            close()
            closed = True
        except Exception:
            # Fall through to the compatibility path for older/mixed builds.
            pass

    if not closed:
        system = getattr(client, "_system", None)
        stop = getattr(system, "stop", None)
        if callable(stop):
            try:
                stop()
            except Exception:
                # Still drop wrapper references and let directory cleanup retry.
                pass

    # LangChain's wrapper may retain both the client and collection handles.
    # Drop them explicitly before asking Windows to remove SQLite/HNSW files.
    if vector_store is not None:
        # `_collection` is a property, not a stored field. Accessing it after
        # collection teardown can raise ValueError (not AttributeError), so
        # never probe it with hasattr/getattr during cleanup.
        for attribute in ("_chroma_collection", "_client"):
            if hasattr(vector_store, attribute):
                try:
                    setattr(vector_store, attribute, None)
                except Exception:
                    pass
    try:
        memory.vector_store = None
    except Exception:
        pass

    del client, vector_store
    gc.collect()


def _remove_temp_directory(path: Path, attempts: int = 40, delay_seconds: float = 0.05) -> None:
    """Remove a Chroma temp directory, retrying transient Windows file locks."""
    last_error = None
    for _ in range(max(1, attempts)):
        try:
            shutil.rmtree(path)
            return
        except FileNotFoundError:
            return
        except PermissionError as exc:
            last_error = exc
            gc.collect()
            time.sleep(delay_seconds)
    raise PermissionError(
        f"Could not remove temporary Chroma directory after releasing its client: {path}"
    ) from last_error


def semantic_smoke() -> dict:
    """Isolated real Chroma indexing/retrieval test; no Ollama/network or live DB."""
    try:
        from memory.semantic_memory import SemanticMemorySystem
    except ImportError as exc:
        raise RuntimeError("--semantic needs project's Chroma/LangChain dependencies") from exc

    directory = Path(tempfile.mkdtemp(prefix="thesis_chroma_benchmark_"))
    memory = None
    stats = None
    try:
        memory = SemanticMemorySystem(LocalHashEmbeddings(), persist_directory=str(directory / "chroma"),
                                      collection_name="memory_benchmark")
        events = [
            {"event_id": "probe_bartender_bell", "timestamp": "2026-01-01", "player_input": "Tell me the moonlit bell rumor", "system_result": "The moonlit bell rings under the eastern bridge.", "intent": "dialogue_action", "target": "bartender", "state_changes": {}, "important_state": {}},
            {"event_id": "probe_merchant_compass", "timestamp": "2026-01-01", "player_input": "Tell me about the silver compass", "system_result": "The silver compass was sold at the western gate.", "intent": "dialogue_action", "target": "merchant", "state_changes": {}, "important_state": {}},
        ]
        for item in events:
            memory.add_event(item)
        started = time.perf_counter()
        retrieved = memory.retrieve_relevant_events("moonlit bell", k=2, npc_id="bartender")
        milliseconds = (time.perf_counter() - started) * 1000
        combined = "\n".join(retrieved).lower()
        stats = {"mode": "isolated_chroma_lexical_smoke", "retrieval_ms": milliseconds,
                 "bartender_memory_found": "moonlit bell" in combined,
                 "merchant_memory_leaked": "silver compass" in combined,
                 "embedding": "deterministic token hash, NOT Ollama", "live_game_data_used": False}
    finally:
        close_semantic_memory(memory)
        memory = None
        gc.collect()
        _remove_temp_directory(directory)

    stats["temporary_directory_removed"] = not directory.exists()
    return stats


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--output", type=Path, default=Path("experiments/results"))
    parser.add_argument("--semantic", action="store_true", help="Run optional isolated Chroma smoke test")
    args = parser.parse_args(argv)
    rows = memory_trials(args.runs, args.warmups)
    aggregate = {"experiment": "deterministic_episodic_retrieval_ablation", "summary": summarize(rows),
                 "limitations": ["No Qwen generation", "Not a semantic quality metric", "Uses synthetic fixture, not live gameplay"]}
    if args.semantic:
        aggregate["semantic_smoke"] = semantic_smoke()
    args.output.mkdir(parents=True, exist_ok=True)
    csv_path = args.output / "memory_trials.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "memory_summary.json").write_text(json.dumps(aggregate, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(aggregate, indent=2, ensure_ascii=False))
    print(f"Saved: {csv_path} and {args.output / 'memory_summary.json'}")


if __name__ == "__main__":
    main()
