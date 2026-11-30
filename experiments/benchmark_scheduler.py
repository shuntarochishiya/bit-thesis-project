"""Compare sequential DAG execution with the project's event-driven scheduler.

Usage from the Thesis project root:
    python -m experiments.benchmark_scheduler --runs 10 --warmups 2 --output experiments/results

All tasks are *synthetic*: they sleep for prescribed durations. No Ollama,
Chroma, Unity, network calls, or game state are accessed. Results therefore
measure scheduler mechanics, NOT real NPC latency or end-to-end throughput.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import Any

from engine.dag_scheduler import DAGScheduler


# Deliberately include a short branch downstream of one root, and a slower
# independent root. Event-driven execution can advance that short branch
# without waiting at the first whole-level barrier.
SCENARIOS: dict[str, list[dict[str, Any]]] = {
    "npc_dialogue": [
        {"task_id": "check_target", "depends_on": [], "agent": "precondition", "duration": .025, "parallel_safe": True},
        {"task_id": "retrieve_memory", "depends_on": [], "agent": "semantic_memory", "duration": .120, "parallel_safe": True, "resources": {"vector_store": 1}},
        {"task_id": "inspect_context", "depends_on": ["check_target"], "agent": "dialogue", "duration": .060, "parallel_safe": True},
        {"task_id": "evaluate", "depends_on": ["inspect_context", "retrieve_memory"], "agent": "consequence", "duration": .015, "parallel_safe": True},
        {"task_id": "generate_reply", "depends_on": ["evaluate"], "agent": "dialogue", "duration": .095, "parallel_safe": True, "resources": {"llm": 1}},
        {"task_id": "update_memory", "depends_on": ["generate_reply"], "agent": "memory", "duration": .045, "parallel_safe": False},
    ],
    "resource_contention": [
        {"task_id": "read_a", "depends_on": [], "agent": "memory", "duration": .055, "parallel_safe": True, "resources": {"vector_store": 1}},
        {"task_id": "read_b", "depends_on": [], "agent": "memory", "duration": .055, "parallel_safe": True, "resources": {"vector_store": 1}},
        {"task_id": "check_status", "depends_on": [], "agent": "precondition", "duration": .025, "parallel_safe": True},
        {"task_id": "evaluate", "depends_on": ["read_a", "read_b", "check_status"], "agent": "consequence", "duration": .012, "parallel_safe": True},
        {"task_id": "commit", "depends_on": ["evaluate"], "agent": "transaction", "duration": .020, "parallel_safe": False},
    ],
}
RESOURCE_LIMITS = {"vector_store": 1, "llm": 1}
FIELDS = ["scenario", "mode", "run", "elapsed_seconds", "task_count", "peak_in_flight",
          "dependency_violations", "resource_violations", "unsafe_overlap_violations", "complete"]


def make_plan(scenario: str, delay_scale: float = 1.0) -> list[dict[str, Any]]:
    if not math.isfinite(delay_scale) or delay_scale <= 0:
        raise ValueError("delay_scale must be positive and finite")
    return [{**task, "duration": task["duration"] * delay_scale,
             "resources": dict(task.get("resources", {})),
             "depends_on": list(task["depends_on"])}
            for task in SCENARIOS[scenario]]


def execute_trial(plan: list[dict[str, Any]], mode: str, workers: int = 4) -> dict[str, Any]:
    """Run one isolated trial, collecting real start/end times per task.

    A lock protects event records; it does not serialize the simulated work.
    End timestamps and start timestamps are taken inside the actual workers.
    """
    if mode not in {"sequential", "level_parallel", "event_driven"}:
        raise ValueError(f"Unknown mode: {mode}")
    scheduler = DAGScheduler()
    scheduler.validate_plan(plan)
    guard = threading.Lock()
    records: dict[str, dict[str, float]] = {}
    task_by_id = {t["task_id"]: t for t in plan}
    start = time.perf_counter()

    def run_task(task: dict[str, Any]) -> str:
        begin = time.perf_counter()
        with guard:
            records[task["task_id"]] = {"start": begin}
        time.sleep(task["duration"])
        end = time.perf_counter()
        with guard:
            records[task["task_id"]]["end"] = end
        return task["task_id"]

    if mode == "sequential":
        # A valid topological order from the exact same DAG, no concurrency.
        results = {}
        for level in scheduler.build_execution_levels(plan):
            for task in level:
                results[task["task_id"]] = run_task(task)
    elif mode == "level_parallel":
        # Tasks may run concurrently inside a level, but the next level waits
        # for every task in the current level (a level-wide synchronization barrier).
        results = {}
        for level in scheduler.build_execution_levels(plan):
            results.update(scheduler.execute_level(
                level, run_task, max_workers=workers,
                resource_limits=RESOURCE_LIMITS))
    else:
        # Event-driven execution releases each descendant as soon as its own
        # dependencies finish; unrelated branches do not impose a level barrier.
        results = scheduler.execute_event_driven(
            plan, run_task, max_workers=workers, resource_limits=RESOURCE_LIMITS)
    elapsed = time.perf_counter() - start

    # Verify correctness from actual timestamps, not from the scheduler's claims.
    tolerance = 0.00001
    dependency_violations = sum(
        records[task["task_id"]]["start"] + tolerance < records[dep]["end"]
        for task in plan for dep in task["depends_on"]
    )
    timeline = []
    for tid, r in records.items():
        timeline.extend([(r["start"], 1, tid), (r["end"], -1, tid)])
    timeline.sort(key=lambda e: (e[0], e[1]))  # process completion before start on ties
    active: set[str] = set()
    peak = 0
    resource_violations = 0
    unsafe_overlap_violations = 0
    for _, delta, tid in timeline:
        if delta == 1:
            active.add(tid)
            peak = max(peak, len(active))
            if any(not task_by_id[t]["parallel_safe"] for t in active) and len(active) > 1:
                unsafe_overlap_violations += 1
            for resource, limit in RESOURCE_LIMITS.items():
                used = sum(task_by_id[t].get("resources", {}).get(resource, 0) for t in active)
                if used > limit:
                    resource_violations += 1
        else:
            active.remove(tid)
    complete = (len(records) == len(plan) == len(results) and
                set(records) == set(results) == set(task_by_id))
    return {
        "elapsed_seconds": elapsed,
        "task_count": len(plan),
        "peak_in_flight": peak,
        "dependency_violations": dependency_violations,
        "resource_violations": resource_violations,
        "unsafe_overlap_violations": unsafe_overlap_violations,
        "complete": complete,
    }


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[float]] = {}
    for row in rows:
        grouped.setdefault((row["scenario"], row["mode"]), []).append(row["elapsed_seconds"])
    output = []
    for (scenario, mode), values in sorted(grouped.items()):
        ordered = sorted(values)
        p95_index = max(0, math.ceil(.95 * len(ordered)) - 1)
        output.append({"scenario": scenario, "mode": mode, "runs": len(values),
                       "mean_seconds": statistics.mean(values),
                       "median_seconds": statistics.median(values),
                       "p95_seconds": ordered[p95_index],
                       "stddev_seconds": statistics.stdev(values) if len(values) > 1 else 0.0})
    return output


def run_benchmark(runs: int, warmups: int, delay_scale: float, workers: int = 4,
                  scenarios: tuple[str, ...] | None = None) -> tuple[list[dict], dict]:
    if runs < 1 or warmups < 0 or workers < 1:
        raise ValueError("runs and workers must be >=1; warmups must be >=0")
    names = scenarios or tuple(SCENARIOS)
    rows: list[dict[str, Any]] = []
    # Rotate the three modes on every repetition to balance their position
    # and mitigate time-dependent bias across both warmups and measured runs.
    mode_order = ("sequential", "level_parallel", "event_driven")
    for scenario in names:
        plan = make_plan(scenario, delay_scale)
        for rep in range(-warmups, runs):
            offset = rep % len(mode_order)
            modes = mode_order[offset:] + mode_order[:offset]
            for mode in modes:
                observed = execute_trial(plan, mode, workers=workers)
                if not observed["complete"] or any(observed[key] for key in
                        ("dependency_violations", "resource_violations", "unsafe_overlap_violations")):
                    raise AssertionError(f"Invalid {scenario} / {mode} trial: {observed}")
                if rep >= 0:
                    rows.append({"scenario": scenario, "mode": mode, "run": rep + 1, **observed})
    aggregates = summarize(rows)
    by_scenario = {}
    for item in aggregates:
        by_scenario.setdefault(item["scenario"], {})[item["mode"]] = item
    comparisons = []
    for scenario, modes in by_scenario.items():
        sequential = modes["sequential"]["mean_seconds"]
        level_parallel = modes["level_parallel"]["mean_seconds"]
        event = modes["event_driven"]["mean_seconds"]
        comparisons.append({
            "scenario": scenario,
            "sequential_mean_seconds": sequential,
            "level_parallel_mean_seconds": level_parallel,
            "event_driven_mean_seconds": event,
            "level_parallel_speedup_vs_sequential": sequential / level_parallel,
            "event_driven_speedup_vs_sequential": sequential / event,
            "event_driven_speedup_vs_level_parallel": level_parallel / event,
            "level_parallel_improvement_percent_vs_sequential":
                100 * (sequential - level_parallel) / sequential,
            "event_driven_improvement_percent_vs_sequential":
                100 * (sequential - event) / sequential,
            "event_driven_improvement_percent_vs_level_parallel":
                100 * (level_parallel - event) / level_parallel,
            # Backward-compatible aliases: the original comparison was
            # sequential versus event-driven.
            "speedup_ratio": sequential / event,
            "improvement_percent": 100 * (sequential - event) / sequential,
        })
    report = {
        "metadata": {"experiment": "three_mode_synthetic_dag_scheduler_comparison",
                     "modes": ["sequential", "level_parallel", "event_driven"],
                     "python": sys.version.split()[0], "platform": platform.platform(),
                     "runs_per_mode": runs, "warmups_per_mode": warmups,
                     "delay_scale": delay_scale, "max_workers": workers,
                     "resource_limits": RESOURCE_LIMITS,
                     "clock": "time.perf_counter",
                     "limitations": "Synthetic sleep-based DAG; no Ollama, Chroma, Unity or game-state benchmark."},
        "summary": aggregates,
        "comparison": comparisons,
    }
    return rows, report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--delay-scale", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("experiments/results"))
    parser.add_argument("--scenario", action="append", choices=sorted(SCENARIOS))
    options = parser.parse_args(argv)
    rows, report = run_benchmark(options.runs, options.warmups, options.delay_scale,
                                 options.workers, tuple(options.scenario) if options.scenario else None)
    options.output.mkdir(parents=True, exist_ok=True)
    csv_path = options.output / "scheduler_trials.csv"
    json_path = options.output / "scheduler_summary.json"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for comparison in report["comparison"]:
        print(f"{comparison['scenario']}: "
              f"sequential={comparison['sequential_mean_seconds']:.4f}s "
              f"level_parallel={comparison['level_parallel_mean_seconds']:.4f}s "
              f"event_driven={comparison['event_driven_mean_seconds']:.4f}s "
              f"event_vs_level={comparison['event_driven_speedup_vs_level_parallel']:.2f}x")
    print(f"Saved {csv_path} and {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
