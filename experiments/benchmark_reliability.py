"""Reliability experiments for tool contracts, runtime validation, CAS and recovery.

Uses only deterministic local scenarios and temporary SQLite databases. It does
not connect to Unity, Ollama, Chroma, or production game saves.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable

from engine.tool_contracts import ToolContractRegistry
from engine.tool_runtime import PRECONDITION_SPEC, RuntimeToolSpec, ToolRuntime, ToolRuntimeError
from state.game_state_manager import GameStateManager
from state.sqlite_state_store import StateStoreConflictError


def _expect_raises(expected: type[BaseException], callback: Callable[[], Any]) -> str:
    try:
        callback()
    except expected as exc:
        return type(exc).__name__
    raise AssertionError(f"Expected {expected.__name__} was not raised")


def contract_accepts_valid_plan() -> dict[str, Any]:
    plan = [{"task_id": "check_target", "agent": "precondition",
             "check": "check_target_status", "depends_on": [],
             "fallback": "generic_fallback", "parallel_safe": True}]
    ToolContractRegistry().validate_plan(plan)
    return {"accepted_tasks": len(plan)}


def contract_rejects_unknown_agent() -> dict[str, Any]:
    plan = [{"task_id": "bad", "agent": "not_registered", "depends_on": []}]
    error = _expect_raises(ValueError, lambda: ToolContractRegistry().validate_plan(plan))
    return {"rejected": True, "exception": error}


def contract_rejects_invalid_operation() -> dict[str, Any]:
    plan = [{"task_id": "bad", "agent": "precondition",
             "check": "delete_everything", "depends_on": []}]
    error = _expect_raises(ValueError, lambda: ToolContractRegistry().validate_plan(plan))
    return {"rejected": True, "exception": error}


def runtime_rejects_missing_input() -> dict[str, Any]:
    inputs = {"intent": "dialogue_action", "target": "bartender", "game_state": {}}
    error = _expect_raises(ToolRuntimeError,
        lambda: ToolRuntime().call(PRECONDITION_SPEC, lambda **_: {}, inputs))
    return {"rejected": True, "exception": error}


def runtime_rejects_invalid_output() -> dict[str, Any]:
    inputs = {"intent": "dialogue_action", "target": "bartender",
              "game_state": {}, "player_input": "Hello"}
    error = _expect_raises(ToolRuntimeError, lambda: ToolRuntime().call(
        PRECONDITION_SPEC, lambda **_: {"success": True, "message": "ok"}, inputs))
    return {"rejected": True, "exception": error}


def runtime_does_not_retry_side_effect() -> dict[str, Any]:
    calls = {"count": 0}
    spec = RuntimeToolSpec(name="purchase", read_only=False, transient_retries=5)

    def purchase(**_: Any) -> dict[str, Any]:
        calls["count"] += 1
        raise ConnectionError("simulated lost response after purchase attempt")

    _expect_raises(ConnectionError, lambda: ToolRuntime().call(spec, purchase, {}))
    if calls["count"] != 1:
        raise AssertionError(f"Side effect was replayed {calls['count']} times")
    return {"calls": calls["count"], "replayed": False}


def cas_rejects_stale_update() -> dict[str, Any]:
    manager = GameStateManager()
    _, stale = manager.get_state_with_version()
    first = manager.update_state({"gold": 45}, expected_version=stale)
    second = manager.update_state({"gold": 40}, expected_version=stale)
    if not first or second or manager.get_state()["gold"] != 45 or manager.get_version() != 1:
        raise AssertionError("Stale CAS update changed committed state")
    return {"first_accepted": first, "stale_rejected": not second,
            "gold": manager.get_state()["gold"], "version": manager.get_version()}


def cas_concurrent_single_winner() -> dict[str, Any]:
    manager = GameStateManager()
    _, shared_version = manager.get_state_with_version()
    count = 8
    barrier = threading.Barrier(count)
    outcomes: list[bool] = []
    outcomes_lock = threading.Lock()

    def contender(index: int) -> None:
        barrier.wait(timeout=5)
        accepted = manager.update_state({"gold": 49 - index},
            source=f"reliability_contender_{index}", expected_version=shared_version)
        with outcomes_lock:
            outcomes.append(accepted)

    threads = [threading.Thread(target=contender, args=(i,)) for i in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    if any(thread.is_alive() for thread in threads):
        raise AssertionError("CAS contention workers did not finish")
    winners = sum(outcomes)
    if winners != 1 or manager.get_version() != 1 or len(manager.audit_log) != 1:
        raise AssertionError(f"Expected one CAS winner; got {winners}")
    return {"contenders": count, "winners": winners,
            "rejected": count - winners, "version": manager.get_version()}


def atomic_callback_failure_rolls_back() -> dict[str, Any]:
    manager = GameStateManager()
    before, version = manager.get_state(), manager.get_version()

    def broken(state: dict[str, Any]) -> dict[str, Any]:
        state["gold"] = 0
        raise RuntimeError("injected callback failure")

    _expect_raises(RuntimeError, lambda: manager.atomic_update(broken))
    if manager.get_state() != before or manager.get_version() != version or manager.audit_log:
        raise AssertionError("Failed callback leaked a partial state mutation")
    return {"state_restored": True, "version": version, "audit_entries": 0}


def persistence_failure_rolls_back() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="thesis_reliability_disk_") as directory:
        manager = GameStateManager(str(Path(directory) / "game.sqlite"))
        original_save = manager._store.save

        def fail_save(*args: Any, **kwargs: Any) -> None:
            raise OSError("injected disk write failure")

        manager._store.save = fail_save
        try:
            _expect_raises(OSError, lambda: manager.update_state({"gold": 12}))
        finally:
            manager._store.save = original_save
        if manager.get_state()["gold"] != 50 or manager.get_version() != 0 or manager.audit_log:
            raise AssertionError("State/version/audit were not restored after disk failure")
        return {"state_restored": True, "version": manager.get_version(),
                "audit_entries": len(manager.audit_log)}


def sqlite_reopen_recovers_committed_state() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="thesis_reliability_reopen_") as directory:
        path = str(Path(directory) / "game.sqlite")
        first = GameStateManager(path)
        if not first.update_state({"gold": 37}, source="reliability_test"):
            raise AssertionError("Initial state update was rejected")
        reopened = GameStateManager(path)
        if reopened.get_state()["gold"] != 37 or reopened.get_version() != first.get_version():
            raise AssertionError("Committed checkpoint was not recovered after reopen")
        return {"recovered_gold": reopened.get_state()["gold"],
                "recovered_version": reopened.get_version()}


def stale_sqlite_manager_cannot_overwrite_newer_checkpoint() -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="thesis_reliability_conflict_") as directory:
        path = str(Path(directory) / "game.sqlite")
        first, stale = GameStateManager(path), GameStateManager(path)
        first.update_state({"gold": 42}, source="first_writer")
        error = _expect_raises(StateStoreConflictError,
            lambda: stale.update_state({"gold": 11}, source="stale_writer"))
        if stale.get_state()["gold"] != 50 or stale.get_version() != 0:
            raise AssertionError("Stale manager did not roll back its local candidate")
        reopened = GameStateManager(path)
        if reopened.get_state()["gold"] != 42:
            raise AssertionError("Stale manager overwrote the newer checkpoint")
        return {"conflict_detected": True, "exception": error,
                "persisted_gold": reopened.get_state()["gold"]}


def snapshot_rollback_advances_version() -> dict[str, Any]:
    manager = GameStateManager()
    snapshot_id = manager.create_snapshot("reliability baseline")
    manager.update_state({"gold": 20})
    pre_rollback_version = manager.get_version()
    if not manager.rollback_to_snapshot(snapshot_id):
        raise AssertionError("Snapshot rollback was rejected")
    if manager.get_state()["gold"] != 50 or manager.get_version() != pre_rollback_version + 1:
        raise AssertionError("Rollback failed to restore state with a new version")
    if manager.update_state({"gold": 1}, expected_version=pre_rollback_version):
        raise AssertionError("Pre-rollback version was incorrectly accepted")
    return {"restored_gold": manager.get_state()["gold"],
            "version_after_rollback": manager.get_version(), "old_version_rejected": True}


SCENARIOS: dict[str, Callable[[], dict[str, Any]]] = {
    "contract_valid_plan": contract_accepts_valid_plan,
    "contract_unknown_agent_rejected": contract_rejects_unknown_agent,
    "contract_invalid_operation_rejected": contract_rejects_invalid_operation,
    "runtime_missing_input_rejected": runtime_rejects_missing_input,
    "runtime_invalid_output_rejected": runtime_rejects_invalid_output,
    "runtime_side_effect_not_retried": runtime_does_not_retry_side_effect,
    "cas_stale_update_rejected": cas_rejects_stale_update,
    "cas_concurrent_single_winner": cas_concurrent_single_winner,
    "atomic_callback_failure_rollback": atomic_callback_failure_rolls_back,
    "persistence_failure_rollback": persistence_failure_rolls_back,
    "sqlite_reopen_recovery": sqlite_reopen_recovers_committed_state,
    "sqlite_stale_writer_conflict": stale_sqlite_manager_cannot_overwrite_newer_checkpoint,
    "snapshot_rollback_monotonic_version": snapshot_rollback_advances_version,
}


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = max(0, min(len(ordered) - 1, round((len(ordered) - 1) * percentile)))
    return ordered[index]


def run_benchmark(runs: int = 10, warmups: int = 2,
                  output_dir: str | Path = "experiments/results") -> dict[str, Any]:
    if runs < 1 or warmups < 0:
        raise ValueError("runs must be >= 1 and warmups must be >= 0")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    trials: list[dict[str, Any]] = []
    summaries: dict[str, Any] = {}

    for name, scenario in SCENARIOS.items():
        for _ in range(warmups):
            scenario()
        durations: list[float] = []
        last_observation: dict[str, Any] = {}
        passed = 0
        for run_index in range(1, runs + 1):
            started = time.perf_counter()
            try:
                last_observation = scenario()
                success, error = True, ""
                passed += 1
            except Exception as exc:
                last_observation = {}
                success, error = False, f"{type(exc).__name__}: {exc}"
            duration_ms = (time.perf_counter() - started) * 1000
            durations.append(duration_ms)
            trials.append({"scenario": name, "run": run_index, "passed": success,
                "duration_ms": round(duration_ms, 4),
                "observations_json": json.dumps(last_observation, ensure_ascii=False, sort_keys=True),
                "error": error})
        summaries[name] = {"runs": runs, "passed": passed, "failed": runs - passed,
            "pass_rate": round(passed / runs, 4),
            "mean_ms": round(statistics.fmean(durations), 4),
            "median_ms": round(statistics.median(durations), 4),
            "p95_ms": round(_percentile(durations, .95), 4),
            "last_observation": last_observation}

    csv_path = output / "reliability_trials.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=["scenario", "run", "passed",
            "duration_ms", "observations_json", "error"])
        writer.writeheader()
        writer.writerows(trials)
    total = len(trials)
    passed = sum(1 for row in trials if row["passed"])
    report = {"experiment": "tool_contract_cas_and_recovery_reliability",
        "scope": "deterministic local scenarios; temporary SQLite only; no Unity/Ollama/Chroma/production save access",
        "runs_per_scenario": runs, "warmups_per_scenario": warmups,
        "scenario_count": len(SCENARIOS), "total_trials": total,
        "total_passed": passed, "total_failed": total - passed,
        "overall_pass_rate": round(passed / total, 4), "scenarios": summaries,
        "csv_file": str(csv_path)}
    (output / "reliability_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run tool-contract, CAS and recovery reliability experiments")
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--output-dir", default="experiments/results")
    args = parser.parse_args()
    report = run_benchmark(args.runs, args.warmups, args.output_dir)
    print(f"[RELIABILITY EXPERIMENT] scenarios={report['scenario_count']} "
          f"trials={report['total_trials']} passed={report['total_passed']} "
          f"failed={report['total_failed']} pass_rate={report['overall_pass_rate']:.1%}")
    for name, result in report["scenarios"].items():
        print(f"  {name}: {result['passed']}/{result['runs']} passed; "
              f"median={result['median_ms']:.3f}ms p95={result['p95_ms']:.3f}ms")
    print(f"CSV: {report['csv_file']}")
    print(f"JSON: {Path(args.output_dir) / 'reliability_summary.json'}")


if __name__ == "__main__":
    main()
