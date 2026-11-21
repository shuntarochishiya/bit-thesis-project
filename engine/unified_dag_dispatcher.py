"""Dependency-driven task dispatch for the existing stateful ExecutionEngine.

Only read-only preconditions are batched. All other nodes are dispatched
individually on the engine thread; no stateful operation is retried or run in
a worker. Ready tasks are selected after every completed dispatch batch,
without imposing legacy level barriers.
"""
from __future__ import annotations
from typing import Any, Dict, Iterator, List, Mapping
import time


class UnifiedDAGDispatcher:
    def __init__(self, scheduler: Any) -> None:
        self.scheduler = scheduler
        self.events: List[Dict[str, Any]] = []
        self.last_summary: Dict[str, Any] = {}

    def iter_batches(
        self,
        plan: List[Dict[str, Any]],
        completed: Mapping[str, Any],
    ) -> Iterator[List[Dict[str, Any]]]:
        """Yield dependency-ready batches and observe their *actual* completion.

        The caller owns the stateful task execution and records task results in
        ``completed``. This method never retries an operation or changes the
        game state. Timing covers the complete yielded batch, including any
        internal read-only parallelism.
        """
        self.scheduler.validate_plan(plan)
        levels = self.scheduler.build_execution_levels(plan)
        legacy_order = [task for level in levels for task in level]
        pending = {task["task_id"]: task for task in legacy_order}
        if set(completed) & set(pending):
            raise ValueError("Completed task IDs overlap the new DAG plan")

        # The same dispatcher object may be reused across game turns.
        self.events = []
        self.last_summary = {}
        started = time.perf_counter()
        committed = 0
        batches = 0
        outcome = "aborted"
        failure: str | None = None
        active_ids: List[str] = []
        active_started = started
        try:
            while pending:
                ready = [task for task in legacy_order
                         if task["task_id"] in pending and
                         all(dependency in completed
                             for dependency in task.get("depends_on", []))]
                if not ready:
                    raise RuntimeError("Unified DAG dispatcher stopped: no ready tasks")

                first = ready[0]
                # Preserve legacy ordering and only batch read-only checks.
                if first["agent"] in {"precondition", "semantic_memory"}:
                    batch = [task for task in ready if task["agent"] in {"precondition", "semantic_memory"}]
                else:
                    batch = [first]
                ids = [task["task_id"] for task in batch]
                active_ids = ids
                active_started = time.perf_counter()
                batches += 1
                self.events.append({"event": "dispatched", "task_ids": ids,
                                    "offset_seconds": active_started - started})
                print(f"[DAG DISPATCH] ready={len(ready)} selected={', '.join(ids)}")
                yield batch
                missing = [task_id for task_id in ids if task_id not in completed]
                if missing:
                    raise RuntimeError("DAG task did not report completion: " + ", ".join(missing))
                finished = time.perf_counter()
                duration = finished - active_started
                committed += len(ids)
                self.events.append({"event": "committed", "task_ids": ids,
                                    "offset_seconds": finished - started,
                                    "duration_seconds": duration})
                print(f"[DAG DISPATCH] committed={', '.join(ids)} "
                      f"batch_seconds={duration:.4f}")
                active_ids = []
                for task_id in ids:
                    del pending[task_id]
            outcome = "completed"
        except GeneratorExit:
            # The engine can return directly from its final narrative task.
            # If every plan node already committed a result, the DAG really
            # completed, even though the generator was closed before it could
            # resume past the last `yield`.
            if all(task_id in completed for task_id in pending):
                if active_ids:
                    finished = time.perf_counter()
                    duration = finished - active_started
                    committed += len(active_ids)
                    self.events.append({"event": "committed", "task_ids": list(active_ids),
                                        "offset_seconds": finished - started,
                                        "duration_seconds": duration})
                    print(f"[DAG DISPATCH] committed={', '.join(active_ids)} "
                          f"batch_seconds={duration:.4f}")
                pending.clear()
                outcome = "completed"
            else:
                outcome = "aborted"
            raise
        except BaseException as exc:
            outcome = "failed"
            failure = f"{type(exc).__name__}: {exc}"
            self.events.append({"event": "failed", "task_ids": list(active_ids),
                                "offset_seconds": time.perf_counter() - started,
                                "reason": failure})
            raise
        finally:
            elapsed = time.perf_counter() - started
            self.last_summary = {
                "outcome": outcome,
                "committed_tasks": committed,
                "total_tasks": len(legacy_order),
                "batches": batches,
                "elapsed_seconds": elapsed,
                "pending_tasks": len(pending),
            }
            if failure is not None:
                self.last_summary["error"] = failure
            self.events.append({"event": "finished", "task_ids": [],
                                "offset_seconds": elapsed, "outcome": outcome})
            print("[DAG DISPATCH SUMMARY] "
                  f"outcome={outcome} committed={committed}/{len(legacy_order)} "
                  f"batches={batches} pending={len(pending)} "
                  f"elapsed_seconds={elapsed:.4f}")
