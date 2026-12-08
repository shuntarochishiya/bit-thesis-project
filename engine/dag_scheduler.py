
from dataclasses import dataclass
from typing import Dict, Any, List, Set, Callable, Mapping
import math
import time
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED


@dataclass
class ReadonlyBatchResult:
    results: Dict[str, Any]
    events: List[Dict[str, Any]]
    peak_running: int
    elapsed_seconds: float


def evaluate_readonly_batch(
    scheduler: "DAGScheduler",
    level: List[Dict[str, Any]],
    compute: Callable[[Dict[str, Any]], Any],
    max_workers: int = 4,
    resource_limits: Mapping[str, int] | None = None,
) -> ReadonlyBatchResult:
    """Run an already-ready set of read-only tasks with event-driven dispatch.

    The caller supplies tasks from one DAG-ready batch. Their dependencies
    have already been satisfied, so the adapter removes those external
    dependency IDs from the temporary plan and marks only these explicitly
    read-only tasks as parallel-safe. The original task dictionaries are not
    modified. Results are returned by task ID; the caller commits them in its
    own deterministic order.
    """
    if not isinstance(max_workers, int) or isinstance(max_workers, bool) or max_workers < 1:
        raise ValueError("max_workers must be at least 1")

    prepared: List[Dict[str, Any]] = []
    for task in level:
        task_copy = dict(task)
        agent = task_copy.get("agent")
        if agent == "precondition":
            resource = "precondition"
        elif agent == "semantic_memory":
            resource = "semantic_memory"
        else:
            raise ValueError(
                f"Unsupported agent in read-only batch: {agent!r}"
            )

        task_copy["depends_on"] = []
        task_copy["parallel_safe"] = True
        task_copy["resources"] = {resource: 1}
        prepared.append(task_copy)

    limits = dict(resource_limits or {
        "precondition": max_workers,
        "semantic_memory": 1,
    })

    events: List[Dict[str, Any]] = []
    started_at = time.perf_counter()
    active = 0
    peak_running = 0

    def record_event(kind: str, task_id: str) -> None:
        nonlocal active, peak_running
        if kind == "started":
            active += 1
            peak_running = max(peak_running, active)
        elif kind in {"completed", "failed"}:
            active = max(0, active - 1)
        events.append({
            "event": kind,
            "task_id": task_id,
            "offset_seconds": time.perf_counter() - started_at,
        })

    results = scheduler.execute_event_driven(
        plan=prepared,
        run_task=compute,
        max_workers=max_workers,
        resource_limits=limits,
        on_event=record_event,
    )
    return ReadonlyBatchResult(
        results=results,
        events=events,
        peak_running=peak_running,
        elapsed_seconds=time.perf_counter() - started_at,
    )


class DAGScheduler:
    """
    Builds and validates execution levels for a task DAG.

    The scheduler receives a task plan from task_templates.json.
    Each task must have:
    - task_id
    - depends_on
    - agent

    It checks:
    - duplicate task IDs
    - missing dependencies
    - cyclic dependencies

    Then it groups tasks into execution levels.
    Tasks in the same level have no dependencies between each other
    and may later be executed in parallel.
    """

    def validate_plan(self, plan: List[Dict[str, Any]]) -> None:
        """
        Validates the task plan before scheduling.
        """

        task_ids = [task["task_id"] for task in plan]

        if len(task_ids) != len(set(task_ids)):
            raise ValueError("DAG validation failed: duplicate task_id found.")

        task_id_set = set(task_ids)

        for task in plan:
            task_id = task["task_id"]
            dependencies = task.get("depends_on", [])

            for dependency in dependencies:
                if dependency not in task_id_set:
                    raise ValueError(
                        f"DAG validation failed: task '{task_id}' depends on missing task '{dependency}'."
                    )

        if self.has_cycle(plan):
            raise ValueError("DAG validation failed: cycle detected in task dependencies.")

    def has_cycle(self, plan: List[Dict[str, Any]]) -> bool:
        """
        Detects whether the DAG has a cycle.
        """

        dependency_map = {
            task["task_id"]: task.get("depends_on", [])
            for task in plan
        }

        visiting: Set[str] = set()
        visited: Set[str] = set()

        def visit(task_id: str) -> bool:
            if task_id in visiting:
                return True

            if task_id in visited:
                return False

            visiting.add(task_id)

            for dependency in dependency_map.get(task_id, []):
                if visit(dependency):
                    return True

            visiting.remove(task_id)
            visited.add(task_id)

            return False

        for task_id in dependency_map:
            if visit(task_id):
                return True

        return False

    @staticmethod
    def _task_cost(task: Dict[str, Any]) -> float:
        """Estimated relative cost, not measured latency or token usage."""
        value = task.get("estimated_cost", 1.0)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid estimated_cost for task {task.get('task_id')!r}")
        return float(value)

    @staticmethod
    def _task_priority(task: Dict[str, Any]) -> float:
        value = task.get("priority", 0)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"Invalid priority for task {task.get('task_id')!r}")
        return float(value)

    @staticmethod
    def _task_resources(task: Dict[str, Any]) -> Dict[str, int]:
        resources = task.get("resources", {})
        if not isinstance(resources, dict):
            raise ValueError(f"Invalid resources for task {task.get('task_id')!r}")
        for name, amount in resources.items():
            if not isinstance(name, str) or not name or isinstance(amount, bool) or not isinstance(amount, int) or amount < 1:
                raise ValueError(f"Invalid resource requirement for task {task.get('task_id')!r}: {name!r}")
        return resources

    def critical_path_scores(self, plan: List[Dict[str, Any]]) -> Dict[str, float]:
        """Longest estimated remaining path including each task, in DAG order."""
        self.validate_plan(plan)
        children: Dict[str, List[str]] = {task["task_id"]: [] for task in plan}
        for task in plan:
            for dependency in task.get("depends_on", []):
                children[dependency].append(task["task_id"])
        costs = {task["task_id"]: self._task_cost(task) for task in plan}
        scores: Dict[str, float] = {}
        def score(task_id: str) -> float:
            if task_id not in scores:
                scores[task_id] = costs[task_id] + max(
                    (score(child) for child in children[task_id]), default=0.0
                )
            return scores[task_id]
        for task in plan:
            score(task["task_id"])
        return scores

    def build_execution_levels(self, plan: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
        """
        Groups tasks into dependency-based execution levels.
        """

        scores = self.critical_path_scores(plan)
        for task in plan:
            self._task_priority(task)
            self._task_resources(task)

        remaining_tasks = {
            task["task_id"]: task
            for task in plan
        }

        completed_tasks: Set[str] = set()
        execution_levels: List[List[Dict[str, Any]]] = []

        while remaining_tasks:
            current_level = []

            for task_id, task in list(remaining_tasks.items()):
                dependencies = set(task.get("depends_on", []))

                if dependencies.issubset(completed_tasks):
                    current_level.append(task)

            if not current_level:
                raise ValueError(
                    "DAG scheduling failed: no executable tasks found. "
                    "This usually means there is a dependency problem."
                )

            # Deterministic order: explicit priority first, then longest
            # remaining path, then original template order for ties.
            current_level.sort(key=lambda task: (
                -self._task_priority(task), -scores[task["task_id"]]
            ))
            execution_levels.append(current_level)

            for task in current_level:
                task_id = task["task_id"]
                completed_tasks.add(task_id)
                del remaining_tasks[task_id]

        return execution_levels

    def format_execution_levels(self, execution_levels: List[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        """
        Converts execution levels into a log-friendly format.
        """

        formatted_levels = []

        for index, level in enumerate(execution_levels, start=1):
            formatted_levels.append({
                "level": index,
                "tasks": [
                    {
                        "task_id": task["task_id"],
                        "agent": task["agent"],
                        "depends_on": task.get("depends_on", []),
                        "fallback": task.get("fallback")
                    }
                    for task in level
                ]
            })

        return formatted_levels


    def execute_level(
        self,
        level: List[Dict[str, Any]],
        run_task: Callable[[Dict[str, Any]], Any],
        max_workers: int = 4,
        resource_limits: Mapping[str, int] | None = None,
    ) -> Dict[str, Any]:
        """Run independent, explicitly safe tasks under worker/resource caps.

        Unsafe tasks stay sequential. Resource requirements are explicit;
        omitted resources consume no named capacity. The result retains the
        input order regardless of completion order.
        """
        if not isinstance(max_workers, int) or isinstance(max_workers, bool) or max_workers < 1:
            raise ValueError("max_workers must be at least 1")
        limits = dict(resource_limits or {})
        for name, capacity in limits.items():
            if not isinstance(name, str) or not name or isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
                raise ValueError(f"Invalid capacity for resource {name!r}")
        task_ids = [task["task_id"] for task in level]
        if len(task_ids) != len(set(task_ids)):
            raise ValueError("Duplicate task_id in execution level")
        for task in level:
            requirements = self._task_resources(task)
            for resource, units in requirements.items():
                if resource not in limits:
                    raise ValueError(f"No capacity declared for resource {resource!r}")
                if units > limits[resource]:
                    raise ValueError(f"Task {task['task_id']!r} exceeds resource capacity {resource!r}")
        if not level:
            return {}

        # A level containing any side effect is kept entirely sequential.
        # Never assume that a task is read-only just because it has no writes
        # in the task template: the caller must explicitly declare safety.
        if max_workers == 1 or not all(task.get("parallel_safe") is True for task in level):
            return {task["task_id"]: run_task(task) for task in level}

        results: Dict[str, Any] = {}
        pending = list(level)
        while pending:
            used: Dict[str, int] = {}
            batch: List[Dict[str, Any]] = []
            deferred: List[Dict[str, Any]] = []
            for task in pending:
                needs = self._task_resources(task)
                fits = len(batch) < max_workers and all(
                    used.get(resource, 0) + units <= limits[resource]
                    for resource, units in needs.items()
                )
                if fits:
                    batch.append(task)
                    for resource, units in needs.items():
                        used[resource] = used.get(resource, 0) + units
                else:
                    deferred.append(task)
            with ThreadPoolExecutor(max_workers=min(max_workers, len(batch))) as pool:
                futures = [pool.submit(run_task, task) for task in batch]
                # Preserve failures rather than silently swallowing them.
                for task, future in zip(batch, futures):
                    results[task["task_id"]] = future.result()
            pending = deferred
        return {task["task_id"]: results[task["task_id"]] for task in level}


    def execute_event_driven(
        self,
        plan: List[Dict[str, Any]],
        run_task: Callable[[Dict[str, Any]], Any],
        max_workers: int = 4,
        resource_limits: Mapping[str, int] | None = None,
        on_event: Callable[[str, str], None] | None = None,
    ) -> Dict[str, Any]:
        """Execute a DAG when each task becomes ready, without level barriers.

        Only tasks explicitly declaring ``parallel_safe=True`` may run in
        worker threads. A task not marked safe runs on the caller's thread
        *exclusively* after all running workers finish. This is intentionally
        conservative for state mutation, CAS, and external actions.

        ``on_event(event, task_id)`` receives start/completion notifications
        from the coordinating thread (never from workers). It is diagnostic;
        callbacks should not modify the plan. No task is retried automatically.
        Any task failure stops new dispatch, drains in-flight tasks, and raises
        its original exception. Completed side effects are never rolled back.
        """
        if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1:
            raise ValueError("max_workers must be at least 1")
        self.validate_plan(plan)
        limits = dict(resource_limits or {})
        for name, capacity in limits.items():
            if not isinstance(name, str) or not name or isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
                raise ValueError(f"Invalid capacity for resource {name!r}")
        scores = self.critical_path_scores(plan)
        tasks = {task["task_id"]: task for task in plan}
        requirements = {}
        for task_id, task in tasks.items():
            self._task_priority(task)
            needs = self._task_resources(task)
            for resource, units in needs.items():
                if resource not in limits:
                    raise ValueError(f"No capacity declared for resource {resource!r}")
                if units > limits[resource]:
                    raise ValueError(f"Task {task_id!r} exceeds resource capacity {resource!r}")
            requirements[task_id] = needs

        order = {task_id: index for index, task_id in enumerate(tasks)}
        pending = set(tasks)
        completed: Dict[str, Any] = {}
        used = {resource: 0 for resource in limits}
        running = {}
        first_failure = None

        def ordered_ready():
            available = [task_id for task_id in pending
                         if all(dep in completed for dep in tasks[task_id].get("depends_on", []))]
            return sorted(available, key=lambda task_id: (
                -self._task_priority(tasks[task_id]), -scores[task_id], order[task_id]
            ))

        def fits(task_id):
            return all(used[name] + units <= limits[name]
                       for name, units in requirements[task_id].items())

        def reserve(task_id, sign):
            for name, units in requirements[task_id].items():
                used[name] += sign * units

        def emit(kind, task_id):
            if on_event is not None:
                on_event(kind, task_id)

        if not tasks:
            return {}

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            while pending or running:
                # Process the earliest finished worker; newly released
                # descendants can enter the ready queue immediately.
                if running:
                    done = [future for future in running if future.done()]
                    if done:
                        for future in done:
                            task_id = running.pop(future)
                            reserve(task_id, -1)
                            try:
                                value = future.result()
                            except BaseException as error:
                                if first_failure is None:
                                    first_failure = error
                                emit("failed", task_id)
                            else:
                                completed[task_id] = value
                                emit("completed", task_id)
                        if first_failure is not None:
                            # Do not dispatch any further tasks after failure.
                            for future in running:
                                future.cancel()
                            break

                ready = ordered_ready()
                launched = False
                for task_id in ready:
                    task = tasks[task_id]
                    if task.get("parallel_safe") is not True:
                        # Unsafe work never overlaps *any* worker, even if
                        # its declared resources do not conflict.
                        if running:
                            continue
                        pending.remove(task_id)
                        emit("started", task_id)
                        try:
                            completed[task_id] = run_task(task)
                        except BaseException as error:
                            emit("failed", task_id)
                            first_failure = error
                            break
                        emit("completed", task_id)
                        launched = True
                        # Re-evaluate readiness after this mutation.
                        break
                    if len(running) >= max_workers or not fits(task_id):
                        continue
                    pending.remove(task_id)
                    reserve(task_id, +1)
                    emit("started", task_id)
                    running[pool.submit(run_task, task)] = task_id
                    launched = True

                if first_failure is not None:
                    for future in running:
                        future.cancel()
                    break
                if launched:
                    continue
                if running:
                    wait(running, return_when=FIRST_COMPLETED)
                elif pending:
                    raise RuntimeError("Event-driven scheduler deadlocked on pending tasks")

            # Context manager waits for running workers before returning.
        if first_failure is not None:
            raise first_failure
        return {task_id: completed[task_id] for task_id in tasks}
