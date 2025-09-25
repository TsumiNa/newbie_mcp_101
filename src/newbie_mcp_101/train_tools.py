"""Training orchestration tools that keep work off the MCP main loop."""

import atexit
import threading
import uuid
from concurrent.futures import CancelledError, Future, ProcessPoolExecutor
from typing import Any, Dict, List

import pandas as pd

from .utils import SandboxViolationError, ensure_data_root, get_data_roots, safe_path
from .workers import TrainingJob, run_training_job

_TASKS: dict[str, Dict[str, Any]] = {}
_TASKS_LOCK = threading.RLock()
_EXECUTOR: ProcessPoolExecutor | None = None
_EXECUTOR_LOCK = threading.Lock()


def _get_executor() -> ProcessPoolExecutor:
    """Lazily construct a process pool with two workers."""

    global _EXECUTOR
    with _EXECUTOR_LOCK:
        if _EXECUTOR is None:
            _EXECUTOR = ProcessPoolExecutor(max_workers=2)
    return _EXECUTOR


def _shutdown_executor() -> None:
    global _EXECUTOR
    if _EXECUTOR is not None:
        _EXECUTOR.shutdown(wait=False, cancel_futures=True)
        _EXECUTOR = None


def _future_done(task_id: str, future: Future) -> None:
    """Update task registry when a job finishes."""

    with _TASKS_LOCK:
        entry = _TASKS.get(task_id)
        if not entry:
            return
        try:
            result = future.result()
        except CancelledError:
            entry.update(
                {
                    "status": "cancelled",
                    "error": "Cancelled by user",
                    "progress": 1.0,
                }
            )
            return
        except Exception as exc:  # pragma: no cover - defensive
            entry.update(
                {
                    "status": "error",
                    "error": str(exc),
                    "progress": 1.0,
                }
            )
            return
        entry.update(
            {
                "status": "done",
                "metrics": result.get("metrics", {}),
                "paths": result.get("paths", {}),
                "progress": 1.0,
                "error": None,
            }
        )


atexit.register(_shutdown_executor)


def submit_training(
    file_path: str,
    task: str,
    target: str,
    features: List[str],
    test_size: float = 0.2,
    random_state: int = 42,
    results_dir_name: str = "results",
    n_estimators: int = 200,
    max_depth: int | None = None,
) -> dict:
    """Kick off a background training job and return immediately."""

    if not features:
        return {
            "ok": False,
            "message": "At least one feature column is required",
            "data": {},
            "resources": [],
        }

    task_normalised = task.lower().strip()
    if task_normalised not in {"regression", "classification"}:
        return {
            "ok": False,
            "message": "Task must be 'regression' or 'classification'",
            "data": {},
            "resources": [],
        }

    if not (0 < test_size < 1):
        return {
            "ok": False,
            "message": "test_size must be between 0 and 1",
            "data": {},
            "resources": [],
        }

    ensure_data_root()
    sandbox_roots = get_data_roots()
    try:
        dataset_path = safe_path(sandbox_roots, file_path)
    except SandboxViolationError as exc:
        return {"ok": False, "message": str(exc), "data": {}, "resources": []}

    if not dataset_path.exists():
        return {
            "ok": False,
            "message": f"Dataset not found: {dataset_path}",
            "data": {},
            "resources": [],
        }

    try:
        header = pd.read_csv(dataset_path, nrows=0)
    except Exception as exc:  # pragma: no cover - propagation for invalid CSV
        return {
            "ok": False,
            "message": f"Failed to read CSV header: {exc}",
            "data": {},
            "resources": [],
        }

    missing = [col for col in [target, *features] if col not in header.columns]
    if missing:
        return {
            "ok": False,
            "message": f"Missing columns: {missing}",
            "data": {},
            "resources": [],
        }

    results_dir = dataset_path.parent / results_dir_name
    try:
        safe_path(sandbox_roots, str(results_dir))
    except SandboxViolationError as exc:
        return {"ok": False, "message": str(exc), "data": {}, "resources": []}

    results_dir.mkdir(parents=True, exist_ok=True)

    task_id = str(uuid.uuid4())
    executor = _get_executor()

    job = TrainingJob(
        csv_path=str(dataset_path),
        task=task_normalised,
        target=target,
        features=list(features),
        test_size=test_size,
        random_state=random_state,
        n_estimators=n_estimators,
        max_depth=max_depth,
        results_dir=str(results_dir),
        task_id=task_id,
    )

    future = executor.submit(run_training_job, job)

    with _TASKS_LOCK:
        _TASKS[task_id] = {
            "future": future,
            "status": "running",
            "metrics": {},
            "paths": {},
            "error": None,
            "progress": 0.0,
        }

    future.add_done_callback(lambda fut, task_id=task_id: _future_done(task_id, fut))

    return {
        "ok": True,
        "message": "Training job submitted",
        "data": {
            "task_id": task_id,
            "status": "running",
            "dataset_path": str(dataset_path),
            "results_dir": str(results_dir),
        },
        "resources": [str(dataset_path), str(results_dir)],
    }


def get_training_status(task_id: str) -> dict:
    """Inspect the status of a previously submitted training job."""

    with _TASKS_LOCK:
        entry = _TASKS.get(task_id)
        if not entry:
            return {
                "ok": False,
                "message": f"Unknown task_id: {task_id}",
                "data": {},
                "resources": [],
            }
        status = entry.get("status", "queued")
        progress = float(entry.get("progress", 0.0))
        data = {
            "status": status,
            "progress": progress,
            "metrics": entry.get("metrics", {}),
            "paths": entry.get("paths", {}),
            "error": entry.get("error"),
        }
        resources = list(entry.get("paths", {}).values()) if status == "done" else []

    message = {
        "queued": "Job is queued",
        "running": "Job is running",
        "done": "Job completed",
        "error": "Job failed",
        "cancelled": "Job cancelled",
    }.get(status, f"Job status: {status}")

    return {"ok": True, "message": message, "data": data, "resources": resources}


def cancel_training(task_id: str) -> dict:
    """Attempt to cancel a background job if it has not yet completed."""

    with _TASKS_LOCK:
        entry = _TASKS.get(task_id)
        if not entry:
            return {
                "ok": False,
                "message": f"Unknown task_id: {task_id}",
                "data": {},
                "resources": [],
            }
        future: Future = entry["future"]
        if entry.get("status") == "done":
            return {
                "ok": False,
                "message": "Job already completed",
                "data": {},
                "resources": [],
            }
        cancelled = future.cancel()
        if cancelled:
            entry.update(
                {"status": "cancelled", "progress": 1.0, "error": "Cancelled by user"}
            )

    if not cancelled:
        return {
            "ok": False,
            "message": "Unable to cancel job (likely already running)",
            "data": {},
            "resources": [],
        }

    return {
        "ok": True,
        "message": "Job cancelled",
        "data": {"task_id": task_id, "status": "cancelled"},
        "resources": [],
    }
