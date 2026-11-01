"""Background ingestion task management."""

import threading
from datetime import datetime, timezone
from typing import Any


class IngestionTaskManager:
    """Thread-safe in-memory tracker for background ingestion tasks.

    Tasks are keyed by ``document_id`` and move through the states:
    ``pending`` → ``processing`` → ``completed`` | ``failed``.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tasks: dict[str, dict[str, Any]] = {}

    def create_task(self, document_id: str, filename: str) -> dict[str, Any]:
        """Register a new ingestion task in *pending* state."""
        task: dict[str, Any] = {
            "document_id": document_id,
            "filename": filename,
            "status": "pending",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "completed_at": None,
            "error": None,
            "result": None,
        }
        with self._lock:
            self._tasks[document_id] = task
        return task

    def update_status(self, document_id: str, status: str, **kwargs: Any) -> None:
        """Transition a task to a new *status*.

        Extra keyword arguments (e.g. ``error``, ``result``) are merged into
        the task dict.  When the status is ``completed`` or ``failed`` the
        ``completed_at`` timestamp is set automatically.
        """
        with self._lock:
            task = self._tasks.get(document_id)
            if task is None:
                return
            task["status"] = status
            if status in ("completed", "failed"):
                task["completed_at"] = datetime.now(timezone.utc).isoformat()
            task.update(kwargs)

    def get_task(self, document_id: str) -> dict[str, Any] | None:
        """Return a snapshot of a single task, or ``None`` if not found."""
        with self._lock:
            task = self._tasks.get(document_id)
            return dict(task) if task is not None else None

    def list_tasks(self) -> list[dict[str, Any]]:
        """Return snapshots of all tracked tasks."""
        with self._lock:
            return [dict(t) for t in self._tasks.values()]


task_manager = IngestionTaskManager()
