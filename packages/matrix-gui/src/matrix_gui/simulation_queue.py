"""Atomic persistent queue for KEYMAKER preparation and simulation jobs."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Mapping
import uuid

from .atomic_io import atomic_json_write


QUEUE_SCHEMA = "matrix.keymaker.simulation_queue.v1"
TERMINAL = {"complete", "failed", "cancelled", "interrupted"}


class SimulationQueue:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path).expanduser().resolve()

    def entries(self) -> list[dict[str, Any]]:
        return list(self._read()["entries"])

    def enqueue(
        self,
        request_path: Path | str,
        *,
        sampler: str,
        execution_target: Mapping[str, Any],
        priority: int = 100,
    ) -> dict[str, Any]:
        request = str(Path(request_path).resolve())
        payload = self._read()
        existing = next(
            (item for item in payload["entries"] if item["request"] == request),
            None,
        )
        if existing is not None:
            return dict(existing)
        now = _now()
        entry = {
            "id": uuid.uuid4().hex,
            "request": request,
            "sampler": str(sampler),
            "status": "queued",
            "priority": int(priority),
            "execution_target": dict(execution_target),
            "attempt": 1,
            "job_status_path": str(Path(request).parent / "simulation-job.json"),
            "created_at_utc": now,
            "updated_at_utc": now,
            "message": "in attesa",
        }
        payload["entries"].append(entry)
        self._sort(payload)
        self._write(payload)
        return dict(entry)

    def update(self, identifier: str, **changes: Any) -> dict[str, Any]:
        payload = self._read()
        entry = self._find(payload, identifier)
        entry.update(changes)
        entry["updated_at_utc"] = _now()
        self._sort(payload)
        self._write(payload)
        return dict(entry)

    def cancel(self, identifier: str) -> dict[str, Any]:
        payload = self._read()
        entry = self._find(payload, identifier)
        if entry["status"] != "queued":
            raise ValueError("solo un job in attesa può essere annullato senza terminare processi")
        entry.update(
            {
                "status": "cancelled",
                "message": "annullato prima dell'avvio",
                "updated_at_utc": _now(),
            }
        )
        self._write(payload)
        return dict(entry)

    def retry(self, identifier: str) -> dict[str, Any]:
        payload = self._read()
        entry = self._find(payload, identifier)
        if entry["status"] not in {"failed", "interrupted", "cancelled"}:
            raise ValueError("il job non è in uno stato rilanciabile")
        entry.update(
            {
                "status": "queued",
                "attempt": int(entry.get("attempt", 1)) + 1,
                "message": "nuovo tentativo in attesa",
                "updated_at_utc": _now(),
            }
        )
        self._sort(payload)
        self._write(payload)
        return dict(entry)

    def next_runnable(
        self,
        *,
        local_capacity: int = 1,
        remote_capacity: int = 1,
    ) -> dict[str, Any] | None:
        entries = self.entries()
        running_local = sum(
            item["status"] == "running"
            and item.get("execution_target", {}).get("kind") != "remote"
            for item in entries
        )
        running_remote = sum(
            item["status"] == "running"
            and item.get("execution_target", {}).get("kind") == "remote"
            for item in entries
        )
        for entry in entries:
            if entry["status"] != "queued":
                continue
            remote = entry.get("execution_target", {}).get("kind") == "remote"
            if remote and running_remote < remote_capacity:
                return entry
            if not remote and running_local < local_capacity:
                return entry
        return None

    def reconcile(self) -> list[dict[str, Any]]:
        payload = self._read()
        changed = False
        for entry in payload["entries"]:
            if entry["status"] not in {"starting", "running"}:
                continue
            status = Path(str(entry.get("job_status_path", "")))
            if not status.is_file():
                continue
            try:
                job = json.loads(status.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            state = str(job.get("status", entry["status"]))
            entry.update(
                {
                    "status": state,
                    "structures_produced": int(job.get("structures_produced", 0)),
                    "progress_current": int(job.get("progress_current", 0)),
                    "progress_total": int(job.get("progress_total", 0)),
                    "message": str(job.get("message", "")),
                    "representation_mode": str(job.get("representation_mode", "CARTESIAN")),
                    "basin_id": str(job.get("basin_id", "")),
                    "fallback_used": bool(job.get("fallback_used", False)),
                    "fallback_reason": str(job.get("fallback_reason", "")),
                    "updated_at_utc": str(job.get("updated_at_utc", _now())),
                }
            )
            changed = True
        if changed:
            self._write(payload)
        return list(payload["entries"])

    def _read(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {"schema": QUEUE_SCHEMA, "entries": []}
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        if payload.get("schema") != QUEUE_SCHEMA or not isinstance(
            payload.get("entries"), list
        ):
            raise ValueError("unsupported KEYMAKER simulation queue")
        return payload

    def _write(self, payload: Mapping[str, Any]) -> None:
        atomic_json_write(self.path, payload)

    @staticmethod
    def _find(payload: Mapping[str, Any], identifier: str) -> dict[str, Any]:
        entry = next(
            (
                item
                for item in payload["entries"]
                if item["id"] == identifier or item["request"] == identifier
            ),
            None,
        )
        if entry is None:
            raise KeyError(identifier)
        return entry

    @staticmethod
    def _sort(payload: dict[str, Any]) -> None:
        payload["entries"].sort(
            key=lambda item: (
                item["status"] in TERMINAL,
                int(item.get("priority", 100)),
                item["created_at_utc"],
            )
        )


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


__all__ = ["QUEUE_SCHEMA", "SimulationQueue"]
