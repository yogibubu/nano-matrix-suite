"""Human decisions, session governance and operational controls for KEYMAKER."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence
import uuid

from matrix_core import (
    HostCapabilitySnapshot,
    MatrixEnvironment,
    build_host_capability_snapshot,
    default_environment,
    load_runtime_environment,
    qualify_host_snapshot,
    route_host,
)
from .atomic_io import atomic_json_write


CHECKPOINT_SCHEMA = "matrix.keymaker.decision_checkpoints.v1"
DECISION_LEDGER_SCHEMA = "matrix.keymaker.decision_ledger.v1"
EVENT_LOG_SCHEMA = "matrix.keymaker.event_log.v1"
SCHEDULER_SCHEMA = "matrix.keymaker.resource_scheduler.v3"
_LEGACY_SCHEDULER_SCHEMAS = {
    "matrix.keymaker.resource_scheduler.v1",
    "matrix.keymaker.resource_scheduler.v2",
}
NOTIFICATION_SCHEMA = "matrix.keymaker.notifications.v1"
NOTIFICATION_PREFERENCES_SCHEMA = "matrix.keymaker.notification_preferences.v1"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write(path: Path, payload: Mapping[str, Any]) -> None:
    atomic_json_write(path, payload, ensure_ascii=False)


def _string_values(values: Sequence[str] | str) -> tuple[str, ...]:
    return (values,) if isinstance(values, str) else tuple(values)


class DecisionLedger:
    def __init__(self, root: Path | str) -> None:
        self.path = Path(root).expanduser().resolve() / "state" / "keymaker-decisions.jsonl"

    def append(
        self,
        *,
        decision_type: str,
        selection: Any,
        rationale: str,
        actor: str = "user",
        context: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        existing = self.records()
        record = {
            "schema": DECISION_LEDGER_SCHEMA,
            "decision_id": uuid.uuid4().hex[:12],
            "decision_type": str(decision_type),
            "selection": selection,
            "rationale": str(rationale),
            "actor": str(actor),
            "context": dict(context or {}),
            "decided_at_utc": _now(),
            "previous_hash": existing[-1].get("record_hash", "") if existing else "",
        }
        record["record_hash"] = hashlib.sha256(
            json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        return record

    def records(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        return [
            json.loads(line)
            for line in self.path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def verify(self) -> dict[str, Any]:
        previous = ""
        for index, record in enumerate(self.records()):
            candidate = dict(record)
            digest = str(candidate.pop("record_hash", ""))
            if candidate.get("previous_hash", "") != previous:
                return {"valid": False, "index": index, "reason": "broken chain"}
            expected = hashlib.sha256(
                json.dumps(candidate, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            if digest != expected:
                return {"valid": False, "index": index, "reason": "hash mismatch"}
            previous = digest
        return {"valid": True, "count": len(self.records()), "head": previous}


class KeymakerEventLog:
    """Append-only operational event chain, distinct from scientific decisions."""

    def __init__(self, root: Path | str) -> None:
        self.path = Path(root).expanduser().resolve() / "state" / "keymaker-events.jsonl"

    def append(
        self,
        *,
        event_type: str,
        payload: Mapping[str, Any] | None = None,
        actor: str = "system",
    ) -> dict[str, Any]:
        records = self.records()
        record = {
            "schema": EVENT_LOG_SCHEMA,
            "event_id": uuid.uuid4().hex[:12],
            "event_type": str(event_type),
            "payload": dict(payload or {}),
            "actor": str(actor),
            "created_at_utc": _now(),
            "previous_hash": records[-1].get("event_hash", "") if records else "",
        }
        record["event_hash"] = hashlib.sha256(
            json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        return record

    def records(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def verify(self) -> dict[str, Any]:
        previous = ""
        for index, record in enumerate(self.records()):
            candidate = dict(record)
            digest = str(candidate.pop("event_hash", ""))
            if candidate.get("previous_hash", "") != previous:
                return {"valid": False, "index": index, "reason": "broken chain"}
            expected = hashlib.sha256(
                json.dumps(candidate, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            if digest != expected:
                return {"valid": False, "index": index, "reason": "hash mismatch"}
            previous = digest
        return {"valid": True, "count": len(self.records()), "head": previous}


class DecisionCheckpointManager:
    """Persistent gates at the few workflow locations requiring human judgement."""

    def __init__(self, root: Path | str, ledger: DecisionLedger | None = None) -> None:
        self.root = Path(root).expanduser().resolve()
        self.path = self.root / "state" / "keymaker-checkpoints.json"
        self.ledger = ledger or DecisionLedger(self.root)

    def snapshot(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {"schema": CHECKPOINT_SCHEMA, "checkpoints": []}
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        if payload.get("schema") != CHECKPOINT_SCHEMA:
            raise ValueError("unsupported KEYMAKER checkpoint schema")
        return payload

    def ensure(
        self,
        *,
        checkpoint_type: str,
        menu: str,
        prompt: str,
        choices: Sequence[Mapping[str, Any]] = (),
        blocks: Sequence[str] = (),
        context: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload = self.snapshot()
        existing = next(
            (
                item
                for item in reversed(payload["checkpoints"])
                if item["checkpoint_type"] == checkpoint_type
            ),
            None,
        )
        if existing is not None:
            return existing
        checkpoint = {
            "checkpoint_id": uuid.uuid4().hex[:12],
            "checkpoint_type": str(checkpoint_type),
            "menu": str(menu),
            "prompt": str(prompt),
            "choices": [dict(value) for value in choices],
            "blocks": list(blocks),
            "context": dict(context or {}),
            "status": "pending",
            "created_at_utc": _now(),
        }
        payload["checkpoints"].append(checkpoint)
        _atomic_write(self.path, payload)
        return checkpoint

    def resolve(
        self,
        checkpoint_id: str,
        *,
        selection: Any,
        rationale: str,
        actor: str = "user",
    ) -> dict[str, Any]:
        payload = self.snapshot()
        checkpoint = next(
            (item for item in payload["checkpoints"] if item["checkpoint_id"] == checkpoint_id),
            None,
        )
        if checkpoint is None:
            raise KeyError(f"unknown KEYMAKER checkpoint: {checkpoint_id}")
        if checkpoint["status"] != "pending":
            raise ValueError("checkpoint is already resolved")
        checkpoint.update(
            {
                "status": "resolved",
                "selection": selection,
                "rationale": str(rationale),
                "actor": str(actor),
                "resolved_at_utc": _now(),
            }
        )
        _atomic_write(self.path, payload)
        self.ledger.append(
            decision_type=checkpoint["checkpoint_type"],
            selection=selection,
            rationale=rationale,
            actor=actor,
            context={
                "checkpoint_id": checkpoint_id,
                "menu": checkpoint["menu"],
                **checkpoint.get("context", {}),
            },
        )
        return checkpoint

    def pending_for(self, menu: str) -> list[dict[str, Any]]:
        return [
            item
            for item in self.snapshot()["checkpoints"]
            if item["status"] == "pending" and menu in item.get("blocks", [])
        ]

    def reopen(self, checkpoint_id: str) -> dict[str, Any]:
        """Reopen a resolved checkpoint without deleting its historical decision."""

        payload = self.snapshot()
        checkpoint = next(
            (item for item in payload["checkpoints"] if item["checkpoint_id"] == checkpoint_id),
            None,
        )
        if checkpoint is None:
            raise KeyError(checkpoint_id)
        checkpoint["status"] = "pending"
        checkpoint["reopened_at_utc"] = _now()
        _atomic_write(self.path, payload)
        return checkpoint

    def reapply(
        self,
        checkpoint_id: str,
        *,
        selection: Any,
        rationale: str,
        actor: str = "user",
    ) -> dict[str, Any]:
        """Restore a previously undone resolution without appending a duplicate."""

        payload = self.snapshot()
        checkpoint = next(
            (item for item in payload["checkpoints"] if item["checkpoint_id"] == checkpoint_id),
            None,
        )
        if checkpoint is None:
            raise KeyError(checkpoint_id)
        checkpoint.update(
            status="resolved",
            selection=selection,
            rationale=str(rationale),
            actor=str(actor),
            reapplied_at_utc=_now(),
        )
        _atomic_write(self.path, payload)
        return checkpoint


class ResourceScheduler:
    """Small persistent scheduler shared by every five-menu background job."""

    def __init__(
        self,
        root: Path | str,
        *,
        environment: Mapping[str, str] | None = None,
        profile: MatrixEnvironment | None = None,
        host_snapshots: Sequence[HostCapabilitySnapshot | Mapping[str, object]] = (),
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.path = self.root / "state" / "keymaker-scheduler.json"
        self.environment = os.environ if environment is None else environment
        self.profile = profile or self._load_profile()
        self.host_snapshots = tuple(
            value
            if isinstance(value, HostCapabilitySnapshot)
            else HostCapabilitySnapshot.from_dict(value)
            for value in host_snapshots
        )

    def snapshot(self) -> dict[str, Any]:
        if self.path.is_file():
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            if payload.get("schema") in _LEGACY_SCHEDULER_SCHEMAS:
                payload = self._migrate_payload(payload)
                _atomic_write(self.path, payload)
            elif payload.get("schema") != SCHEDULER_SCHEMA:
                raise ValueError("unsupported KEYMAKER scheduler schema")
            payload["targets"] = self._targets()
            return payload
        return {
            "schema": SCHEDULER_SCHEMA,
            "targets": self._targets(),
            "queue": [],
            "allocations": [],
        }

    def submit(
        self,
        *,
        menu: str,
        request_path: str,
        command: Sequence[str],
        cpu_cores: int,
        memory_gb: float,
        gpu_count: int = 0,
        neural_engine_count: int = 0,
        priority: int = 0,
        required_packages: Sequence[str] = (),
        required_capabilities: Sequence[str] = (),
        required_programs: Sequence[str] = (),
        required_native_backends: Sequence[str] = (),
        required_systems: Sequence[str] = (),
        required_architectures: Sequence[str] = (),
        execution_preference: str = "auto",
        preferred_targets: Sequence[str] = (),
        required_target: str = "",
        workload_class: str = "auto",
        execution_mode: str = "background",
        estimated_walltime_seconds: float = 0.0,
    ) -> dict[str, Any]:
        payload = self.snapshot()
        required_packages = _string_values(required_packages)
        required_capabilities = _string_values(required_capabilities)
        required_programs = _string_values(required_programs)
        required_native_backends = _string_values(required_native_backends)
        required_systems = _string_values(required_systems)
        required_architectures = _string_values(required_architectures)
        preferred_targets = _string_values(preferred_targets)
        existing = next(
            (
                item
                for item in [*payload["queue"], *payload["allocations"]]
                if item["request_path"] == request_path
                and item["status"] in {"queued", "allocated", "running"}
            ),
            None,
        )
        if existing is not None:
            return existing
        record = {
            "schedule_id": uuid.uuid4().hex[:12],
            "menu": str(menu),
            "request_path": str(request_path),
            "command": list(command),
            "cpu_cores": max(1, int(cpu_cores)),
            "memory_gb": max(0.1, float(memory_gb)),
            "gpu_count": max(0, int(gpu_count)),
            "neural_engine_count": max(0, int(neural_engine_count)),
            "priority": int(priority),
            "required_packages": sorted(
                {str(value).strip() for value in required_packages if str(value).strip()}
            ),
            "required_capabilities": sorted(
                {
                    str(value).strip().upper()
                    for value in required_capabilities
                    if str(value).strip()
                }
            ),
            "required_programs": sorted(
                {str(value).strip().casefold() for value in required_programs if str(value).strip()}
            ),
            "required_native_backends": sorted(
                {str(value).strip() for value in required_native_backends if str(value).strip()}
            ),
            "required_systems": sorted(
                {str(value).strip() for value in required_systems if str(value).strip()}
            ),
            "required_architectures": sorted(
                {str(value).strip() for value in required_architectures if str(value).strip()}
            ),
            "execution_preference": str(execution_preference).strip().casefold() or "auto",
            "preferred_targets": [
                str(value).strip() for value in preferred_targets if str(value).strip()
            ],
            "required_target": str(required_target).strip(),
            "workload_class": str(workload_class).strip().casefold() or "auto",
            "execution_mode": str(execution_mode).strip().casefold() or "background",
            "estimated_walltime_seconds": max(0.0, float(estimated_walltime_seconds)),
            "submitted_at_utc": _now(),
        }
        if record["execution_preference"] not in {"auto", "local", "remote"}:
            raise ValueError("execution_preference must be auto, local or remote")
        decision = self._routing_decision(payload, record)
        target = decision.target
        record["routing"] = decision.to_dict()
        if target is None:
            record.update(status="queued", reason="waiting for resources")
            payload["queue"].append(record)
        else:
            record.update(status="allocated", target=target["name"])
            payload["allocations"].append(record)
        self._sort_queue(payload)
        _atomic_write(self.path, payload)
        return record

    def mark_running(self, schedule_id: str, job_id: str) -> None:
        payload = self.snapshot()
        record = self._find(payload["allocations"], schedule_id)
        record.update(status="running", job_id=str(job_id), started_at_utc=_now())
        _atomic_write(self.path, payload)

    def synchronize(self, jobs: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
        payload = self.snapshot()
        for allocation in payload["allocations"]:
            job = jobs.get(allocation.get("menu", ""), {})
            if allocation["status"] == "running" and job.get("status") in {
                "complete",
                "failed",
                "cancelled",
                "interrupted",
            }:
                allocation.update(
                    status=str(job["status"]),
                    finished_at_utc=_now(),
                )
        promoted = []
        for queued in list(payload["queue"]):
            decision = self._routing_decision(payload, queued)
            target = decision.target
            if target is None:
                queued["routing"] = decision.to_dict()
                continue
            payload["queue"].remove(queued)
            queued.update(
                status="allocated",
                target=target["name"],
                routing=decision.to_dict(),
            )
            payload["allocations"].append(queued)
            promoted.append(dict(queued))
        self._sort_queue(payload)
        _atomic_write(self.path, payload)
        return promoted

    def _targets(self) -> list[dict[str, Any]]:
        local = build_host_capability_snapshot(self.profile)
        expected_commit = local.matrix_commit
        targets = [
            self._snapshot_target(
                local,
                max_jobs=self.profile.local_limits.max_concurrent_jobs,
                cpu_cores=self.profile.local_limits.processors,
                memory_gb=self.profile.local_limits.memory_gb,
                expected_commit=expected_commit,
                expected_python_abi=local.python_abi,
                expected_operating_system=local.operating_system,
                expected_architecture=local.architecture,
                require_clean=False,
            )
        ]
        snapshots = {item.name: item for item in self._remote_snapshots()}
        for machine in self.profile.remote_machines:
            if not machine.enabled:
                continue
            snapshot = snapshots.get(machine.name)
            if snapshot is None:
                targets.append(
                    {
                        "name": machine.name,
                        "kind": "remote",
                        "host": machine.host,
                        "remote_root": machine.remote_root,
                        "qm_root": machine.qm_root,
                        "runtime_venv": machine.runtime_venv,
                        "runtime_config_dir": machine.runtime_config_dir,
                        "max_jobs": machine.limits.max_concurrent_jobs,
                        "cpu_cores": machine.limits.processors,
                        "memory_gb": machine.limits.memory_gb,
                        "gpu_count": machine.limits.gpu_count,
                        "neural_engine_count": machine.limits.neural_engine_count,
                        "reachable": False,
                        "qualified": False,
                        "qualification_issues": ["no capability snapshot has been recorded"],
                        "packages": [],
                        "capabilities": [],
                        "programs": [],
                    }
                )
                continue
            target = self._snapshot_target(
                snapshot,
                max_jobs=min(
                    machine.limits.max_concurrent_jobs,
                    snapshot.limits.max_concurrent_jobs,
                ),
                cpu_cores=min(machine.limits.processors, snapshot.limits.processors),
                memory_gb=min(machine.limits.memory_gb, snapshot.limits.memory_gb),
                expected_commit=expected_commit,
                expected_python_abi=machine.expected_python_abi,
                expected_operating_system=machine.expected_operating_system,
                expected_architecture=machine.expected_architecture,
                require_clean=True,
            )
            target.update(
                host=machine.host,
                remote_root=machine.remote_root,
                qm_root=machine.qm_root,
                runtime_venv=machine.runtime_venv,
                runtime_config_dir=machine.runtime_config_dir,
            )
            targets.append(target)
        return targets

    def _remote_snapshots(self) -> tuple[HostCapabilitySnapshot, ...]:
        if self.host_snapshots:
            return self.host_snapshots
        path = self.root / "state" / "keymaker-remotes.json"
        if not path.is_file():
            return ()
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            snapshots = []
            for value in payload.get("nodes", ()):
                snapshot = dict(value)
                # RemoteNodeMonitor deliberately stores the configured profile
                # beside the observed host snapshot.  It is audit metadata, not
                # part of HostCapabilitySnapshot's strict scientific schema.
                snapshot.pop("profile_contract", None)
                try:
                    snapshots.append(HostCapabilitySnapshot.from_dict(snapshot))
                except (KeyError, TypeError, ValueError):
                    continue
            return tuple(snapshots)
        except (TypeError, ValueError, json.JSONDecodeError):
            return ()

    def _load_profile(self) -> MatrixEnvironment:
        config = str(self.environment.get("MATRIX_CONFIG", "")).strip()
        if config and Path(config).expanduser().is_file():
            return load_runtime_environment(Path(config).expanduser())
        matrix_root = str(self.environment.get("MATRIX_HOME", "")).strip() or None
        projects_root = str(self.environment.get("MATRIX_PROJECTS_DIR", "")).strip() or None
        return default_environment(matrix_root=matrix_root, projects_root=projects_root)

    @staticmethod
    def _migrate_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
        migrated = dict(payload)
        migrated["schema"] = SCHEDULER_SCHEMA
        for key in ("queue", "allocations"):
            records = [dict(value) for value in migrated.get(key, ())]
            for record in records:
                record.setdefault("gpu_count", 0)
                record.setdefault("neural_engine_count", 0)
                record.setdefault("required_packages", [])
                record.setdefault("required_capabilities", [])
                record.setdefault("required_programs", [])
                record.setdefault("required_native_backends", [])
                record.setdefault("required_systems", [])
                record.setdefault("required_architectures", [])
                record.setdefault("execution_preference", "auto")
                record.setdefault("preferred_targets", [])
                record.setdefault("required_target", "")
                record.setdefault("workload_class", "auto")
                record.setdefault("execution_mode", "background")
                record.setdefault("estimated_walltime_seconds", 0.0)
            migrated[key] = records
        return migrated

    @staticmethod
    def _snapshot_target(
        snapshot: HostCapabilitySnapshot,
        *,
        max_jobs: int,
        cpu_cores: int,
        memory_gb: float,
        expected_commit: str,
        expected_python_abi: str,
        expected_operating_system: str,
        expected_architecture: str,
        require_clean: bool,
    ) -> dict[str, Any]:
        qualification = qualify_host_snapshot(
            snapshot,
            expected_commit=expected_commit,
            expected_python_abi=expected_python_abi,
            expected_operating_system=expected_operating_system,
            expected_architecture=expected_architecture,
            require_clean=require_clean,
        )
        return {
            "name": snapshot.name,
            "kind": snapshot.kind,
            "host": snapshot.host,
            "max_jobs": int(max_jobs),
            "cpu_cores": int(cpu_cores),
            "memory_gb": float(memory_gb),
            "gpu_count": snapshot.limits.gpu_count,
            "neural_engine_count": snapshot.limits.neural_engine_count,
            "reachable": snapshot.reachable,
            "qualified": qualification.eligible,
            "qualification_issues": list(qualification.issues),
            "operating_system": snapshot.operating_system,
            "architecture": snapshot.architecture,
            "python_version": snapshot.python_version,
            "python_abi": snapshot.python_abi,
            "matrix_commit": snapshot.matrix_commit,
            "qualified_against_commit": expected_commit,
            "qualified_against_python_abi": expected_python_abi,
            "qualified_against_operating_system": expected_operating_system,
            "qualified_against_architecture": expected_architecture,
            "packages": list(snapshot.packages),
            "package_errors": list(snapshot.package_errors),
            "capabilities": list(snapshot.capabilities),
            "programs": list(snapshot.programs),
            "native_backends": list(snapshot.native_backends),
            "observed_at_utc": snapshot.observed_at_utc,
            "snapshot": snapshot.to_dict(),
        }

    @staticmethod
    def _find(records: list[dict[str, Any]], schedule_id: str) -> dict[str, Any]:
        record = next(
            (item for item in records if item["schedule_id"] == schedule_id),
            None,
        )
        if record is None:
            raise KeyError(schedule_id)
        return record

    @staticmethod
    def _sort_queue(payload: dict[str, Any]) -> None:
        payload["queue"].sort(key=lambda item: (-int(item["priority"]), item["submitted_at_utc"]))

    @staticmethod
    def _routing_decision(
        payload: Mapping[str, Any],
        request: Mapping[str, Any],
    ):
        return route_host(
            payload["targets"],
            request=request,
            allocations=payload["allocations"],
        )

class NotificationCenter:
    """Persistent, dismissible notifications without modal interruptions."""

    def __init__(self, root: Path | str) -> None:
        state = Path(root).expanduser().resolve() / "state"
        self.path = state / "keymaker-notifications.json"
        self.preferences_path = state / "keymaker-notification-preferences.json"

    def preferences(self) -> dict[str, Any]:
        if not self.preferences_path.is_file():
            return {
                "schema": NOTIFICATION_PREFERENCES_SCHEMA,
                "enabled": True,
                "minimum_severity": "info",
                "kinds": {
                    "decision_required": True,
                    "job_failed": True,
                    "storage_pressure": True,
                    "branch_complete": True,
                    "session_complete": True,
                    "job_complete": True,
                },
            }
        payload = json.loads(self.preferences_path.read_text(encoding="utf-8"))
        if payload.get("schema") != NOTIFICATION_PREFERENCES_SCHEMA:
            raise ValueError("unsupported KEYMAKER notification preferences")
        return payload

    def configure(
        self,
        *,
        enabled: bool | None = None,
        minimum_severity: str | None = None,
        kinds: Mapping[str, bool] | None = None,
    ) -> dict[str, Any]:
        payload = self.preferences()
        if enabled is not None:
            payload["enabled"] = bool(enabled)
        if minimum_severity is not None:
            severity = str(minimum_severity).strip().casefold()
            if severity not in {"info", "warning", "error"}:
                raise ValueError("minimum notification severity must be info, warning or error")
            payload["minimum_severity"] = severity
        if kinds is not None:
            payload["kinds"].update({str(key): bool(value) for key, value in kinds.items()})
        _atomic_write(self.preferences_path, payload)
        return payload

    def snapshot(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {
                "schema": NOTIFICATION_SCHEMA,
                "notifications": [],
                "preferences": self.preferences(),
            }
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        if payload.get("schema") != NOTIFICATION_SCHEMA:
            raise ValueError("unsupported KEYMAKER notification schema")
        payload["preferences"] = self.preferences()
        return payload

    def emit(
        self,
        *,
        kind: str,
        title: str,
        message: str,
        target_menu: str,
        dedup_key: str,
        severity: str = "info",
    ) -> dict[str, Any]:
        preferences = self.preferences()
        severity_order = {"info": 0, "warning": 1, "error": 2}
        allowed = (
            preferences["enabled"]
            and preferences["kinds"].get(str(kind), True)
            and severity_order.get(str(severity), 0)
            >= severity_order[preferences["minimum_severity"]]
        )
        if not allowed:
            return {
                "schema": NOTIFICATION_SCHEMA,
                "kind": str(kind),
                "suppressed": True,
            }
        payload = self.snapshot()
        payload.pop("preferences", None)
        existing = next(
            (item for item in payload["notifications"] if item["dedup_key"] == dedup_key),
            None,
        )
        if existing is not None:
            return existing
        record = {
            "notification_id": uuid.uuid4().hex[:12],
            "kind": str(kind),
            "title": str(title),
            "message": str(message),
            "target_menu": str(target_menu),
            "severity": str(severity),
            "dedup_key": str(dedup_key),
            "read": False,
            "created_at_utc": _now(),
        }
        payload["notifications"].append(record)
        _atomic_write(self.path, payload)
        return record

    def acknowledge(self, notification_id: str) -> dict[str, Any]:
        payload = self.snapshot()
        record = next(
            (
                item
                for item in payload["notifications"]
                if item["notification_id"] == notification_id
            ),
            None,
        )
        if record is None:
            raise KeyError(notification_id)
        record.update(read=True, read_at_utc=_now())
        _atomic_write(self.path, payload)
        return record


__all__ = [
    "CHECKPOINT_SCHEMA",
    "DECISION_LEDGER_SCHEMA",
    "DecisionCheckpointManager",
    "DecisionLedger",
    "ResourceScheduler",
    "SCHEDULER_SCHEMA",
    "NOTIFICATION_SCHEMA",
    "NOTIFICATION_PREFERENCES_SCHEMA",
    "NotificationCenter",
]
