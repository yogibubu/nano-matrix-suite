"""Session lifecycle, execution and integrity services for KEYMAKER."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
from pathlib import Path
import secrets
import shutil
from typing import Any, Mapping, Sequence
import uuid

from matrix_core import (
    MatrixEnvironment,
    RemoteMachine,
    probe_remote_host_capabilities,
)

from .keymaker_governance import DecisionLedger
from .keymaker_operations import (
    atomic_json_write,
    configured_background_command,
    control_background_job,
    launch_background_job,
    read_background_job,
)


BATCH_SCHEMA = "matrix.keymaker.properties_batches.v1"
FORK_SCHEMA = "matrix.keymaker.session_fork.v1"
UNDO_SCHEMA = "matrix.keymaker.decision_undo.v1"
MIGRATION_SCHEMA = "matrix.keymaker.session_migration.v1"
STORAGE_SCHEMA = "matrix.keymaker.storage_report.v1"
REMOTE_SCHEMA = "matrix.keymaker.remote_nodes.v2"
PROFILE_DIFF_SCHEMA = "matrix.keymaker.profile_diff.v1"
CAPABILITY_CACHE_TTL_SECONDS = 3600
SIGNATURE_SCHEMA = "matrix.keymaker.signature.v1"
PROFILE_SIGNATURE_SCHEMA = "matrix.keymaker.profile_signature.v1"
ARCHIVE_INDEX_SCHEMA = "matrix.keymaker.session_archive_index.v1"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class PropertiesBatchExecutor:
    """Launch and control every branch of a prepared Properties batch."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root).expanduser().resolve()
        self.path = self.root / "state" / "keymaker-properties-batches.json"

    def snapshot(self, *, promote: bool = True) -> dict[str, Any]:
        payload = self._read()
        changed = False
        for batch in payload["batches"]:
            for child in batch["children"]:
                status_path = Path(str(child.get("status_path", "")))
                if status_path.is_file():
                    current = read_background_job(status_path)
                    if child.get("status") != current.get("status"):
                        changed = True
                    child.update(
                        status=current.get("status", child.get("status")),
                        progress_current=current.get("progress_current", 0),
                        progress_total=current.get("progress_total", 0),
                        progress_detail=current.get("progress_detail", ""),
                        job_id=current.get("job_id", ""),
                    )
            if promote and batch.get("status") in {"queued", "running"}:
                if self._promote(batch):
                    changed = True
            statuses = {str(item["status"]) for item in batch["children"]}
            new_status = (
                "failed"
                if "failed" in statuses
                else "cancelled"
                if statuses and statuses <= {"complete", "cancelled"} and "cancelled" in statuses
                else "complete"
                if statuses == {"complete"}
                else "running"
                if statuses.intersection({"running", "paused"})
                else "queued"
            )
            if batch.get("status") != new_status:
                batch["status"] = new_status
                changed = True
        if changed:
            atomic_json_write(self.path, payload)
        return payload

    def register(self, request_path: Path | str) -> dict[str, Any]:
        request = json.loads(Path(request_path).read_text(encoding="utf-8"))
        if request.get("schema") != "matrix.keymaker.properties_batch.v1":
            raise ValueError("unsupported Properties batch request")
        payload = self._read()
        existing = next(
            (
                item
                for item in payload["batches"]
                if item["request_path"] == str(Path(request_path).resolve())
            ),
            None,
        )
        if existing is not None:
            return existing
        batch_id = uuid.uuid4().hex[:12]
        record = {
            "batch_id": batch_id,
            "request_path": str(Path(request_path).resolve()),
            "created_at_utc": utc_now(),
            "status": "prepared",
            "max_parallel": 1,
            "children": [
                {
                    "branch": str(item["branch"]),
                    "owner": str(item["owner"]),
                    "action": str(item["action"]),
                    "status": "prepared",
                    "progress_current": 0,
                    "progress_total": 0,
                }
                for item in request["children"]
            ],
        }
        payload["batches"].append(record)
        atomic_json_write(self.path, payload)
        return record

    def launch(
        self,
        batch_id: str,
        *,
        commands: Mapping[str, Sequence[str]] | None = None,
        max_parallel: int = 2,
    ) -> dict[str, Any]:
        payload = self._read()
        batch = self._find(payload, batch_id)
        request = json.loads(Path(batch["request_path"]).read_text(encoding="utf-8"))
        batch["max_parallel"] = max(1, int(max_parallel))
        command_map = dict(commands or {})
        base = Path(batch["request_path"]).parent
        for child in batch["children"]:
            branch = str(child["branch"])
            child_dir = base / branch
            child_dir.mkdir(parents=True, exist_ok=True)
            child_request_path = child_dir / "request.json"
            result_path = child_dir / "result.json"
            child_request = {
                "schema": "matrix.keymaker.menu_request.v1",
                "contract_schema": "matrix.keymaker.menu_contract.v1",
                "pipeline_schema": "matrix.keymaker.five_menu_pipeline.v1",
                "menu": "prediction_assignment",
                "owner": child["owner"],
                "action": child["action"],
                "attempt": 1,
                "created_at_utc": utc_now(),
                "inputs": request["shared_inputs"],
                "species": [],
                "options": {
                    **dict(request.get("shared_options", {})),
                    "branch": branch,
                    "batch_id": batch_id,
                },
                "tool_versions": {},
                "expected_result": str(result_path),
                "restart_of": None,
            }
            atomic_json_write(child_request_path, child_request)
            resolved = tuple(str(value) for value in command_map.get(branch, ()))
            if not resolved:
                resolved = configured_background_command(
                    "prediction_assignment", str(child["action"])
                )
            child.update(
                request_path=str(child_request_path),
                expected_result=str(result_path),
                command=list(resolved),
                status="queued",
            )
        batch["status"] = "queued"
        self._promote(batch)
        atomic_json_write(self.path, payload)
        return batch

    def control(self, batch_id: str, branch: str, action: str) -> dict[str, Any]:
        payload = self._read()
        batch = self._find(payload, batch_id)
        child = next(
            (item for item in batch["children"] if item["branch"] == branch),
            None,
        )
        if child is None:
            raise KeyError(branch)
        status_path = Path(str(child.get("status_path", "")))
        if action == "cancel" and child["status"] == "queued":
            child.update(status="cancelled", progress_detail="cancelled before launch")
        else:
            if not status_path.is_file():
                raise ValueError("batch child has no controllable job")
            result = control_background_job(status_path, action)
            child.update(
                status=result["status"],
                progress_detail=result.get("progress_detail", ""),
            )
        self._promote(batch)
        atomic_json_write(self.path, payload)
        return batch

    def _promote(self, batch: dict[str, Any]) -> bool:
        active = sum(item["status"] in {"running", "paused"} for item in batch["children"])
        changed = False
        for child in batch["children"]:
            if active >= int(batch.get("max_parallel", 1)):
                break
            if child["status"] != "queued":
                continue
            job = launch_background_job(child["request_path"], child["command"])
            child.update(
                status="running",
                status_path=str(Path(child["request_path"]).with_name("background-job.json")),
                job_id=job["job_id"],
                progress_detail=job.get("progress_detail", ""),
            )
            active += 1
            changed = True
        return changed

    def _read(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {"schema": BATCH_SCHEMA, "batches": []}
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        if payload.get("schema") != BATCH_SCHEMA:
            raise ValueError("unsupported Properties batch registry")
        return payload

    @staticmethod
    def _find(payload: Mapping[str, Any], batch_id: str) -> dict[str, Any]:
        item = next(
            (value for value in payload["batches"] if value["batch_id"] == batch_id),
            None,
        )
        if item is None:
            raise KeyError(batch_id)
        return item


class SessionForkManager:
    """Fork session control state while retaining content-addressed artifacts."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root).expanduser().resolve()

    def fork(
        self,
        destination: Path | str,
        *,
        checkpoint_id: str = "",
        label: str = "",
    ) -> dict[str, Any]:
        target = Path(destination).expanduser().resolve()
        if target == self.root or self.root in target.parents:
            raise ValueError("session fork destination must be outside the source session")
        if target.exists() and any(target.iterdir()):
            raise FileExistsError("session fork destination is not empty")
        state_target = target / "state"
        state_target.mkdir(parents=True, exist_ok=True)
        for source in (self.root / "state").glob("*"):
            if source.is_file():
                shutil.copy2(source, state_target / source.name)
        manifest = {
            "schema": FORK_SCHEMA,
            "fork_id": uuid.uuid4().hex[:12],
            "source_root": str(self.root),
            "destination_root": str(target),
            "checkpoint_id": str(checkpoint_id),
            "label": str(label),
            "created_at_utc": utc_now(),
            "artifact_policy": "content-addressed references retained",
        }
        atomic_json_write(target / "keymaker-fork.json", manifest)
        return manifest


class DecisionUndoManager:
    """Append reversible overlays without rewriting the decision ledger."""

    def __init__(self, root: Path | str, ledger: DecisionLedger) -> None:
        self.path = Path(root).expanduser().resolve() / "state" / "keymaker-undo.json"
        self.ledger = ledger

    def snapshot(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {"schema": UNDO_SCHEMA, "undone": [], "redo": []}
        return json.loads(self.path.read_text(encoding="utf-8"))

    def undo(self, decision_id: str = "") -> dict[str, Any]:
        payload = self.snapshot()
        active = [
            item
            for item in self.ledger.records()
            if item["decision_id"] not in payload["undone"]
            and item["decision_type"] not in {"decision_undo", "decision_redo"}
        ]
        target = (
            next(
                (item for item in reversed(active) if item["decision_id"] == decision_id),
                None,
            )
            if decision_id
            else (active[-1] if active else None)
        )
        if target is None:
            raise ValueError("no reversible decision found")
        payload["undone"].append(target["decision_id"])
        payload["redo"] = [
            target["decision_id"],
            *[item for item in payload["redo"] if item != target["decision_id"]],
        ]
        atomic_json_write(self.path, payload)
        self.ledger.append(
            decision_type="decision_undo",
            selection={"decision_id": target["decision_id"]},
            rationale="decision disabled by explicit user undo",
        )
        return {"target": target, **payload}

    def redo(self) -> dict[str, Any]:
        payload = self.snapshot()
        if not payload["redo"]:
            raise ValueError("no decision is available for redo")
        decision_id = payload["redo"].pop(0)
        payload["undone"] = [item for item in payload["undone"] if item != decision_id]
        atomic_json_write(self.path, payload)
        self.ledger.append(
            decision_type="decision_redo",
            selection={"decision_id": decision_id},
            rationale="decision restored by explicit user redo",
        )
        target = next(item for item in self.ledger.records() if item["decision_id"] == decision_id)
        return {"target": target, **payload}


class SessionMigrator:
    """Backup and upgrade historical five-menu state with an audit report."""

    CURRENT_SCHEMA = "matrix.keymaker.five_menu_pipeline.v1"

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root).expanduser().resolve()
        self.state_path = self.root / "state" / "keymaker-five-menu.json"

    def inspect(self) -> dict[str, Any]:
        if not self.state_path.is_file():
            return {
                "schema": MIGRATION_SCHEMA,
                "required": False,
                "reason": "no five-menu state",
            }
        payload = json.loads(self.state_path.read_text(encoding="utf-8"))
        source = str(payload.get("schema", "legacy-unversioned"))
        menus = dict(payload.get("menus", {}))
        legacy_menu_layout = (
            "properties" in menus or "prediction_assignment" not in menus
        )
        return {
            "schema": MIGRATION_SCHEMA,
            "source_schema": source,
            "target_schema": self.CURRENT_SCHEMA,
            "required": source != self.CURRENT_SCHEMA or legacy_menu_layout,
            "legacy_menu_layout": legacy_menu_layout,
        }

    def migrate(self) -> dict[str, Any]:
        report = self.inspect()
        if not report.get("required"):
            return {**report, "migrated": False, "changes": []}
        payload = json.loads(self.state_path.read_text(encoding="utf-8"))
        backup = self.state_path.with_suffix(
            f".backup-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
        )
        shutil.copy2(self.state_path, backup)
        changes = []
        payload["schema"] = self.CURRENT_SCHEMA
        for key, default in (
            ("active_menu", "input"),
            ("species", []),
            ("seed_funnel", {}),
            ("presentation", {}),
        ):
            if key not in payload:
                payload[key] = default
                changes.append(f"added {key}")
        menus = payload.setdefault("menus", {})
        if "prediction_assignment" not in menus and "properties" in menus:
            menus["prediction_assignment"] = menus.pop("properties")
            changes.append("renamed properties menu to prediction_assignment")
        if payload.get("active_menu") == "properties":
            payload["active_menu"] = "prediction_assignment"
            changes.append("renamed active properties menu to prediction_assignment")
        for menu in (
            "input",
            "perception",
            "exploration",
            "exploitation",
            "prediction_assignment",
        ):
            if menu not in menus:
                menus[menu] = {
                    "status": "not_started",
                    "inputs": [],
                    "outputs": [],
                    "message": "",
                    "readiness": {},
                    "request_path": "",
                    "result_path": "",
                    "attempts": 0,
                }
                changes.append(f"added menu {menu}")
        atomic_json_write(self.state_path, payload)
        result = {
            **report,
            "migrated": True,
            "backup_path": str(backup),
            "changes": changes,
            "completed_at_utc": utc_now(),
        }
        atomic_json_write(self.root / "state" / "keymaker-last-migration.json", result)
        return result


class StorageManager:
    """Report quota pressure and move regenerable files to recoverable trash."""

    REGENERABLE_NAMES = {
        "dry-run.json",
        "background-job.log",
        "visual-quality.json",
    }

    def _classify(self, path: Path) -> tuple[str, bool]:
        """Classify storage without ever treating validated data as disposable."""
        relative = path.relative_to(self.root).parts
        lowered = {part.casefold() for part in relative}
        if path.name in self.REGENERABLE_NAMES or path.suffix in {".tmp", ".log"} or "thumbnail" in path.name.casefold():
            return "temporary", True
        if lowered & {"cache", ".cache", "keymaker-cache"}:
            return "cache", True
        if lowered & {"tests", "test", "preliminary", "failed"}:
            return "test-artifact", True
        if lowered & {"library", "libraries", "validated", "lcb26", "l1-aminoacids", "artifacts"}:
            return "validated-scientific", False
        return "project-essential", False

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root).expanduser().resolve()

    def report(self, quota_gb: float = 20.0) -> dict[str, Any]:
        files = [path for path in self.root.rglob("*") if path.is_file()]
        rows = []
        total = 0
        regenerable = 0
        for path in files:
            size = path.stat().st_size
            total += size
            data_class, can_regenerate = self._classify(path)
            if can_regenerate:
                regenerable += size
            rows.append(
                {
                    "path": str(path),
                    "size_bytes": size,
                    "class": "regenerable" if can_regenerate else "essential",
                    "data_class": data_class,
                }
            )
        candidates = [item for item in rows if item["class"] == "regenerable"]
        token = hashlib.sha256(json.dumps(candidates, sort_keys=True).encode()).hexdigest()[:16]
        quota = max(0.1, float(quota_gb)) * 1024**3
        return {
            "schema": STORAGE_SCHEMA,
            "root": str(self.root),
            "quota_gb": float(quota_gb),
            "used_bytes": total,
            "usage_fraction": total / quota,
            "regenerable_bytes": regenerable,
            "candidate_count": len(candidates),
            "confirmation_token": token,
            "largest": sorted(rows, key=lambda item: item["size_bytes"], reverse=True)[:20],
        }

    def cleanup(self, confirmation_token: str, quota_gb: float = 20.0) -> dict[str, Any]:
        report = self.report(quota_gb)
        if not confirmation_token or confirmation_token != report["confirmation_token"]:
            raise ValueError("storage cleanup requires the current confirmation token")
        trash = (
            self.root / ".keymaker-trash" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        )
        moved = []
        for path in [item["path"] for item in report["largest"] if item["class"] == "regenerable"]:
            source = Path(path)
            if not source.is_file() or ".keymaker-trash" in source.parts:
                continue
            destination = trash / source.relative_to(self.root)
            destination.parent.mkdir(parents=True, exist_ok=True)
            source.replace(destination)
            moved.append({"from": str(source), "to": str(destination)})
        return {**report, "moved": moved, "trash": str(trash), "recoverable": True}


class RemoteNodeMonitor:
    """Refresh cached, read-only capability snapshots for every configured node."""

    def __init__(
        self,
        root: Path | str,
        *,
        profile: MatrixEnvironment | None = None,
    ) -> None:
        self.path = Path(root).expanduser().resolve() / "state" / "keymaker-remotes.json"
        self.profile = profile

    def snapshot(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {"schema": REMOTE_SCHEMA, "nodes": [], "cache": capability_cache_status({})}
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        if payload.get("schema") != REMOTE_SCHEMA:
            return {"schema": REMOTE_SCHEMA, "nodes": [], "cache": capability_cache_status({})}
        payload["cache"] = capability_cache_status(payload)
        return payload

    def refresh(self) -> dict[str, Any]:
        nodes = [self._probe(machine) for machine in self._configured_machines()]
        refreshed = utc_now()
        payload = {
            "schema": REMOTE_SCHEMA,
            "refreshed_at_utc": refreshed,
            "expires_at_utc": (
                datetime.fromisoformat(refreshed) + timedelta(seconds=CAPABILITY_CACHE_TTL_SECONDS)
            ).isoformat(),
            "nodes": nodes,
        }
        atomic_json_write(self.path, payload)
        return payload

    @staticmethod
    def _probe(machine: RemoteMachine) -> dict[str, Any]:
        snapshot = probe_remote_host_capabilities(machine).to_dict()
        snapshot["profile_contract"] = remote_profile_contract(machine)
        return snapshot

    def _configured_machines(self) -> tuple[RemoteMachine, ...]:
        if self.profile is None:
            return ()
        return tuple(machine for machine in self.profile.remote_machines if machine.enabled)


def capability_cache_status(
    snapshot: Mapping[str, Any], *, now: datetime | None = None
) -> dict[str, Any]:
    """Classify a remote capability snapshot without probing or mutating nodes."""
    refreshed = str(snapshot.get("refreshed_at_utc", "")).strip()
    expires = str(snapshot.get("expires_at_utc", "")).strip()
    if not refreshed or not expires:
        return {"status": "missing", "fresh": False, "ttl_seconds": CAPABILITY_CACHE_TTL_SECONDS}
    current = now or datetime.now(timezone.utc)
    try:
        expiry = datetime.fromisoformat(expires)
    except ValueError:
        return {"status": "invalid", "fresh": False, "ttl_seconds": CAPABILITY_CACHE_TTL_SECONDS}
    fresh = current < expiry
    return {
        "status": "fresh" if fresh else "expired",
        "fresh": fresh,
        "refreshed_at_utc": refreshed,
        "expires_at_utc": expires,
        "ttl_seconds": CAPABILITY_CACHE_TTL_SECONDS,
    }


def remote_profile_contract(machine: RemoteMachine) -> dict[str, Any]:
    """Return the reviewable, non-secret configuration expected on one node."""
    return {
        "name": machine.name,
        "host": machine.host,
        "remote_root": machine.remote_root,
        "qm_root": machine.qm_root,
        "runtime_venv": machine.runtime_venv,
        "runtime_config_dir": machine.runtime_config_dir,
        "expected_operating_system": machine.expected_operating_system,
        "expected_architecture": machine.expected_architecture,
        "expected_python_abi": machine.expected_python_abi,
        "engines": list(machine.engines),
        "requires_vpn": machine.requires_vpn,
    }


def compare_profile_contracts(
    expected: Mapping[str, Any], observed: Mapping[str, Any]
) -> dict[str, Any]:
    """Compare two profile contracts without changing either configuration."""
    keys = sorted(set(expected) | set(observed))
    differences = [
        {
            "key": key,
            "expected": expected.get(key),
            "observed": observed.get(key),
        }
        for key in keys
        if expected.get(key) != observed.get(key)
    ]
    return {
        "schema": PROFILE_DIFF_SCHEMA,
        "match": not differences,
        "differences": differences,
        "action": "none" if not differences else "review_and_approve_before_sync",
    }


class ManifestSigner:
    """HMAC-sign and verify local manifests and exported archives."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root).expanduser().resolve()
        self.key_path = self.root / "state" / "keymaker-signing.key"

    def sign(self, path: Path | str) -> dict[str, Any]:
        source = Path(path).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        key = self._key()
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        signature = hmac.new(key, source.read_bytes(), hashlib.sha256).hexdigest()
        payload = {
            "schema": SIGNATURE_SCHEMA,
            "path": str(source),
            "sha256": digest,
            "algorithm": "HMAC-SHA256",
            "key_id": hashlib.sha256(key).hexdigest()[:16],
            "signature": signature,
            "signed_at_utc": utc_now(),
        }
        target = source.with_suffix(source.suffix + ".signature.json")
        atomic_json_write(target, payload)
        return {**payload, "signature_path": str(target)}

    def verify(self, path: Path | str, signature_path: Path | str = "") -> dict[str, Any]:
        source = Path(path).expanduser().resolve()
        target = (
            Path(signature_path).expanduser().resolve()
            if str(signature_path)
            else source.with_suffix(source.suffix + ".signature.json")
        )
        payload = json.loads(target.read_text(encoding="utf-8"))
        expected = hmac.new(self._key(), source.read_bytes(), hashlib.sha256).hexdigest()
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        return {
            **payload,
            "valid": hmac.compare_digest(expected, str(payload.get("signature", "")))
            and hmac.compare_digest(digest, str(payload.get("sha256", ""))),
            "verified_at_utc": utc_now(),
        }

    def sign_profile_contract(self, contract: Mapping[str, Any]) -> dict[str, Any]:
        """Sign a canonical machine profile without writing or syncing it."""
        encoded = json.dumps(dict(contract), sort_keys=True, separators=(",", ":")).encode()
        key = self._key()
        return {
            "schema": PROFILE_SIGNATURE_SCHEMA,
            "profile": dict(contract),
            "sha256": hashlib.sha256(encoded).hexdigest(),
            "algorithm": "HMAC-SHA256",
            "key_id": hashlib.sha256(key).hexdigest()[:16],
            "signature": hmac.new(key, encoded, hashlib.sha256).hexdigest(),
            "signed_at_utc": utc_now(),
        }

    def verify_profile_contract(self, signed: Mapping[str, Any]) -> dict[str, Any]:
        """Verify a signed profile contract and report drift without mutation."""
        contract = dict(signed.get("profile", {}))
        encoded = json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()
        key = self._key()
        digest = hashlib.sha256(encoded).hexdigest()
        expected = hmac.new(key, encoded, hashlib.sha256).hexdigest()
        return {
            **dict(signed),
            "valid": signed.get("schema") == PROFILE_SIGNATURE_SCHEMA
            and hmac.compare_digest(digest, str(signed.get("sha256", "")))
            and hmac.compare_digest(expected, str(signed.get("signature", ""))),
            "verified_at_utc": utc_now(),
        }

    def _key(self) -> bytes:
        if not self.key_path.is_file():
            self.key_path.parent.mkdir(parents=True, exist_ok=True)
            self.key_path.write_bytes(secrets.token_bytes(32))
            self.key_path.chmod(0o600)
        return self.key_path.read_bytes()


class SessionArchiveIndex:
    """Persistent searchable index for local, imported and forked sessions."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root).expanduser().resolve()
        self.path = self.root / "state" / "keymaker-session-index.json"

    def snapshot(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {"schema": ARCHIVE_INDEX_SCHEMA, "sessions": []}
        return json.loads(self.path.read_text(encoding="utf-8"))

    def add(
        self,
        session_root: Path | str,
        *,
        label: str = "",
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        target = Path(session_root).expanduser().resolve()
        values = dict(metadata or {})
        payload = self.snapshot()
        session_id = hashlib.sha256(str(target).encode()).hexdigest()[:12]
        record = {
            "session_id": session_id,
            "root": str(target),
            "label": str(label) or target.name,
            "molecule": str(values.get("molecule", "")),
            "formula": str(values.get("formula", "")),
            "tools": sorted({str(value) for value in values.get("tools", [])}),
            "methods": sorted({str(value) for value in values.get("methods", [])}),
            "properties": sorted({str(value) for value in values.get("properties", [])}),
            "status": str(values.get("status", "available")),
            "thumbnail": str(values.get("thumbnail", "")),
            "updated_at_utc": utc_now(),
        }
        payload["sessions"] = [
            item for item in payload["sessions"] if item["session_id"] != session_id
        ] + [record]
        atomic_json_write(self.path, payload)
        return record

    def search(self, query: str = "", **filters: str) -> dict[str, Any]:
        text = str(query).casefold().strip()
        records = []
        for item in self.snapshot()["sessions"]:
            haystack = " ".join(
                str(value)
                for value in (
                    item["label"],
                    item["molecule"],
                    item["formula"],
                    *item["tools"],
                    *item["methods"],
                    *item["properties"],
                )
            ).casefold()
            if text and text not in haystack:
                continue
            if any(
                value and str(item.get(key, "")).casefold() != value.casefold()
                for key, value in filters.items()
            ):
                continue
            records.append(item)
        return {
            "schema": ARCHIVE_INDEX_SCHEMA,
            "query": query,
            "results": sorted(records, key=lambda item: item["updated_at_utc"], reverse=True),
        }


def unified_viewer_manifest(artifacts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Classify heterogeneous artifacts for one visual inspection surface."""

    categories = {
        "structure": {
            "system_geometry",
            "definitive_geometry",
            "validated_minimum",
            "semiexperimental_geometry",
            "structure_figure",
            "geometry_comparison",
        },
        "normal_mode": {
            "sonic_vector_plot",
            "sonic_soft_stiff_plot",
            "normal_mode",
            "frequencies",
        },
        "spectrum": {
            "spectrum_plot",
            "rotational_spectrum_plot",
            "excited_state_spectrum",
        },
        "reaction": {"reaction_profile", "rate_plot", "transition_state"},
    }
    views = []
    for item in artifacts:
        role = str(item.get("role", ""))
        category = next(
            (name for name, roles in categories.items() if role in roles),
            "other",
        )
        views.append(
            {
                "artifact_id": str(item.get("artifact_id", "")),
                "category": category,
                "role": role,
                "path": str(item.get("path", "")),
                "title": str(item.get("title", role.replace("_", " ").title())),
                "units": item.get("units", ""),
                "axes": item.get("axes", []),
                "alt_text": str(item.get("alt_text", item.get("title", role))),
            }
        )
    return {"schema": "matrix.keymaker.unified_viewer.v1", "views": views}


__all__ = [
    "DecisionUndoManager",
    "ManifestSigner",
    "PropertiesBatchExecutor",
    "RemoteNodeMonitor",
    "SessionArchiveIndex",
    "SessionForkManager",
    "SessionMigrator",
    "StorageManager",
    "unified_viewer_manifest",
]
