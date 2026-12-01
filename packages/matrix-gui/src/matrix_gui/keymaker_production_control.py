"""Production safeguards and reproducibility services for KEYMAKER sessions."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import stat
from statistics import median
import subprocess
import sys
from typing import Any, Mapping, Sequence
import uuid
import zipfile

from matrix_core import (
    promote_verified_download,
    rsync_download_command,
    sha256_file,
)

from .keymaker_operations import (
    atomic_json_write,
    control_background_job,
    dry_run_request,
    launch_background_job,
    read_background_job,
)


PREFLIGHT_SCHEMA = "matrix.keymaker.global_preflight.v1"
RECOVERY_SCHEMA = "matrix.keymaker.automatic_recovery.v1"
RUNTIME_SCHEMA = "matrix.keymaker.adaptive_runtime.v1"
VARIANT_COMPARISON_SCHEMA = "matrix.keymaker.visual_variant_comparison.v1"
CREDENTIAL_SCHEMA = "matrix.keymaker.credential_diagnostics.v1"
REPRODUCIBILITY_SCHEMA = "matrix.keymaker.reproducibility_package.v1"
DIFFERENTIAL_SCHEMA = "matrix.keymaker.differential_validation.v1"
REMOTE_TRANSFER_REGISTRY_SCHEMA = "matrix.keymaker.remote_transfers.v1"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON object required: {path}")
    return payload


class GlobalPreflight:
    """Validate the complete operational session before any long launch."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root).expanduser().resolve()
        self.path = self.root / "state" / "keymaker-global-preflight.json"

    def snapshot(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {"schema": PREFLIGHT_SCHEMA, "status": "not_run", "checks": []}
        return _read_json(self.path)

    def run(
        self,
        *,
        menus: Mapping[str, Mapping[str, Any]],
        registry_validation: Mapping[str, Any],
        decision_integrity: Mapping[str, Any],
        scheduler: Mapping[str, Any],
        storage: Mapping[str, Any],
    ) -> dict[str, Any]:
        checks: list[dict[str, Any]] = []

        def add(name: str, passed: bool, detail: str, blocking: bool = True) -> None:
            checks.append(
                {
                    "name": name,
                    "passed": bool(passed),
                    "blocking": bool(blocking),
                    "detail": detail,
                }
            )

        state_dir = self.root / "state"
        state_dir.mkdir(parents=True, exist_ok=True)
        add("session_writable", os.access(state_dir, os.W_OK), str(state_dir))
        add(
            "artifact_integrity",
            bool(registry_validation.get("valid", False)),
            f"{registry_validation.get('checked', 0)} artifact(s) checked",
        )
        add(
            "decision_integrity",
            bool(decision_integrity.get("valid", False)),
            f"{decision_integrity.get('count', 0)} decision record(s)",
        )
        targets = [
            item
            for item in scheduler.get("targets", [])
            if item.get("reachable") and item.get("qualified")
        ]
        add("execution_target", bool(targets), f"{len(targets)} qualified target(s)")
        usage = float(storage.get("usage_fraction", 0.0))
        add("disk_headroom", usage < 0.95, f"{usage:.1%} of configured quota")
        for menu, entry in menus.items():
            request_path = Path(str(entry.get("request_path", "")))
            if not request_path.is_file():
                continue
            try:
                report = dry_run_request(_read_json(request_path))
                add(
                    f"{menu}_request",
                    bool(report.get("ready", False)),
                    "; ".join(report.get("errors", [])) or "request ready",
                )
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                add(f"{menu}_request", False, str(exc))
        blockers = [item for item in checks if item["blocking"] and not item["passed"]]
        payload = {
            "schema": PREFLIGHT_SCHEMA,
            "status": "ready" if not blockers else "blocked",
            "ready": not blockers,
            "checked_at_utc": _now(),
            "checks": checks,
            "blockers": blockers,
        }
        atomic_json_write(self.path, payload)
        return payload


class AutomaticRecovery:
    """Audit persisted background jobs and identify the safe continuation."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root).expanduser().resolve()
        self.path = self.root / "state" / "keymaker-recovery.json"

    def audit(self) -> dict[str, Any]:
        records = []
        for status_path in sorted(self.root.rglob("background-job.json")):
            if ".keymaker-trash" in status_path.parts:
                continue
            try:
                job = read_background_job(status_path)
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                records.append(
                    {
                        "status_path": str(status_path),
                        "status": "invalid",
                        "recommended_action": "inspect",
                        "reason": str(exc),
                    }
                )
                continue
            request_path = Path(str(job.get("request", "")))
            if not request_path.is_file():
                records.append(
                    {
                        "job_id": job.get("job_id", ""),
                        "status": str(job.get("status", "unknown")),
                        "status_path": str(status_path),
                        "request_path": str(request_path),
                        "recommended_action": "inspect",
                        "reason": "background job request is missing",
                    }
                )
                continue
            try:
                request = _read_json(request_path)
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                records.append(
                    {
                        "job_id": job.get("job_id", ""),
                        "status": str(job.get("status", "unknown")),
                        "status_path": str(status_path),
                        "request_path": str(request_path),
                        "recommended_action": "inspect",
                        "reason": f"invalid background job request: {exc}",
                    }
                )
                continue
            expected = Path(str(request.get("expected_result", "")))
            status = str(job.get("status", "unknown"))
            result_integrity = _result_integrity(expected, request)
            if result_integrity["valid"] and status in {
                "complete",
                "failed",
                "interrupted",
            }:
                action = "reconcile"
            elif status in {"complete", "failed", "interrupted", "cancelled"}:
                action = "restart"
            elif status in {"running", "paused"}:
                action = "monitor"
            else:
                action = "none"
            records.append(
                {
                    "job_id": job.get("job_id", ""),
                    "menu": request.get("menu", ""),
                    "status": status,
                    "status_path": str(status_path),
                    "request_path": str(request_path),
                    "expected_result": str(expected) if str(expected) != "." else "",
                    "result_integrity": result_integrity,
                    "recommended_action": action,
                    "restart_checkpoint": request.get("restart_of")
                    or job.get("restart_of")
                    or job.get("job_id", ""),
                }
            )
        payload = {
            "schema": RECOVERY_SCHEMA,
            "audited_at_utc": _now(),
            "jobs": records,
            "attention_required": sum(
                item["recommended_action"] in {"restart", "inspect"} for item in records
            ),
            "reconcilable": sum(item["recommended_action"] == "reconcile" for item in records),
        }
        atomic_json_write(self.path, payload)
        return payload

    def snapshot(self) -> dict[str, Any]:
        return (
            _read_json(self.path)
            if self.path.is_file()
            else {"schema": RECOVERY_SCHEMA, "jobs": []}
        )


def _result_integrity(
    expected: Path,
    request: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate a persisted menu result before recommending reconciliation."""

    if str(expected) == "." or not expected.is_file():
        return {"valid": False, "reason": "expected result is missing"}
    try:
        payload = _read_json(expected)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return {"valid": False, "reason": f"expected result is invalid: {exc}"}
    declared = str(request.get("expected_result_sha256", "")).strip().casefold()
    actual = sha256_file(expected)
    if declared and declared != actual:
        return {
            "valid": False,
            "reason": "expected result checksum mismatch",
            "sha256": actual,
        }
    return {
        "valid": True,
        "schema": str(payload.get("schema", "")),
        "sha256": actual,
    }


class AdaptiveRuntimeEstimator:
    """Learn walltime corrections from completed jobs per action and target."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root).expanduser().resolve()
        self.path = self.root / "state" / "keymaker-runtime-history.json"

    def snapshot(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {"schema": RUNTIME_SCHEMA, "history": []}
        return _read_json(self.path)

    def observe(self, jobs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        payload = self.snapshot()
        known = {str(item["job_id"]) for item in payload["history"]}
        for job in jobs:
            job_id = str(job.get("job_id", ""))
            if (
                not job_id
                or job_id in known
                or job.get("status") != "complete"
                or not job.get("started_at_utc")
                or not job.get("finished_at_utc")
            ):
                continue
            started = datetime.fromisoformat(str(job["started_at_utc"]))
            finished = datetime.fromisoformat(str(job["finished_at_utc"]))
            request_path = Path(str(job.get("request", "")))
            request = _read_json(request_path) if request_path.is_file() else {}
            payload["history"].append(
                {
                    "job_id": job_id,
                    "action": str(request.get("action", "")),
                    "target": str(dict(request.get("execution_target", {})).get("name", "local")),
                    "system_size": int(dict(request.get("options", {})).get("system_size", 1)),
                    "walltime_seconds": max(0.001, (finished - started).total_seconds()),
                    "observed_at_utc": _now(),
                }
            )
            known.add(job_id)
        atomic_json_write(self.path, payload)
        return payload

    def estimate(
        self,
        *,
        action: str,
        target: str = "local",
        system_size: int = 1,
        fallback_seconds: float = 60.0,
    ) -> dict[str, Any]:
        matches = [
            item
            for item in self.snapshot()["history"]
            if item["action"] == action and item["target"] == target
        ]
        size = max(1, int(system_size))
        normalized = [
            float(item["walltime_seconds"]) / max(1, int(item["system_size"])) for item in matches
        ]
        seconds = median(normalized) * size if normalized else float(fallback_seconds)
        return {
            "schema": RUNTIME_SCHEMA,
            "action": action,
            "target": target,
            "system_size": size,
            "estimated_seconds": seconds,
            "sample_count": len(matches),
            "confidence": "calibrated" if len(matches) >= 3 else "provisional",
        }


class VisualVariantComparator:
    """Create a viewer-ready comparison contract for two KEYMAKER sessions."""

    def compare(self, left: Path | str, right: Path | str) -> dict[str, Any]:
        roots = [Path(value).expanduser().resolve() for value in (left, right)]
        states = [_read_json(root / "state" / "keymaker-five-menu.json") for root in roots]
        registries = [
            _read_json(root / "state" / "keymaker-artifacts.json")
            if (root / "state" / "keymaker-artifacts.json").is_file()
            else {"artifacts": []}
            for root in roots
        ]
        role_maps = [
            {str(item.get("role", "")): item for item in value.get("artifacts", [])}
            for value in registries
        ]
        roles = sorted(set(role_maps[0]) | set(role_maps[1]))
        artifacts = [
            {
                "role": role,
                "left": role_maps[0].get(role),
                "right": role_maps[1].get(role),
                "changed": role_maps[0].get(role, {}).get("sha256")
                != role_maps[1].get(role, {}).get("sha256"),
            }
            for role in roles
        ]
        for item in artifacts:
            role = item["role"].casefold()
            item["category"] = (
                "structure"
                if any(token in role for token in ("geometry", "structure", "minimum"))
                else "spectrum"
                if any(token in role for token in ("spectrum", "frequency", "raman", "uv"))
                else "property"
                if any(token in role for token in ("energy", "thermo", "constant", "rate"))
                else "other"
            )
            left_path = Path(str(dict(item["left"] or {}).get("path", "")))
            right_path = Path(str(dict(item["right"] or {}).get("path", "")))
            if left_path.suffix == ".json" and right_path.suffix == ".json":
                try:
                    left_values = _numeric_leaves(_read_json(left_path))
                    right_values = _numeric_leaves(_read_json(right_path))
                    item["numeric_deltas"] = [
                        {
                            "path": key,
                            "left": left_values[key],
                            "right": right_values[key],
                            "delta": right_values[key] - left_values[key],
                        }
                        for key in sorted(set(left_values) & set(right_values))
                    ]
                except (OSError, ValueError, json.JSONDecodeError):
                    item["numeric_deltas"] = []
        decisions = []
        for root in roots:
            path = root / "state" / "keymaker-decisions.jsonl"
            decisions.append(
                [
                    json.loads(line)
                    for line in path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                if path.is_file()
                else []
            )
        decision_signatures = [
            {
                (
                    str(item.get("decision_type", "")),
                    json.dumps(item.get("selection"), sort_keys=True),
                )
                for item in values
            }
            for values in decisions
        ]
        menus = [
            {
                "menu": menu,
                "left_status": states[0].get("menus", {}).get(menu, {}).get("status"),
                "right_status": states[1].get("menus", {}).get(menu, {}).get("status"),
            }
            for menu in (
                "input",
                "perception",
                "exploration",
                "exploitation",
                "prediction_assignment",
            )
        ]
        return {
            "schema": VARIANT_COMPARISON_SCHEMA,
            "left_root": str(roots[0]),
            "right_root": str(roots[1]),
            "menus": menus,
            "artifacts": artifacts,
            "changed_count": sum(item["changed"] for item in artifacts),
            "decision_counts": [len(values) for values in decisions],
            "decisions_only_left": len(decision_signatures[0] - decision_signatures[1]),
            "decisions_only_right": len(decision_signatures[1] - decision_signatures[0]),
        }


class CredentialDiagnostics:
    """Report credential readiness while never reading or persisting secret values."""

    VARIABLES = (
        "MATRIX_ORCA_LICENSE",
        "MOLPRO_KEY",
        "GAUSSIAN_EXEDIR",
    )

    def __init__(
        self,
        root: Path | str,
        environment: Mapping[str, str] | None = None,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.environment = os.environ if environment is None else environment
        self.path = self.root / "state" / "keymaker-credential-diagnostics.json"

    def inspect(self) -> dict[str, Any]:
        records = [
            {
                "name": name,
                "configured": bool(str(self.environment.get(name, "")).strip()),
                "value": "<redacted>" if self.environment.get(name) else "",
            }
            for name in self.VARIABLES
        ]
        ssh_dir = Path.home() / ".ssh"
        key_permissions = []
        if ssh_dir.is_dir():
            for path in ssh_dir.iterdir():
                if path.is_file() and not path.name.endswith(".pub"):
                    mode = stat.S_IMODE(path.stat().st_mode)
                    key_permissions.append(
                        {
                            "name": path.name,
                            "secure": mode & 0o077 == 0,
                            "mode": oct(mode),
                        }
                    )
        payload = {
            "schema": CREDENTIAL_SCHEMA,
            "inspected_at_utc": _now(),
            "credentials": records,
            "ssh_key_permissions": key_permissions,
            "secrets_persisted": False,
            "warnings": [
                f"insecure permissions on {item['name']}"
                for item in key_permissions
                if not item["secure"]
            ],
            "programs": [
                {
                    "name": name,
                    "available": shutil.which(name) is not None,
                    "path": str(Path(shutil.which(name)).resolve()) if shutil.which(name) else "",
                }
                for name in ("orca", "molpro", "g16", "psi4", "xtb", "avogadro2")
            ],
        }
        atomic_json_write(self.path, payload)
        return payload

    def snapshot(self) -> dict[str, Any]:
        return (
            _read_json(self.path)
            if self.path.is_file()
            else {"schema": CREDENTIAL_SCHEMA, "credentials": []}
        )


class ReproducibilityPackager:
    """Export the minimal auditable state needed to reproduce a session."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root).expanduser().resolve()

    def build(self, target: Path | str = "") -> dict[str, Any]:
        destination = (
            Path(target).expanduser().resolve()
            if str(target).strip()
            else self.root / "reports" / "keymaker-reproducibility.zip"
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        candidates = [
            path
            for path in self.root.rglob("*")
            if path.is_file()
            and ".keymaker-trash" not in path.parts
            and path != destination
            and (
                path.name.endswith(".json")
                or path.name.endswith(".jsonl")
                or path.name.endswith(".toml")
                or path.name.endswith(".xyz")
                or path.name.endswith(".smi")
            )
        ]
        records = [
            {
                "path": str(path.relative_to(self.root)),
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
            }
            for path in sorted(candidates)
        ]
        commands = []
        tool_versions = set()
        for path in candidates:
            if path.name == "background-job.json":
                payload = _read_json(path)
                commands.append(list(payload.get("command", [])))
            if path.name == "keymaker-artifacts.json":
                payload = _read_json(path)
                tool_versions.update(
                    str(item.get("tool_version", ""))
                    for item in payload.get("artifacts", [])
                    if item.get("tool_version")
                )
        manifest = {
            "schema": REPRODUCIBILITY_SCHEMA,
            "package_id": uuid.uuid4().hex[:12],
            "created_at_utc": _now(),
            "session_root": str(self.root),
            "files": records,
            "environment": {
                "python": os.sys.version.split()[0],
                "platform": os.sys.platform,
            },
            "commands": commands,
            "tool_versions": sorted(tool_versions),
            "secrets_included": False,
        }
        with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in candidates:
                archive.write(path, path.relative_to(self.root))
            archive.writestr(
                "reproducibility-manifest.json",
                json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            )
        return {
            **manifest,
            "path": str(destination),
            "sha256": sha256_file(destination),
        }


def _numeric_leaves(value: Any, prefix: str = "") -> dict[str, float]:
    leaves: dict[str, float] = {}
    if isinstance(value, Mapping):
        for key, item in value.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            leaves.update(_numeric_leaves(item, name))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            leaves.update(_numeric_leaves(item, f"{prefix}[{index}]"))
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        leaves[prefix] = float(value)
    return leaves


class DifferentialValidator:
    """Compare numeric results across versions with declared tolerances."""

    def validate(
        self,
        baseline: Path | str,
        candidate: Path | str,
        *,
        absolute_tolerance: float = 1.0e-8,
        relative_tolerance: float = 1.0e-6,
    ) -> dict[str, Any]:
        left = _numeric_leaves(_read_json(Path(baseline)))
        right = _numeric_leaves(_read_json(Path(candidate)))
        left_payload = _read_json(Path(baseline))
        right_payload = _read_json(Path(candidate))
        comparisons = []
        for key in sorted(set(left) & set(right)):
            absolute = abs(left[key] - right[key])
            scale = max(abs(left[key]), abs(right[key]), 1.0e-30)
            relative = absolute / scale
            comparisons.append(
                {
                    "path": key,
                    "baseline": left[key],
                    "candidate": right[key],
                    "absolute_delta": absolute,
                    "relative_delta": relative,
                    "within_tolerance": absolute <= absolute_tolerance
                    or relative <= relative_tolerance,
                }
            )
        missing = sorted(set(left) - set(right))
        added = sorted(set(right) - set(left))
        failures = [item for item in comparisons if not item["within_tolerance"]]
        schema_changed = left_payload.get("schema") != right_payload.get("schema")
        return {
            "schema": DIFFERENTIAL_SCHEMA,
            "valid": not failures and not missing and not schema_changed,
            "absolute_tolerance": float(absolute_tolerance),
            "relative_tolerance": float(relative_tolerance),
            "comparisons": comparisons,
            "failures": failures,
            "missing_numeric_fields": missing,
            "added_numeric_fields": added,
            "schema_changed": schema_changed,
            "baseline_schema": left_payload.get("schema"),
            "candidate_schema": right_payload.get("schema"),
        }


class RemoteTransferManager:
    """Launch resumable, checksum-verified remote downloads in the background."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root).expanduser().resolve()
        self.path = self.root / "state" / "keymaker-remote-transfers.json"

    def snapshot(self) -> dict[str, Any]:
        payload = (
            _read_json(self.path)
            if self.path.is_file()
            else {"schema": REMOTE_TRANSFER_REGISTRY_SCHEMA, "transfers": []}
        )
        changed = False
        for transfer in payload["transfers"]:
            status_path = Path(str(transfer.get("status_path", "")))
            if status_path.is_file():
                job = read_background_job(status_path)
                if transfer.get("status") != job.get("status"):
                    changed = True
                transfer.update(
                    status=job.get("status", transfer.get("status")),
                    progress_current=job.get("progress_current", 0),
                    progress_total=job.get("progress_total", 0),
                    progress_detail=job.get("progress_detail", ""),
                    job_id=job.get("job_id", ""),
                )
        if changed:
            atomic_json_write(self.path, payload)
        return payload

    def launch(
        self,
        *,
        host: str,
        remote_path: str,
        destination: Path | str,
        expected_sha256: str,
    ) -> dict[str, Any]:
        transfer_id = uuid.uuid4().hex[:12]
        run_dir = self.root / "keymaker-transfers" / transfer_id
        run_dir.mkdir(parents=True)
        target = Path(destination).expanduser().resolve()
        partial = target.with_suffix(target.suffix + ".partial")
        command = rsync_download_command(
            host=host,
            remote_path=remote_path,
            partial_path=partial,
        )
        result_path = run_dir / "transfer-result.json"
        request_path = run_dir / "request.json"
        request = {
            "schema": "matrix.keymaker.remote_transfer_request.v1",
            "transfer_id": transfer_id,
            "host": str(host),
            "remote_path": str(remote_path),
            "destination": str(target),
            "partial_path": str(partial),
            "expected_sha256": str(expected_sha256),
            "rsync_command": list(command),
            "expected_result": str(result_path),
            "created_at_utc": _now(),
        }
        atomic_json_write(request_path, request)
        job = launch_background_job(
            request_path,
            (
                sys.executable,
                "-m",
                "matrix_gui.keymaker_production_control",
                "transfer-worker",
                str(request_path),
            ),
        )
        payload = self.snapshot()
        payload["transfers"].append(
            {
                "transfer_id": transfer_id,
                "host": str(host),
                "remote_path": str(remote_path),
                "destination": str(target),
                "expected_sha256": str(expected_sha256),
                "request_path": str(request_path),
                "status_path": str(run_dir / "background-job.json"),
                "result_path": str(result_path),
                "status": job["status"],
                "job_id": job["job_id"],
            }
        )
        atomic_json_write(self.path, payload)
        return payload["transfers"][-1]

    def resume(self, transfer_id: str) -> dict[str, Any]:
        payload = self.snapshot()
        transfer = next(
            (item for item in payload["transfers"] if item["transfer_id"] == transfer_id),
            None,
        )
        if transfer is None:
            raise KeyError(transfer_id)
        job = control_background_job(transfer["status_path"], "restart")
        transfer.update(status=job["status"], job_id=job["job_id"])
        atomic_json_write(self.path, payload)
        return transfer


def _run_transfer_worker(request_path: Path) -> int:
    request = _read_json(request_path)
    print(
        'MATRIX_PROGRESS {"current": 0, "total": 2, "detail": "remote copy"}',
        flush=True,
    )
    completed = subprocess.run(
        tuple(str(value) for value in request["rsync_command"]),
        check=False,
    )
    if completed.returncode:
        print(f"rsync exited with {completed.returncode}", flush=True)
        return int(completed.returncode)
    print(
        'MATRIX_PROGRESS {"current": 1, "total": 2, "detail": "checksum"}',
        flush=True,
    )
    result = promote_verified_download(
        request["partial_path"],
        request["destination"],
        expected_sha256=request["expected_sha256"],
    )
    atomic_json_write(Path(request["expected_result"]), result)
    print(
        'MATRIX_PROGRESS {"current": 2, "total": 2, "detail": "verified"}',
        flush=True,
    )
    return 0


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    worker = subparsers.add_parser("transfer-worker")
    worker.add_argument("request", type=Path)
    args = parser.parse_args(argv)
    if args.command == "transfer-worker":
        return _run_transfer_worker(args.request)
    return 2


__all__ = [
    "AdaptiveRuntimeEstimator",
    "AutomaticRecovery",
    "CredentialDiagnostics",
    "DifferentialValidator",
    "GlobalPreflight",
    "ReproducibilityPackager",
    "RemoteTransferManager",
    "VisualVariantComparator",
]


if __name__ == "__main__":
    raise SystemExit(_main())
