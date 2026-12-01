"""Operational contracts for the five-menu KEYMAKER orchestrator."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Mapping, Sequence
import uuid
import zipfile

import numpy as np

from matrix_core import sha256_file
from matrix_chem import kabsch_align

from .atomic_io import atomic_json_write as _atomic_json_write


ARTIFACT_REGISTRY_SCHEMA = "matrix.keymaker.artifact_registry.v1"
MENU_CONTRACT_SCHEMA = "matrix.keymaker.menu_contract.v1"
DAG_SCHEMA = "matrix.keymaker.execution_dag.v1"
BACKGROUND_JOB_SCHEMA = "matrix.keymaker.background_job.v1"
QM_STATUS_SCHEMA = "matrix.keymaker.qm_status.v1"
QM_HEARTBEAT_TIMEOUT_SECONDS = 120
QM_TELEMETRY_SCHEMA = "matrix.keymaker.qm_telemetry.v1"
JOB_MIGRATION_SCHEMA = "matrix.keymaker.job_migration.v1"
JOB_MIGRATION_BUNDLE_SCHEMA = "matrix.keymaker.job_migration_bundle.v1"
FINAL_MANIFEST_SCHEMA = "matrix.keymaker.final_manifest.v1"
GRAPHIC_CONTRACT_SCHEMA = "matrix.keymaker.graphic_artifact.v2"
LEGACY_GRAPHIC_CONTRACT_SCHEMA = "matrix.keymaker.graphic_artifact.v1"
MOLDEN_ARTIFACT_SCHEMA = "matrix.keymaker.molden_artifact.v1"
GEOMETRY_COMPARISON_SCHEMA = "matrix.keymaker.geometry_comparison.v1"
PROGRESS_PREFIX = "MATRIX_PROGRESS "
TERMINAL_JOB_STATES = {"complete", "failed", "cancelled", "interrupted"}
NUMERICAL_THREAD_ENVIRONMENT_KEYS = (
    "OMP_NUM_THREADS",
    "OMP_THREAD_LIMIT",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "GOTO_NUM_THREADS",
)


def aggregate_keymaker_scientific_validation(*sources: object) -> dict[str, object]:
    """Collect common tool validation records into one KEYMAKER verdict."""

    records: list[dict[str, object]] = []

    def visit(value: object) -> None:
        if isinstance(value, Mapping):
            if value.get("schema") == "matrix.core.scientific_validation.v1":
                records.append(dict(value))
                return
            for item in value.values():
                visit(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)

    for source in sources:
        visit(source)
    unique: dict[str, dict[str, object]] = {}
    for record in records:
        key = json.dumps(record, sort_keys=True, separators=(",", ":"))
        unique[key] = record
    ordered = tuple(
        sorted(
            unique.values(),
            key=lambda item: (str(item.get("owner", "")), str(item.get("subject", ""))),
        )
    )
    failed = sum(str(item.get("status", "")).upper() != "PASS" for item in ordered)
    return {
        "schema": "matrix.keymaker.scientific_validation_summary.v1",
        "status": "FAIL" if failed else ("PASS" if ordered else "NOT_AVAILABLE"),
        "record_count": len(ordered),
        "passed_count": len(ordered) - failed,
        "failed_count": failed,
        "owners": sorted({str(item.get("owner", "")) for item in ordered}),
        "records": list(ordered),
    }


def _authorized_cpu_affinity(threads_per_process: int) -> tuple[str, ...]:
    """Return a Linux ``taskset`` prefix bounded by the authorized CPU count."""

    if os.name != "posix" or not hasattr(os, "sched_getaffinity"):
        return ()
    taskset = shutil.which("taskset")
    if not taskset:
        return ()
    available = sorted(os.sched_getaffinity(0))
    authorized = max(1, int(threads_per_process))
    if len(available) <= authorized:
        return ()
    cpu_list = ",".join(str(cpu) for cpu in available[:authorized])
    return (taskset, "--cpu-list", cpu_list)
LONG_ACTION_TOKENS = (
    "sample",
    "optimiz",
    "anharmonic",
    "transition_state",
    "search_ts",
    "excited_states",
    "fit_validate_zaff",
    "fit_semiexperimental",
    "wmsrot",
    "tunneling",
    "matched_ir_raman",
)
GRAPHIC_ROLES = {
    "structure_figure",
    "fragment_map",
    "symmetry_overlay",
    "cm5_map",
    "mayer_map",
    "sonic_vector_plot",
    "sonic_soft_stiff_plot",
    "cluster_plot",
    "medoid_image",
    "funnel_plot",
    "geometry_comparison",
    "spectrum_plot",
    "population_plot",
    "reaction_profile",
    "zaff_residual_plot",
    "rotational_spectrum_plot",
    "morpheus_fit_plot",
    "morpheus_uncertainty_plot",
}
STRUCTURE_GRAPHIC_ROLES = {
    "structure_figure",
    "fragment_map",
    "symmetry_overlay",
    "geometry_comparison",
    "medoid_image",
}
PORTABLE_GRAPHIC_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".svg", ".webp", ".gif", ".pdf"})


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json_write(path: Path, payload: Mapping[str, Any]) -> Path:
    return _atomic_json_write(path, payload, ensure_ascii=False)


def build_qm_status_snapshot(job: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize local and remote QM launcher records for the status window."""

    current = int(job.get("progress_current", 0) or 0)
    total = int(job.get("progress_total", 0) or 0)
    if current < 0 or total < 0 or (total and current > total):
        raise ValueError("QM progress counters are inconsistent")
    status = str(job.get("status", "unknown")).casefold()
    phase = str(job.get("phase", job.get("node_id", ""))).strip() or status
    execution = job.get("execution_target", {})
    if not isinstance(execution, Mapping):
        execution = {}
    heartbeat = str(job.get("heartbeat_at_utc", job.get("updated_at_utc", "")))
    heartbeat_state = "unknown"
    heartbeat_age = None
    if heartbeat:
        try:
            heartbeat_time = datetime.fromisoformat(heartbeat.replace("Z", "+00:00"))
            heartbeat_age = max(0.0, (datetime.now(timezone.utc) - heartbeat_time).total_seconds())
            heartbeat_state = "stale" if heartbeat_age > QM_HEARTBEAT_TIMEOUT_SECONDS else "fresh"
        except ValueError:
            heartbeat_state = "invalid"
    artifact_paths = {
        "input": str(job.get("request", "")),
        "log": str(job.get("log_path", "")),
        "checkpoint": str(job.get("checkpoint", job.get("checkpoint_path", ""))),
        "output": str(job.get("output", "")),
    }
    telemetry = read_qm_telemetry_tail(
        job.get("telemetry_path", "")
        or Path(str(job.get("log_path", ""))).parent / "matrix_qm_telemetry.jsonl"
    )
    artifact_availability = {
        name: {"path": path, "available": bool(path) and Path(path).expanduser().is_file()}
        for name, path in artifact_paths.items()
    }
    return {
        "schema": QM_STATUS_SCHEMA,
        "job_id": str(job.get("job_id", "")),
        "status": status,
        "operational_state": classify_qm_operational_state(job),
        "phase": phase,
        "backend": str(job.get("backend", job.get("program", ""))),
        "method": str(job.get("method", "")),
        "basis": str(job.get("basis", "")),
        "charge": job.get("charge"),
        "multiplicity": job.get("multiplicity"),
        "execution_target": dict(execution),
        "remote_monitor": {
            "host": str(job.get("remote_host", execution.get("host", ""))),
            "job_directory": str(job.get("remote_job_directory", "")),
            "state_path": str(job.get("remote_state_path", "")),
            "reconnectable": bool(job.get("remote_host") or execution.get("kind") == "remote"),
        },
        "provenance": {
            "request_sha256": str(job.get("job_migration_contract", {}).get("request_sha256", ""))
            if isinstance(job.get("job_migration_contract", {}), Mapping)
            else "",
            "tool_versions": dict(job.get("tool_versions", {}))
            if isinstance(job.get("tool_versions", {}), Mapping)
            else {},
            "contract_schema": str(job.get("job_migration_contract", {}).get("schema", ""))
            if isinstance(job.get("job_migration_contract", {}), Mapping)
            else "",
        },
        "resources": dict(job.get("resources", {}))
        if isinstance(job.get("resources", {}), Mapping)
        else {
            "cpu_cores": job.get("cpu_cores"),
            "memory_gb": job.get("memory_gb"),
        },
        "request_path": str(job.get("request", "")),
        "log_path": str(job.get("log_path", "")),
        "checkpoint_path": str(job.get("checkpoint", job.get("checkpoint_path", ""))),
        "scratch_path": str(job.get("scratch", job.get("scratch_dir", ""))),
        "progress": {
            "current": current,
            "total": total,
            "mode": "determinate" if total > 0 else "indeterminate",
            "detail": str(job.get("progress_detail", job.get("message", ""))),
        },
        "metrics": dict(job.get("metrics", {}))
        if isinstance(job.get("metrics", {}), Mapping)
        else {},
        "artifacts": dict(job.get("artifacts", {}))
        if isinstance(job.get("artifacts", {}), Mapping)
        else {},
        "artifact_availability": artifact_availability,
        "verification": {
            "declared": isinstance(job.get("verification"), Mapping),
            "valid": bool(job.get("verification", {}).get("valid"))
            if isinstance(job.get("verification"), Mapping)
            else False,
            "report": dict(job.get("verification", {}))
            if isinstance(job.get("verification"), Mapping)
            else {},
        },
        "events": [dict(item) for item in job.get("events", []) if isinstance(item, Mapping)][-50:],
        "telemetry": telemetry,
        "updated_at_utc": str(job.get("updated_at_utc", job.get("heartbeat_at_utc", ""))),
        "heartbeat_at_utc": str(job.get("heartbeat_at_utc", job.get("updated_at_utc", ""))),
        "heartbeat": {
            "state": heartbeat_state,
            "age_seconds": heartbeat_age,
            "timeout_seconds": QM_HEARTBEAT_TIMEOUT_SECONDS,
        },
    }


def validate_qm_telemetry(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate backend-emitted telemetry without interpreting its contents."""

    required = ("schema", "phase", "detail", "emitted_at_utc")
    missing = [key for key in required if not str(payload.get(key, "")).strip()]
    if payload.get("schema") != QM_TELEMETRY_SCHEMA:
        missing.append("supported schema")
    metrics = payload.get("metrics", {})
    if metrics is not None and not isinstance(metrics, Mapping):
        missing.append("metrics object")
    progress = payload.get("progress", {})
    if progress is not None and not isinstance(progress, Mapping):
        missing.append("progress object")
    return {"schema": QM_TELEMETRY_SCHEMA, "valid": not missing, "missing": missing}


def read_qm_telemetry_tail(
    path: Path | str,
    *,
    max_bytes: int = 32768,
    max_records: int = 50,
) -> dict[str, Any]:
    """Read backend lifecycle telemetry without interpreting its contents."""

    source = Path(path).expanduser().resolve()
    result: dict[str, Any] = {
        "path": str(source),
        "available": source.is_file(),
        "records": [],
        "invalid_records": 0,
        "truncated": False,
    }
    if not source.is_file():
        return result
    limit = max(1024, min(int(max_bytes), 262144))
    with source.open("rb") as stream:
        stream.seek(0, 2)
        size = stream.tell()
        stream.seek(max(0, size - limit))
        raw = stream.read(limit)
    result["truncated"] = size > limit
    for line in raw.decode("utf-8", errors="replace").splitlines()[-max(1, int(max_records)) :]:
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            result["invalid_records"] += 1
            continue
        if not isinstance(payload, Mapping) or not validate_qm_telemetry(payload)["valid"]:
            result["invalid_records"] += 1
            continue
        result["records"].append(dict(payload))
    return result


def read_job_log_tail(path: Path | str, *, max_bytes: int = 32768) -> dict[str, Any]:
    """Return an opaque log tail for display; Keymaker never parses its content."""

    source = Path(path).expanduser().resolve()
    if not source.is_file():
        return {"path": str(source), "available": False, "text": ""}
    limit = max(1024, min(int(max_bytes), 262144))
    with source.open("rb") as stream:
        stream.seek(0, 2)
        size = stream.tell()
        stream.seek(max(0, size - limit))
        text = stream.read(limit).decode("utf-8", errors="replace")
    return {"path": str(source), "available": True, "text": text, "truncated": size > limit}


def classify_qm_operational_state(job: Mapping[str, Any]) -> str:
    """Classify only lifecycle state; scientific meaning remains owner-defined."""

    status = str(job.get("status", "unknown")).casefold()
    if status == "complete":
        verification = job.get("verification")
        return (
            "complete_verified"
            if isinstance(verification, Mapping) and verification.get("valid") is True
            else "complete_unverified"
        )
    if status in {"queued", "starting", "running", "paused", "cancelled", "failed", "interrupted"}:
        return status
    return "unknown"


def inspect_molden_artifact(path: Path | str) -> dict[str, Any]:
    """Check that a Molden file contains real electronic-structure sections."""

    source = Path(path).expanduser().resolve()
    if not source.is_file():
        return {
            "schema": MOLDEN_ARTIFACT_SCHEMA,
            "valid": False,
            "path": str(source),
            "reason": "missing-file",
            "sections": [],
            "has_orbitals": False,
        }
    text = source.read_text(encoding="utf-8", errors="replace")
    sections = sorted(
        {
            line.strip()[1 : line.strip().find("]")].strip().casefold()
            for line in text.splitlines()
            if line.strip().startswith("[") and "]" in line
        }
    )
    required = {"molden format", "atoms", "mo"}
    present = set(sections)
    has_orbitals = "mo" in present and any(
        marker in text.casefold() for marker in (" ene=", " occ=", " spin=")
    )
    missing = sorted(required - present)
    if "mo" in present and not has_orbitals:
        missing.append("MO orbital records")
    return {
        "schema": MOLDEN_ARTIFACT_SCHEMA,
        "valid": not missing,
        "path": str(source),
        "reason": "valid" if not missing else "incomplete-electronic-data",
        "sections": sections,
        "missing": missing,
        "has_orbitals": has_orbitals,
    }


def compare_keymaker_geometries(
    reference_coordinates: Any,
    candidate_coordinates: Any,
    *,
    reference_artifact_id: str,
    candidate_artifact_id: str,
    atom_symbols: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Return a provenance-aware, atom-order-preserving Kabsch comparison."""

    reference = np.asarray(reference_coordinates, dtype=float)
    candidate = np.asarray(candidate_coordinates, dtype=float)
    if reference.shape != candidate.shape or reference.ndim != 2 or reference.shape[1] != 3:
        raise ValueError("geometry comparison requires equal (natoms, 3) coordinate arrays")
    if atom_symbols is not None and len(atom_symbols) != reference.shape[0]:
        raise ValueError("atom_symbols must match the geometry atom count")
    if not np.all(np.isfinite(reference)) or not np.all(np.isfinite(candidate)):
        raise ValueError("geometry comparison requires finite coordinates")
    aligned = kabsch_align(candidate, reference)
    raw_delta = candidate - reference
    aligned_delta = aligned - reference
    return {
        "schema": GEOMETRY_COMPARISON_SCHEMA,
        "reference_artifact_id": str(reference_artifact_id),
        "candidate_artifact_id": str(candidate_artifact_id),
        "atom_count": int(reference.shape[0]),
        "atom_symbols": list(atom_symbols) if atom_symbols is not None else [],
        "raw_rmsd_angstrom": float(np.sqrt(np.mean(raw_delta * raw_delta))),
        "aligned_rmsd_angstrom": float(np.sqrt(np.mean(aligned_delta * aligned_delta))),
        "aligned_max_displacement_angstrom": float(
            np.max(np.linalg.norm(aligned_delta, axis=1), initial=0.0)
        ),
    }


class ArtifactRegistry:
    """Content-addressed inventory shared by every KEYMAKER menu."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root).expanduser().resolve()
        self.path = self.root / "state" / "keymaker-artifacts.json"

    def snapshot(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {"schema": ARTIFACT_REGISTRY_SCHEMA, "artifacts": []}
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        if payload.get("schema") != ARTIFACT_REGISTRY_SCHEMA:
            raise ValueError("unsupported KEYMAKER artifact registry")
        return payload

    def register(
        self,
        artifact: Mapping[str, Any],
        *,
        producer: str,
        tool_version: str = "",
        dependencies: Sequence[str] = (),
    ) -> dict[str, Any]:
        record = dict(artifact)
        path_text = str(record.get("path", "")).strip()
        if not path_text:
            raise ValueError("registered artifacts require a path")
        path = Path(path_text).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"artifact does not exist: {path}")
        digest = sha256_file(path)
        artifact_id = str(record.get("artifact_id", "")).strip() or f"sha256:{digest}"
        entry = {
            **record,
            "artifact_id": artifact_id,
            "path": str(path),
            "sha256": digest,
            "size_bytes": path.stat().st_size,
            "producer": str(producer),
            "tool_version": str(tool_version),
            "dependencies": sorted({str(value) for value in dependencies if value}),
            "registered_at_utc": utc_now(),
        }
        payload = self.snapshot()
        artifacts = [
            item for item in payload["artifacts"] if item.get("artifact_id") != artifact_id
        ]
        artifacts.append(entry)
        payload["artifacts"] = sorted(artifacts, key=lambda item: str(item.get("artifact_id", "")))
        atomic_json_write(self.path, payload)
        return entry

    def validate(self) -> dict[str, Any]:
        checked = []
        for artifact in self.snapshot()["artifacts"]:
            path = Path(str(artifact["path"]))
            exists = path.is_file()
            checksum_matches = exists and sha256_file(path) == artifact.get("sha256")
            checked.append(
                {
                    "artifact_id": artifact["artifact_id"],
                    "exists": exists,
                    "checksum_matches": checksum_matches,
                    "valid": exists and checksum_matches,
                }
            )
        return {
            "valid": all(item["valid"] for item in checked),
            "artifacts": checked,
        }


def semantic_validate_artifacts(
    artifacts: Sequence[Mapping[str, Any]],
    *,
    species: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Validate identity, units and cross-artifact compatibility metadata."""

    issues: list[dict[str, str]] = []
    geometry_ids: set[str] = set()
    atom_counts: set[int] = set()
    for raw in artifacts:
        item = dict(raw)
        role = str(item.get("role", ""))
        path_text = str(item.get("path", "")).strip()
        if path_text and not Path(path_text).expanduser().is_file():
            issues.append({"severity": "error", "role": role, "message": "missing file"})
        units = item.get("units")
        if role in {"hessian", "frequencies", "energy", "rotational_constants"} and not units:
            issues.append({"severity": "error", "role": role, "message": "units are required"})
        geometry_id = str(item.get("geometry_id", "")).strip()
        if geometry_id:
            geometry_ids.add(geometry_id)
        if item.get("atom_count") is not None:
            atom_counts.add(int(item["atom_count"]))
        if item.get("multiplicity") is not None and int(item["multiplicity"]) < 1:
            issues.append({"severity": "error", "role": role, "message": "invalid multiplicity"})
        if role == "hessian" and not geometry_id:
            issues.append(
                {
                    "severity": "error",
                    "role": role,
                    "message": "Hessian must identify its geometry",
                }
            )
    if len(geometry_ids) > 1:
        issues.append(
            {
                "severity": "error",
                "role": "cross-artifact",
                "message": "artifacts refer to different geometries",
            }
        )
    if len(atom_counts) > 1:
        issues.append(
            {
                "severity": "error",
                "role": "cross-artifact",
                "message": "inconsistent atom counts",
            }
        )
    declared_units = sum(int(item.get("count", 0)) for item in species)
    if species and declared_units < 1:
        issues.append(
            {
                "severity": "error",
                "role": "species",
                "message": "empty molecular partition",
            }
        )
    return {
        "schema": "matrix.keymaker.semantic_validation.v1",
        "valid": not any(item["severity"] == "error" for item in issues),
        "issues": issues,
        "geometry_id": next(iter(geometry_ids), ""),
        "atom_count": next(iter(atom_counts), None),
        "molecular_units": declared_units,
    }


def menu_contract_schema() -> dict[str, Any]:
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": MENU_CONTRACT_SCHEMA,
        "type": "object",
        "required": [
            "schema",
            "menu",
            "owner",
            "action",
            "inputs",
            "options",
            "expected_result",
        ],
        "properties": {
            "schema": {"const": "matrix.keymaker.menu_request.v1"},
            "contract_schema": {"const": MENU_CONTRACT_SCHEMA},
            "menu": {
                "enum": [
                    "perception",
                    "exploration",
                    "exploitation",
                    "prediction_assignment",
                ]
            },
            "owner": {"type": "string", "minLength": 1},
            "action": {"type": "string", "minLength": 1},
            "inputs": {"type": "array"},
            "options": {"type": "object"},
            "expected_result": {"type": "string", "minLength": 1},
        },
    }


def graphic_artifact_contract_schema() -> dict[str, Any]:
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": GRAPHIC_CONTRACT_SCHEMA,
        "type": "object",
        "required": [
            "graphic_schema",
            "role",
            "path",
            "title",
            "producer",
            "source_artifact_ids",
            "molecular_context",
        ],
        "properties": {
            "graphic_schema": {"const": GRAPHIC_CONTRACT_SCHEMA},
            "role": {"enum": sorted(GRAPHIC_ROLES)},
            "path": {"type": "string", "minLength": 1},
            "title": {"type": "string", "minLength": 1},
            "caption": {"type": "string"},
            "producer": {"type": "string", "minLength": 1},
            "source_artifact_ids": {"type": "array", "items": {"type": "string"}},
            "annotations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["kind", "label"],
                    "properties": {
                        "kind": {
                            "enum": [
                                "symmetry",
                                "fragment",
                                "bond",
                                "atom_change",
                                "cm5",
                                "mayer",
                            ]
                        },
                        "label": {"type": "string", "minLength": 1},
                        "atom_indices": {
                            "type": "array",
                            "items": {"type": "integer", "minimum": 0},
                        },
                        "bond_indices": {
                            "type": "array",
                            "items": {"type": "integer", "minimum": 0},
                        },
                        "value": {},
                        "unit": {"type": "string"},
                        "color": {"type": "string"},
                    },
                },
            },
            "molecular_context": {
                "type": "object",
                "required": [
                    "geometry_id",
                    "charge",
                    "multiplicity",
                    "stereochemistry",
                    "geometry_level",
                ],
                "properties": {
                    "geometry_id": {"type": "string", "minLength": 1},
                    "charge": {"type": "integer"},
                    "multiplicity": {"type": "integer", "minimum": 1},
                    "stereochemistry": {"type": "string", "minLength": 1},
                    "geometry_level": {"type": "string", "minLength": 1},
                },
            },
            "axes": {"type": "array"},
            "uncertainty_encoding": {"type": "string"},
            "thumbnail_path": {"type": "string"},
            "alt_text": {"type": "string"},
            "palette": {"type": "string"},
            "print_safe": {"type": "boolean"},
        },
    }


def validate_graphic_artifact_contract(
    artifact: Mapping[str, Any],
) -> dict[str, Any]:
    item = dict(artifact)
    missing = [
        key
        for key in (
            "graphic_schema",
            "role",
            "path",
            "title",
            "producer",
            "source_artifact_ids",
        )
        if key not in item or item[key] == "" or item[key] is None
    ]
    if item.get("graphic_schema") not in {
        GRAPHIC_CONTRACT_SCHEMA,
        LEGACY_GRAPHIC_CONTRACT_SCHEMA,
    }:
        missing.append("supported graphic_schema")
    if item.get("role") not in GRAPHIC_ROLES:
        missing.append("standard graphic role")
    if not isinstance(item.get("source_artifact_ids", []), list):
        missing.append("source_artifact_ids array")
    annotations = item.get("annotations", [])
    if not isinstance(annotations, list):
        missing.append("annotations array")
    else:
        allowed_annotation_kinds = {"symmetry", "fragment", "bond", "atom_change", "cm5", "mayer"}
        for index, annotation in enumerate(annotations):
            if not isinstance(annotation, Mapping):
                missing.append(f"annotations[{index}] object")
                continue
            if annotation.get("kind") not in allowed_annotation_kinds:
                missing.append(f"annotations[{index}].kind")
            if not str(annotation.get("label", "")).strip():
                missing.append(f"annotations[{index}].label")
    context = item.get("molecular_context")
    if (
        item.get("graphic_schema") == GRAPHIC_CONTRACT_SCHEMA
        or item.get("role") in STRUCTURE_GRAPHIC_ROLES
    ):
        if not isinstance(context, Mapping):
            missing.append("molecular_context object")
        else:
            for key in (
                "geometry_id",
                "charge",
                "multiplicity",
                "stereochemistry",
                "geometry_level",
            ):
                if key not in context or context[key] in (None, ""):
                    missing.append(f"molecular_context.{key}")
            if context.get("multiplicity") is not None:
                try:
                    if int(context["multiplicity"]) < 1:
                        missing.append("molecular_context.multiplicity")
                except (TypeError, ValueError):
                    missing.append("molecular_context.multiplicity")
    suffix = Path(str(item.get("path", ""))).suffix.casefold()
    if suffix not in PORTABLE_GRAPHIC_SUFFIXES:
        missing.append("supported graphical format")
    return {"valid": not missing, "missing": missing, "artifact": item}


def migrate_menu_request(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Upgrade an older request in memory without changing its scientific intent."""

    migrated = dict(payload)
    if migrated.get("schema") != "matrix.keymaker.menu_request.v1":
        raise ValueError("unsupported KEYMAKER menu request version")
    migrated.setdefault("contract_schema", MENU_CONTRACT_SCHEMA)
    migrated.setdefault("options", {})
    migrated.setdefault("species", [])
    migrated.setdefault("tool_versions", {})
    migrated.setdefault("migration_history", [])
    if not payload.get("contract_schema"):
        migrated["migration_history"] = [
            *migrated["migration_history"],
            {
                "from": "matrix.keymaker.menu_request.v1-legacy",
                "to": MENU_CONTRACT_SCHEMA,
            },
        ]
    return migrated


def validate_menu_request(payload: Mapping[str, Any]) -> dict[str, Any]:
    request = migrate_menu_request(payload)
    missing = [
        key
        for key in (
            "menu",
            "owner",
            "action",
            "inputs",
            "options",
            "expected_result",
        )
        if key not in request or request[key] == "" or request[key] is None
    ]
    if request.get("menu") not in {
        "perception",
        "exploration",
        "exploitation",
        "prediction_assignment",
    }:
        missing.append("supported menu")
    return {
        "valid": not missing,
        "missing": missing,
        "request": request,
    }


def request_fingerprint(payload: Mapping[str, Any]) -> str:
    normalized = {
        "menu": payload.get("menu"),
        "owner": payload.get("owner"),
        "action": payload.get("action"),
        "options": payload.get("options", {}),
        "species": payload.get("species", []),
        "inputs": [
            {
                "role": item.get("role"),
                "sha256": item.get("sha256"),
                "artifact_id": item.get("artifact_id"),
                "geometry_level": item.get("geometry_level"),
            }
            for item in payload.get("inputs", [])
        ],
        "tool_versions": payload.get("tool_versions", {}),
        "presentation_requirements": payload.get("presentation_requirements", {}),
    }
    encoded = json.dumps(normalized, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def execution_dag(
    menu: str,
    action: str,
    *,
    options: Mapping[str, object] | None = None,
) -> dict[str, Any]:
    from matrix_core import load_calculation_protocol_atlas

    atlas = load_calculation_protocol_atlas()
    protocol = atlas.resolve_keymaker_action(menu, action, options=options)
    templates = {
        "perception": (("smith-sonic", "SMITH", ()),)
        if action.startswith("smith.")
        else (("oracle-perception", "ORACLE", ()),),
        "exploration": (
            ("sampling", "SENTINEL/MIFUNE", ()),
            ("clustering", "CYPHER", ("sampling",)),
        ),
        "exploitation": (
            ("qm-optimize", "LINK/QM backend", ()),
            ("harmonic-hessian", "QM backend", ("qm-optimize",)),
            ("rrho-analysis", "MATRIX GF/ROVIB", ("harmonic-hessian",)),
        ),
        "prediction_assignment": (("prediction-assignment", _action_owner(action), ()),),
    }
    nodes = []
    for identifier, owner, dependencies in templates[menu]:
        long = menu in {"exploration", "exploitation"} or any(
            token in action for token in LONG_ACTION_TOKENS
        )
        nodes.append(
            {
                "id": identifier,
                "owner": owner,
                "dependencies": list(dependencies),
                "status": "pending",
                "execution_mode": "background" if long else "foreground",
                "long_running": long,
                "progress_current": 0,
                "progress_total": 0,
                "progress_detail": "",
            }
        )
    return {
        "schema": DAG_SCHEMA,
        "menu": menu,
        "action": action,
        "calculation_protocol": None if protocol is None else protocol.protocol_id,
        "calculation_protocol_atlas_sha256": atlas.sha256,
        "lifecycle": list(atlas.payload["lifecycle"]),
        "nodes": nodes,
    }


def step_presentation_policy() -> dict[str, Any]:
    """Declare what KEYMAKER shows automatically and what remains on demand."""

    return {
        "schema": "matrix.keymaker.presentation_policy.v1",
        "style": "visual_first",
        "text_budget": "labels, decisions and warnings only",
        "principle": (
            "images and plots for decisions, gates and outcomes; "
            "raw arrays, tables and extended text only on request"
        ),
        "menus": {
            "input": {
                "automatic": [
                    "interactive 3D molecular system",
                    "compact composition badges",
                ],
                "on_request": ["raw imported coordinates", "parser diagnostics"],
            },
            "perception": {
                "automatic": [
                    "fragment-coloured molecular image",
                    "symmetry-element overlay",
                    "CM5 charge and Mayer bond-order maps",
                    "definitive-geometry image",
                ],
                "on_request": [
                    "complete CM5 charge table",
                    "complete Mayer bond-order matrix",
                    "all synthons and electronic descriptors",
                ],
            },
            "exploration": {
                "automatic": [
                    "SONIC vector overlay before sampling",
                    "colour-coded soft/stiff SONIC map",
                    "live sampler and CYPHER progress plots",
                    "CYPHER medoid gallery with population and relative energy",
                ],
                "on_request": [
                    "full trajectory",
                    "all cluster members",
                    "distance matrix and clustering diagnostics",
                ],
                "gates": ["confirmed_soft_stiff_classification"],
            },
            "exploitation": {
                "automatic": [
                    "graphical seed funnel",
                    "imaginary-frequency warning cards",
                    "equivalent-minimum gallery",
                    "L0/L1/PL1 geometry comparison",
                ],
                "on_request": [
                    "complete optimization traces",
                    "Hessians and normal-mode vectors",
                    "all absolute energies and convergence diagnostics",
                ],
            },
            "prediction_assignment": {
                "automatic": [
                    "spectra and temperature-dependent plots",
                    "population and reaction-profile graphics",
                    "uncertainty bands and warning badges",
                    "ZAFF residual and transferability plots",
                    "WMS-Rot assigned stick spectrum",
                    "MORPHEUS observed-versus-calculated and uncertainty plots",
                ],
                "on_request": [
                    "partition-function components",
                    "normal-mode and excited-state overlap matrices",
                    "RRKM grids and master-equation diagnostics",
                    "ZAFF residuals and complete validation points",
                    "complete WMS-Rot line list and Hamiltonian input",
                    "MORPHEUS rank, influence, correlation and leave-one-out diagnostics",
                ],
            },
        },
    }


def dry_run_request(payload: Mapping[str, Any]) -> dict[str, Any]:
    contract = validate_menu_request(payload)
    request = contract["request"]
    validation = semantic_validate_artifacts(
        request.get("inputs", ()), species=request.get("species", ())
    )
    dag = execution_dag(
        str(request["menu"]),
        str(request["action"]),
        options=dict(request.get("options", {})),
    )
    missing = [
        str(item.get("path", ""))
        for item in request.get("inputs", ())
        if item.get("path") and not Path(str(item["path"])).expanduser().is_file()
    ]
    return {
        "schema": "matrix.keymaker.dry_run.v1",
        "ready": contract["valid"] and validation["valid"] and not missing,
        "contract_validation": {
            "valid": contract["valid"],
            "missing": contract["missing"],
        },
        "missing_paths": missing,
        "semantic_validation": validation,
        "dag": dag,
        "resource_policy": {
            "long_steps_in_background": True,
            "background_nodes": [node["id"] for node in dag["nodes"] if node["long_running"]],
            "estimates": [
                {
                    "node": node["id"],
                    "cpu_cores": int(request.get("options", {}).get("cpu_cores", 1)),
                    "memory_gb": float(
                        request.get("options", {}).get(
                            "memory_gb", 8.0 if node["long_running"] else 2.0
                        )
                    ),
                    "walltime_class": "long" if node["long_running"] else "short",
                }
                for node in dag["nodes"]
            ],
        },
        "expected_result": request["expected_result"],
    }


def _new_background_job(
    request: Path,
    request_payload: Mapping[str, Any],
    command: tuple[str, ...],
) -> tuple[Path, Path, tuple[str, ...], dict[str, Any]]:
    options = request_payload.get("options", {})
    if not isinstance(options, Mapping):
        options = {}
    execution_target = request_payload.get("execution_target", {})
    if not isinstance(execution_target, Mapping):
        execution_target = {}
    status = request.parent / "background-job.json"
    log = request.parent / "background-job.log"
    wrapper = (
        sys.executable,
        "-m",
        "matrix_gui.keymaker_operations",
        "run",
        str(request),
        str(status),
        str(log),
        "--",
        *command,
    )
    record = {
        "schema": BACKGROUND_JOB_SCHEMA,
        "job_id": uuid.uuid4().hex[:12],
        "attempt": 1,
        "request": str(request),
        "command": list(command),
        "execution_target": dict(execution_target),
        "backend": str(options.get("backend", options.get("provider", ""))),
        "scratch": str(options.get("scratch", options.get("scratch_dir", ""))),
        "checkpoint": str(options.get("checkpoint", options.get("checkpoint_path", ""))),
        "status": "queued",
        "progress_current": 0,
        "progress_total": 0,
        "progress_detail": "in coda",
        "phase": "queued",
        "events": [{"at_utc": utc_now(), "phase": "queued", "message": "Job queued"}],
        "heartbeat_at_utc": utc_now(),
        "log_path": str(log),
        "telemetry_path": str(request.parent / "matrix_qm_telemetry.jsonl"),
    }
    record["job_migration_contract"] = job_migration_contract(
        request,
        request_payload=request_payload,
        command=command,
        execution_target=execution_target,
        backend=record["backend"],
        scratch=record["scratch"],
        checkpoint=record["checkpoint"],
    )
    return status, log, wrapper, record


def _record_background_job_started(
    request: Path,
    request_payload: Mapping[str, Any],
    record: Mapping[str, Any],
) -> None:
    try:
        from .keymaker_governance import KeymakerEventLog

        event_root = Path(str(request_payload.get("project_root", ""))).expanduser()
        if not event_root.is_dir():
            event_root = request.parent
        KeymakerEventLog(event_root).append(
            event_type="job.started",
            payload={
                "job_id": record["job_id"],
                "request": str(request),
                "backend": record["backend"],
                "execution_target": record["execution_target"],
            },
        )
    except (OSError, RuntimeError, TypeError, ValueError):
        pass


def launch_background_job(
    request_path: Path | str,
    command: Sequence[str],
    *,
    authorization: object | None = None,
) -> dict[str, Any]:
    request = Path(request_path).expanduser().resolve()
    if not request.is_file():
        raise FileNotFoundError(request)
    parts = tuple(str(value) for value in command)
    if not parts:
        raise ValueError("background execution requires a tool command")
    request_payload = json.loads(request.read_text(encoding="utf-8"))
    if not isinstance(request_payload, dict):
        raise ValueError("Keymaker background request must be a JSON object")
    dag = request_payload.get("dag", {})
    protocol_id = str(
        request_payload.get("calculation_protocol", "")
        or (dag.get("calculation_protocol", "") if isinstance(dag, Mapping) else "")
    ).strip()
    environment: dict[str, str] = {}
    affinity_prefix: tuple[str, ...] = ()
    if protocol_id:
        from .calculation_gateway import AuthorizedGatewayEnvironment

        if not isinstance(authorization, AuthorizedGatewayEnvironment):
            raise PermissionError(
                "calculation-bearing background jobs require an exact gateway authorization"
            )
        authorization.validate_launch(
            protocol_id=protocol_id,
            command=parts,
            input_path=request,
            workdir=request.parent,
        )
        environment = authorization.as_environment()
        authorized_threads = str(
            authorization.launch_plan.resources.threads_per_process
        )
        environment.update(
            {key: authorized_threads for key in NUMERICAL_THREAD_ENVIRONMENT_KEYS}
        )
        environment["MATRIX_AUTHORIZED_THREADS_PER_PROCESS"] = authorized_threads
        affinity_prefix = _authorized_cpu_affinity(int(authorized_threads))
    elif authorization is not None:
        raise ValueError("a non-calculation background job cannot consume calculation authorization")
    status, _log, wrapper, record = _new_background_job(request, request_payload, parts)
    record["calculation_protocol"] = protocol_id
    if authorization is not None:
        record["authorized_plan_sha256"] = authorization.launch_plan.sha256
    atomic_json_write(status, record)
    _record_background_job_started(request, request_payload, record)
    process = subprocess.Popen(
        (*affinity_prefix, *wrapper),
        cwd=request.parent,
        env={**os.environ, **environment},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    record.update(
        {
            "status": "running",
            "pid": process.pid,
            "progress_detail": "avviato in background",
            "heartbeat_at_utc": utc_now(),
        }
    )
    atomic_json_write(status, record)
    return record


def job_migration_contract(
    request: Path,
    *,
    request_payload: Mapping[str, Any],
    command: Sequence[str],
    execution_target: Mapping[str, Any],
    backend: str,
    scratch: str,
    checkpoint: str,
) -> dict[str, Any]:
    """Describe the immutable inputs needed to resume or migrate one job."""
    return {
        "schema": JOB_MIGRATION_SCHEMA,
        "request_sha256": sha256_file(request),
        "request_path": str(request),
        "command": list(command),
        "execution_target": dict(execution_target),
        "backend": str(backend),
        "scratch": str(scratch),
        "checkpoint": str(checkpoint),
        "resume_supported": bool(checkpoint),
        "tool_versions": dict(request_payload.get("tool_versions", {})),
        "recovery_policy": "resume_from_checkpoint_or_restart_from_request",
    }


def export_job_migration(status_path: Path | str, destination: Path | str) -> dict[str, Any]:
    """Export one job for review and transfer without starting it."""
    status_file = Path(status_path).expanduser().resolve()
    target = Path(destination).expanduser().resolve()
    if target.exists():
        raise FileExistsError(f"migration bundle already exists: {target}")
    status = read_background_job(status_file)
    request = Path(str(status["request"])).resolve()
    if not request.is_file():
        raise FileNotFoundError(request)
    files = [status_file, request]
    log = Path(str(status.get("log_path", "")))
    if log.is_file():
        files.append(log.resolve())
    entries = [
        {"source": str(path), "archive": f"files/{index}-{path.name}", "sha256": sha256_file(path)}
        for index, path in enumerate(files)
    ]
    manifest = {
        "schema": JOB_MIGRATION_BUNDLE_SCHEMA,
        "created_at_utc": utc_now(),
        "job_id": status.get("job_id", ""),
        "job_migration_contract": status.get("job_migration_contract", {}),
        "entries": entries,
        "verification_required_before_start": True,
        "actions_started": False,
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for path, entry in zip(files, entries):
            archive.write(path, entry["archive"])
        archive.writestr("manifest.json", json.dumps(manifest, indent=2, sort_keys=True))
    return {**manifest, "bundle": str(target)}


def verify_job_migration(bundle: Path | str) -> dict[str, Any]:
    """Verify a migration bundle without extracting or executing it."""
    bundle_path = Path(bundle).expanduser().resolve()
    with zipfile.ZipFile(bundle_path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        if manifest.get("schema") != JOB_MIGRATION_BUNDLE_SCHEMA:
            raise ValueError("unsupported Keymaker migration bundle")
        failures = []
        for entry in manifest.get("entries", []):
            payload = archive.read(str(entry["archive"]))
            digest = hashlib.sha256(payload).hexdigest()
            if digest != str(entry.get("sha256", "")):
                failures.append(str(entry["archive"]))
    return {
        "schema": JOB_MIGRATION_BUNDLE_SCHEMA,
        "bundle": str(bundle_path),
        "job_id": manifest.get("job_id", ""),
        "valid": not failures,
        "checksum_failures": failures,
        "actions_started": False,
        "ready_for_review": not failures,
    }


def configured_background_command(
    menu: str,
    action: str,
    *,
    environment: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    values = os.environ if environment is None else environment
    action_key = re.sub(r"[^A-Z0-9]+", "_", action.upper()).strip("_")
    keys = (
        f"MATRIX_KEYMAKER_{action_key}_COMMAND",
        f"MATRIX_KEYMAKER_{menu.upper()}_COMMAND",
    )
    for key in keys:
        command = str(values.get(key, "")).strip()
        if command:
            return tuple(shlex.split(command))
    raise ValueError("no owning-tool command configured; set " + " or ".join(keys))


def read_background_job(path: Path | str) -> dict[str, Any]:
    status = Path(path).expanduser().resolve()
    payload = json.loads(status.read_text(encoding="utf-8"))
    if payload.get("schema") != BACKGROUND_JOB_SCHEMA:
        raise ValueError("unsupported KEYMAKER background job")
    if payload.get("status") in {"queued", "running"}:
        pid = int(payload.get("pid", 0) or 0)
        if pid and not _pid_alive(pid):
            request = Path(str(payload["request"]))
            expected = json.loads(request.read_text(encoding="utf-8")).get("expected_result", "")
            payload["status"] = (
                "complete" if expected and Path(expected).is_file() else "interrupted"
            )
            payload["progress_detail"] = (
                "risultato disponibile"
                if payload["status"] == "complete"
                else "processo non più attivo"
            )
            payload["heartbeat_at_utc"] = utc_now()
            atomic_json_write(status, payload)
    return payload


def control_background_job(
    path: Path | str,
    action: str,
    *,
    priority: int | None = None,
) -> dict[str, Any]:
    status_path = Path(path).expanduser().resolve()
    record = read_background_job(status_path)
    operation = str(action).strip().casefold()
    pid = int(record.get("pid", 0) or 0)
    if operation == "pause":
        if record["status"] != "running" or not pid:
            raise ValueError("only a running job can be paused")
        _signal_job(pid, signal.SIGSTOP)
        record.update(status="paused", progress_detail="in pausa")
    elif operation == "resume":
        if record["status"] != "paused" or not pid:
            raise ValueError("only a paused job can be resumed")
        _signal_job(pid, signal.SIGCONT)
        record.update(status="running", progress_detail="ripreso")
    elif operation == "cancel":
        if record["status"] not in {"queued", "running", "paused"}:
            raise ValueError("job is not cancellable")
        record.update(
            status="cancelled",
            progress_detail="cancellato dall'utente",
            finished_at_utc=utc_now(),
        )
        atomic_json_write(status_path, record)
        if pid:
            _signal_job(pid, signal.SIGTERM)
        return record
    elif operation == "priority":
        if priority is None or not -20 <= int(priority) <= 20:
            raise ValueError("priority must be between -20 and 20")
        record["priority"] = int(priority)
        record["progress_detail"] = f"priorità impostata a {int(priority)}"
    elif operation == "restart":
        if record["status"] not in TERMINAL_JOB_STATES:
            raise ValueError("only a terminal job can be restarted")
        if str(record.get("calculation_protocol", "")).strip():
            raise PermissionError(
                "a calculation restart requires a newly authorized exact launch plan"
            )
        restarted = launch_background_job(record["request"], record["command"])
        restarted["restart_of"] = record["job_id"]
        restarted["attempt"] = int(record.get("attempt", 1)) + 1
        atomic_json_write(status_path, restarted)
        return restarted
    else:
        raise ValueError(f"unsupported background job control: {action}")
    record["heartbeat_at_utc"] = utc_now()
    atomic_json_write(status_path, record)
    return record


def _signal_job(pid: int, requested_signal: int) -> None:
    if os.name == "posix":
        os.killpg(os.getpgid(pid), requested_signal)
    else:
        os.kill(pid, requested_signal)


def run_background_job(
    request: Path,
    status: Path,
    log: Path,
    command: Sequence[str],
) -> int:
    record = read_background_job(status)
    record.update(
        {
            "status": "running",
            "started_at_utc": utc_now(),
            "heartbeat_at_utc": utc_now(),
        }
    )
    atomic_json_write(status, record)
    environment = os.environ.copy()
    environment["MATRIX_KEYMAKER_REQUEST"] = str(request)
    environment["MATRIX_KEYMAKER_STATUS"] = str(status)
    process = subprocess.Popen(
        tuple(command),
        cwd=request.parent,
        env=environment,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert process.stdout is not None
    lock = threading.Lock()

    def consume() -> None:
        with log.open("a", encoding="utf-8") as stream:
            for line in process.stdout:
                stream.write(line)
                stream.flush()
                progress = _parse_progress(line)
                if progress:
                    with lock:
                        record.update(progress)
                        record["heartbeat_at_utc"] = utc_now()
                        record.setdefault("events", []).append(
                            {
                                "at_utc": record["heartbeat_at_utc"],
                                "phase": record.get("phase", "running"),
                                "message": record.get("progress_detail", ""),
                            }
                        )
                        record["events"] = record["events"][-50:]
                        atomic_json_write(status, record)

    reader = threading.Thread(target=consume, daemon=True)
    reader.start()
    while process.poll() is None:
        with lock:
            record["heartbeat_at_utc"] = utc_now()
            atomic_json_write(status, record)
        time.sleep(1.0)
    reader.join(timeout=5.0)
    returncode = int(process.returncode or 0)
    request_payload = json.loads(request.read_text(encoding="utf-8"))
    expected = Path(str(request_payload["expected_result"]))
    complete = returncode == 0 and expected.is_file()
    record.update(
        {
            "status": "complete" if complete else "failed",
            "returncode": returncode,
            "progress_detail": (
                "completato"
                if complete
                else "il tool non ha prodotto il risultato atteso"
                if returncode == 0
                else f"uscita del tool: {returncode}"
            ),
            "finished_at_utc": utc_now(),
            "heartbeat_at_utc": utc_now(),
        }
    )
    atomic_json_write(status, record)
    return 0 if complete else 1


def write_final_manifest(
    path: Path | str,
    *,
    registry: Mapping[str, Any],
    menus: Mapping[str, Any],
    warnings: Sequence[str] = (),
    uncertainties: Sequence[Mapping[str, Any]] = (),
    fallbacks: Sequence[Mapping[str, Any]] = (),
    exclusions: Sequence[Mapping[str, Any]] = (),
    decisions: Sequence[Mapping[str, Any]] = (),
    decision_integrity: Mapping[str, Any] | None = None,
    scientific_validation: Mapping[str, Any] | None = None,
    opt_hessian_runs: Sequence[Mapping[str, Any]] = (),
) -> Path:
    artifacts = list(registry.get("artifacts", []))
    payload = {
        "schema": FINAL_MANIFEST_SCHEMA,
        "created_at_utc": utc_now(),
        "menus": {
            name: {
                "status": value.get("status"),
                "request_path": value.get("request_path"),
                "result_path": value.get("result_path"),
            }
            for name, value in menus.items()
        },
        "artifacts": artifacts,
        "warnings": list(warnings),
        "uncertainties": [dict(value) for value in uncertainties],
        "fallbacks": [dict(value) for value in fallbacks],
        "exclusions": [dict(value) for value in exclusions],
        "decisions": [dict(value) for value in decisions],
        "decision_integrity": dict(decision_integrity or {}),
        "scientific_validation": dict(scientific_validation or {}),
        "opt_hessian_runs": [dict(value) for value in opt_hessian_runs],
        "complete_provenance": all(
            item.get("sha256") and item.get("producer") for item in artifacts
        ),
    }
    return atomic_json_write(Path(path), payload)


def write_session_report(
    directory: Path | str,
    *,
    registry: Mapping[str, Any],
    menus: Mapping[str, Any],
    species: Sequence[Mapping[str, Any]],
) -> dict[str, Path]:
    """Create the optional visual-first session summary as LaTeX and PDF."""

    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    tex = root / "keymaker-session-report.tex"
    pdf = root / "keymaker-session-report.pdf"
    artifacts = list(registry.get("artifacts", []))
    figures = [
        item
        for item in artifacts
        if Path(str(item.get("path", ""))).suffix.casefold() in {".png", ".jpg", ".jpeg", ".pdf"}
        and item.get("role")
        in {
            "structure_figure",
            "fragment_map",
            "symmetry_overlay",
            "cm5_map",
            "mayer_map",
            "sonic_vector_plot",
            "sonic_soft_stiff_plot",
            "cluster_plot",
            "medoid_image",
            "funnel_plot",
            "geometry_comparison",
            "spectrum_plot",
            "population_plot",
            "reaction_profile",
            "zaff_residual_plot",
            "rotational_spectrum_plot",
            "morpheus_fit_plot",
            "morpheus_uncertainty_plot",
        }
    ]
    menu_rows = [
        rf"{_latex(name.title())} & {_latex(str(value.get('status', 'not started')))} \\"
        for name, value in menus.items()
    ]
    species_rows = [
        rf"{int(item.get('count', 0))} & {_latex(str(item.get('label', '')))} & "
        rf"{int(item.get('charge', 0))} & {int(item.get('multiplicity', 1))} \\"
        for item in species
    ]
    figure_lines: list[str] = []
    for item in figures[:24]:
        figure_lines.extend(
            (
                r"\begin{figure}[H]\centering",
                rf"\includegraphics[width=0.82\linewidth]{{\detokenize{{{item['path']}}}}}",
                rf"\caption{{{_latex(str(item.get('role', 'result')).replace('_', ' '))}}}",
                r"\end{figure}",
            )
        )
    result_rows = [
        rf"{_latex(str(item.get('role', 'artifact')).replace('_', ' '))} & "
        rf"{_latex(Path(str(item.get('path', ''))).name)} & "
        rf"\texttt{{{str(item.get('sha256', ''))[:12]}}} \\"
        for item in artifacts
        if item.get("role") not in {"system_geometry", "depiction"}
    ][:30]
    body = "\n".join(
        [
            r"\documentclass[11pt]{article}",
            r"\usepackage[a4paper,margin=2cm]{geometry}",
            r"\usepackage[T1]{fontenc}",
            r"\usepackage{lmodern,booktabs,longtable,graphicx,float,xcolor,hyperref}",
            r"\definecolor{matrixblue}{HTML}{174B67}",
            r"\setlength{\parindent}{0pt}",
            r"\title{\textcolor{matrixblue}{KEYMAKER}\\Session Results}",
            rf"\date{{{_latex(utc_now())}}}",
            r"\begin{document}\maketitle",
            r"\section{Session at a glance}",
            r"\begin{tabular}{ll}\toprule Step & Status\\\midrule",
            *menu_rows,
            r"\bottomrule\end{tabular}",
            r"\section{Molecular system}",
            r"\begin{tabular}{rrrr}\toprule Count & Species & Charge & Multiplicity\\\midrule",
            *species_rows,
            r"\bottomrule\end{tabular}",
            r"\section{Principal results}",
            *(
                figure_lines
                if figure_lines
                else [r"No graphical result artifacts were registered."]
            ),
            r"\section{Result index}",
            r"\small\begin{longtable}{p{5cm}p{6cm}p{2.5cm}}",
            r"\toprule Result & File & SHA-256\\\midrule",
            *result_rows,
            r"\bottomrule\end{longtable}\normalsize",
            r"\section{Provenance note}",
            r"Values are reported only from verified artifacts registered during this session. "
            r"Complete provenance, warnings, fallbacks and exclusions are retained in the "
            r"KEYMAKER final manifest.",
            r"\end{document}",
            "",
        ]
    )
    tex.write_text(body, encoding="utf-8")
    compiler = shutil.which("latexmk")
    if compiler:
        completed = subprocess.run(
            (compiler, "-pdf", "-interaction=nonstopmode", "-halt-on-error", tex.name),
            cwd=root,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            (root / "latex-build.log").write_text(completed.stdout, encoding="utf-8")
    if not pdf.is_file():
        _write_portable_session_pdf(pdf, menus, species, artifacts, figures)
    return {"latex": tex, "pdf": pdf}


def compare_keymaker_sessions(
    first_root: Path | str,
    second_root: Path | str,
    *,
    output: Path | str | None = None,
) -> dict[str, Any]:
    """Compare menu status and like-for-like artifacts from two sessions."""

    roots = (
        Path(first_root).expanduser().resolve(),
        Path(second_root).expanduser().resolve(),
    )
    pipelines = []
    registries = []
    for root in roots:
        state_path = root / "state" / "keymaker-five-menu.json"
        registry_path = root / "state" / "keymaker-artifacts.json"
        if not state_path.is_file() or not registry_path.is_file():
            raise FileNotFoundError(f"not a complete KEYMAKER session: {root}")
        pipelines.append(json.loads(state_path.read_text(encoding="utf-8")))
        registries.append(json.loads(registry_path.read_text(encoding="utf-8")))
    by_role = []
    for registry in registries:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for item in registry.get("artifacts", []):
            grouped.setdefault(str(item.get("role", "")), []).append(dict(item))
        by_role.append(grouped)
    roles = sorted(set(by_role[0]) | set(by_role[1]))
    comparisons = []
    visual_pairs = []
    for role in roles:
        left = by_role[0].get(role, [])
        right = by_role[1].get(role, [])
        left_hashes = {str(item.get("sha256", "")) for item in left}
        right_hashes = {str(item.get("sha256", "")) for item in right}
        status = (
            "missing_first"
            if not left
            else "missing_second"
            if not right
            else "identical"
            if left_hashes == right_hashes
            else "changed"
        )
        record = {
            "role": role,
            "status": status,
            "first": left,
            "second": right,
        }
        comparisons.append(record)
        if role in GRAPHIC_ROLES and left and right:
            visual_pairs.append(
                {
                    "role": role,
                    "first_path": left[0]["path"],
                    "second_path": right[0]["path"],
                    "status": status,
                }
            )
    payload = {
        "schema": "matrix.keymaker.session_comparison.v1",
        "created_at_utc": utc_now(),
        "sessions": [str(value) for value in roots],
        "menu_status": {
            menu: {
                "first": pipelines[0].get("menus", {}).get(menu, {}).get("status"),
                "second": pipelines[1].get("menus", {}).get(menu, {}).get("status"),
            }
            for menu in (
                "input",
                "perception",
                "exploration",
                "exploitation",
                "prediction_assignment",
            )
        },
        "artifacts": comparisons,
        "visual_pairs": visual_pairs,
        "summary": {
            label: sum(item["status"] == label for item in comparisons)
            for label in ("identical", "changed", "missing_first", "missing_second")
        },
    }
    if output is not None:
        atomic_json_write(Path(output), payload)
    return payload


def export_session_archive(
    root: Path | str,
    target: Path | str,
) -> Path:
    """Create a self-contained, checksum-verified KEYMAKER session archive."""

    session = Path(root).expanduser().resolve()
    destination = Path(target).expanduser().resolve()
    registry_path = session / "state" / "keymaker-artifacts.json"
    pipeline_path = session / "state" / "keymaker-five-menu.json"
    if not registry_path.is_file() or not pipeline_path.is_file():
        raise FileNotFoundError("KEYMAKER session state is incomplete")
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    entries: list[dict[str, Any]] = []
    files: list[tuple[Path, str]] = []
    for item in registry.get("artifacts", []):
        source = Path(str(item["path"])).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(f"session artifact missing: {source}")
        identifier = re.sub(r"[^A-Za-z0-9._-]+", "_", str(item["artifact_id"]))
        archive_name = f"artifacts/{identifier}/{source.name}"
        files.append((source, archive_name))
        entries.append(
            {
                "artifact_id": item["artifact_id"],
                "role": item.get("role", ""),
                "archive_path": archive_name,
                "sha256": sha256_file(source),
                "size_bytes": source.stat().st_size,
            }
        )
    for state_file in sorted((session / "state").glob("keymaker-*")):
        if state_file.is_file():
            files.append((state_file, f"state/{state_file.name}"))
    manifest = {
        "schema": "matrix.keymaker.session_archive.v1",
        "created_at_utc": utc_now(),
        "source_root": str(session),
        "artifacts": entries,
        "state_files": sorted(
            archive_name for _, archive_name in files if archive_name.startswith("state/")
        ),
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("session-manifest.json", json.dumps(manifest, indent=2) + "\n")
        for source, archive_name in files:
            archive.write(source, archive_name)
    return destination


def import_session_archive(
    archive_path: Path | str,
    destination: Path | str,
) -> dict[str, Any]:
    """Safely import an archive and rewrite artifact paths to the new root."""

    source = Path(archive_path).expanduser().resolve()
    root = Path(destination).expanduser().resolve()
    if root.exists() and any(root.iterdir()):
        raise ValueError("session import destination must be empty")
    root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(source) as archive:
        names = archive.namelist()
        for name in names:
            member = Path(name)
            if member.is_absolute() or ".." in member.parts:
                raise ValueError(f"unsafe archive member: {name}")
        if "session-manifest.json" not in names:
            raise ValueError("KEYMAKER archive has no session manifest")
        for name in names:
            target = (root / name).resolve()
            target.relative_to(root)
            if name.endswith("/"):
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(name) as reader, target.open("wb") as writer:
                shutil.copyfileobj(reader, writer)
    manifest = json.loads((root / "session-manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != "matrix.keymaker.session_archive.v1":
        raise ValueError("unsupported KEYMAKER session archive")
    path_by_id = {}
    for item in manifest["artifacts"]:
        target = root / item["archive_path"]
        if not target.is_file() or sha256_file(target) != item["sha256"]:
            raise ValueError(f"archive checksum failed: {item['archive_path']}")
        path_by_id[str(item["artifact_id"])] = str(target)
    registry_path = root / "state" / "keymaker-artifacts.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    for item in registry.get("artifacts", []):
        item["path"] = path_by_id[str(item["artifact_id"])]
    atomic_json_write(registry_path, registry)
    pipeline_path = root / "state" / "keymaker-five-menu.json"
    pipeline = json.loads(pipeline_path.read_text(encoding="utf-8"))
    _rewrite_artifact_paths(pipeline, path_by_id)
    atomic_json_write(pipeline_path, pipeline)
    return {
        "schema": "matrix.keymaker.session_import.v1",
        "root": str(root),
        "artifact_count": len(path_by_id),
        "verified": True,
    }


def visual_quality_report(
    artifacts: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Check registered figures for contract, legibility and duplication."""

    issues: list[dict[str, str]] = []
    graphics = [dict(item) for item in artifacts if item.get("role") in GRAPHIC_ROLES]
    seen_hashes: dict[str, str] = {}
    plot_roles = {
        "spectrum_plot",
        "population_plot",
        "reaction_profile",
        "zaff_residual_plot",
        "cluster_plot",
        "funnel_plot",
    }
    uncertainty_roles = {
        "spectrum_plot",
        "population_plot",
        "reaction_profile",
        "zaff_residual_plot",
    }
    for item in graphics:
        role = str(item.get("role", ""))
        contract = validate_graphic_artifact_contract(item)
        if not contract["valid"]:
            issues.append(
                {
                    "severity": "error",
                    "role": role,
                    "message": "invalid graphic contract: " + ", ".join(contract["missing"]),
                }
            )
            continue
        path = Path(str(item["path"]))
        if not path.is_file():
            issues.append({"severity": "error", "role": role, "message": "image file missing"})
            continue
        digest = str(item.get("sha256") or sha256_file(path))
        if digest in seen_hashes:
            issues.append(
                {
                    "severity": "warning",
                    "role": role,
                    "message": f"duplicate of {seen_hashes[digest]}",
                }
            )
        else:
            seen_hashes[digest] = role
        if role in plot_roles:
            axes = list(item.get("axes", []))
            if len(axes) < 2 or any(not axis.get("unit") for axis in axes):
                issues.append(
                    {
                        "severity": "error",
                        "role": role,
                        "message": "plot axes and units are incomplete",
                    }
                )
        if role in uncertainty_roles and not item.get("uncertainty_encoding"):
            issues.append(
                {
                    "severity": "warning",
                    "role": role,
                    "message": "uncertainty encoding is not declared",
                }
            )
        if not item.get("alt_text"):
            issues.append(
                {
                    "severity": "warning",
                    "role": role,
                    "message": "accessible alternative text is not declared",
                }
            )
        if not item.get("palette"):
            issues.append(
                {
                    "severity": "warning",
                    "role": role,
                    "message": "colour-safe palette is not declared",
                }
            )
        suffix = path.suffix.casefold()
        if suffix in {".png", ".jpg", ".jpeg", ".webp", ".gif"}:
            try:
                from PIL import Image

                with Image.open(path) as image:
                    width, height = image.size
                    image.verify()
                if width < 640 or height < 360:
                    issues.append(
                        {
                            "severity": "warning",
                            "role": role,
                            "message": f"low resolution: {width}x{height}",
                        }
                    )
                if width / max(height, 1) > 4.0 or height / max(width, 1) > 4.0:
                    issues.append(
                        {
                            "severity": "warning",
                            "role": role,
                            "message": "extreme aspect ratio",
                        }
                    )
            except Exception as exc:
                issues.append(
                    {
                        "severity": "error",
                        "role": role,
                        "message": f"unreadable image: {exc}",
                    }
                )
        elif suffix == ".svg":
            try:
                svg_head = path.read_text(encoding="utf-8", errors="replace")[:4096]
                if "<svg" not in svg_head.casefold():
                    raise ValueError("missing SVG root element")
                if "viewbox" not in svg_head.casefold() and "width=" not in svg_head.casefold():
                    issues.append(
                        {
                            "severity": "warning",
                            "role": role,
                            "message": "SVG has no explicit viewBox or width",
                        }
                    )
            except Exception as exc:
                issues.append(
                    {
                        "severity": "error",
                        "role": role,
                        "message": f"unreadable SVG: {exc}",
                    }
                )
        elif suffix == ".pdf":
            try:
                header = path.read_bytes()[:5]
                if header != b"%PDF-" or path.stat().st_size < 100:
                    raise ValueError("invalid or empty PDF")
            except Exception as exc:
                issues.append(
                    {
                        "severity": "error",
                        "role": role,
                        "message": f"unreadable PDF: {exc}",
                    }
                )
    if not graphics:
        issues.append(
            {
                "severity": "warning",
                "role": "session",
                "message": "no graphical artifacts registered",
            }
        )
    return {
        "schema": "matrix.keymaker.visual_quality.v1",
        "checked": len(graphics),
        "valid": not any(item["severity"] == "error" for item in issues),
        "error_count": sum(item["severity"] == "error" for item in issues),
        "warning_count": sum(item["severity"] == "warning" for item in issues),
        "issues": issues,
    }


def _rewrite_artifact_paths(value: Any, path_by_id: Mapping[str, str]) -> None:
    if isinstance(value, dict):
        artifact_id = str(value.get("artifact_id", ""))
        if artifact_id in path_by_id:
            value["path"] = path_by_id[artifact_id]
        for child in value.values():
            _rewrite_artifact_paths(child, path_by_id)
    elif isinstance(value, list):
        for child in value:
            _rewrite_artifact_paths(child, path_by_id)


def _write_portable_session_pdf(
    path: Path,
    menus: Mapping[str, Any],
    species: Sequence[Mapping[str, Any]],
    artifacts: Sequence[Mapping[str, Any]],
    figures: Sequence[Mapping[str, Any]],
) -> None:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen.canvas import Canvas

    width, height = A4
    canvas = Canvas(str(path), pagesize=A4)
    canvas.setTitle("KEYMAKER Session Results")
    canvas.setFont("Helvetica-Bold", 20)
    canvas.drawString(48, height - 55, "KEYMAKER — Session Results")
    y = height - 90
    canvas.setFont("Helvetica", 10)
    canvas.drawString(
        48,
        y,
        "  |  ".join(
            f"{name}: {value.get('status', 'not started')}" for name, value in menus.items()
        ),
    )
    y -= 24
    canvas.drawString(
        48,
        y,
        "System: "
        + ", ".join(f"{item.get('count', 0)} {item.get('label', '')}" for item in species),
    )
    for item in figures[:12]:
        source = Path(str(item["path"]))
        if source.suffix.casefold() == ".pdf":
            continue
        if y < 230:
            canvas.showPage()
            y = height - 55
        try:
            canvas.drawImage(
                ImageReader(str(source)),
                70,
                y - 180,
                width=width - 140,
                height=170,
                preserveAspectRatio=True,
                anchor="c",
            )
            canvas.setFont("Helvetica", 9)
            canvas.drawCentredString(
                width / 2,
                y - 192,
                str(item.get("role", "result")).replace("_", " "),
            )
            y -= 220
        except Exception:
            continue
    if not figures:
        y -= 30
        canvas.drawString(48, y, f"Verified result artifacts: {len(artifacts)}")
    canvas.save()


def _latex(value: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    return "".join(replacements.get(character, character) for character in value)


def _parse_progress(line: str) -> dict[str, Any] | None:
    if not line.startswith(PROGRESS_PREFIX):
        return None
    try:
        payload = json.loads(line[len(PROGRESS_PREFIX) :])
        current = int(payload["current"])
        total = int(payload["total"])
        if current < 0 or total < 0 or current > total:
            return None
        record = {
            "progress_current": current,
            "progress_total": total,
            "progress_detail": str(payload.get("detail", "")),
            # The owning QM tool must declare the phase explicitly. Keymaker
            # never infers scientific phases from free-text backend output.
            "phase": str(payload.get("phase", "")).strip() or "running",
        }
        if payload.get("node_id"):
            record["node_id"] = str(payload["node_id"])
        return record
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return None


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except (OSError, ValueError):
        return False
    return True


def _action_owner(action: str) -> str:
    prefix = action.split(".", 1)[0].upper()
    return {"ET": "MATRIX ET", "THERMO": "MATRIX THERMO", "ROVIB": "MATRIX ROVIB"}.get(
        prefix, prefix
    )


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("run",))
    parser.add_argument("request")
    parser.add_argument("status")
    parser.add_argument("log")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    return run_background_job(Path(args.request), Path(args.status), Path(args.log), command)


if __name__ == "__main__":
    raise SystemExit(_main())


__all__ = [
    "ARTIFACT_REGISTRY_SCHEMA",
    "ArtifactRegistry",
    "BACKGROUND_JOB_SCHEMA",
    "DAG_SCHEMA",
    "FINAL_MANIFEST_SCHEMA",
    "GRAPHIC_CONTRACT_SCHEMA",
    "GRAPHIC_ROLES",
    "MENU_CONTRACT_SCHEMA",
    "dry_run_request",
    "execution_dag",
    "graphic_artifact_contract_schema",
    "configured_background_command",
    "compare_keymaker_sessions",
    "control_background_job",
    "export_session_archive",
    "import_session_archive",
    "launch_background_job",
    "menu_contract_schema",
    "migrate_menu_request",
    "read_background_job",
    "request_fingerprint",
    "semantic_validate_artifacts",
    "step_presentation_policy",
    "validate_menu_request",
    "validate_graphic_artifact_contract",
    "visual_quality_report",
    "write_final_manifest",
    "write_session_report",
]
