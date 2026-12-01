"""Create a self-contained, integrity-checked KEYMAKER project archive."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping
import zipfile


EXPORT_SCHEMA = "matrix.keymaker.project_export.v1"


def export_simulation_project(
    state: Mapping[str, Any],
    *,
    session_state_path: Path | str,
    destination: Path | str,
) -> Path:
    root = Path(destination).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    sampler = re.sub(r"[^A-Za-z0-9]+", "-", str(state.get("sampler", "simulation"))).strip("-")
    target = _unused_path(root / f"MATRIX-{sampler}.zip")
    candidates: list[tuple[str, Path]] = [
        ("session", Path(session_state_path)),
        ("request", Path(str(state.get("request_path", "")))),
        ("ensemble", Path(str(state.get("analysis_path", "")))),
        ("optimization", Path(str(state.get("optimization_request_path", "")))),
        ("report-tex", Path(str(state.get("report_tex", "")))),
        ("report-pdf", Path(str(state.get("report_pdf", "")))),
        ("report-manifest", Path(str(state.get("report_manifest", "")))),
    ]
    for index, molecule in enumerate(state.get("molecules", []), start=1):
        if not isinstance(molecule, Mapping):
            continue
        for field in (
            "xyz_path",
            "svg_path",
            "preparation_path",
            "observables_path",
        ):
            candidates.append(
                (f"molecule-{index:03d}-{field.removesuffix('_path')}", Path(str(molecule.get(field, ""))))
            )
    job = state.get("job", {})
    if isinstance(job, Mapping):
        status = Path(str(job.get("status_path", "")))
        candidates.extend(
            (
                ("job-status", status),
                ("job-log", status.parent / "simulation-job.log"),
                ("sentinel-checkpoint", status.parent / "sentinel-checkpoint.json"),
                ("mifune-checkpoint", status.parent / "mifune-checkpoint.json"),
            )
        )
    records = []
    seen: set[Path] = set()
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for role, raw in candidates:
            if not str(raw) or not raw.is_file():
                continue
            path = raw.expanduser().resolve()
            if path in seen:
                continue
            seen.add(path)
            arcname = f"artifacts/{role}/{path.name}"
            data = path.read_bytes()
            _write_bytes(archive, arcname, data)
            records.append(
                {
                    "role": role,
                    "archive_path": arcname,
                    "original_path": str(path),
                    "size_bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
            )
        manifest = {
            "schema": EXPORT_SCHEMA,
            "sampler": state.get("sampler", ""),
            "stage": state.get("stage", ""),
            "artifact_count": len(records),
            "artifacts": records,
            "replay": {
                "request": next(
                    (
                        item["archive_path"]
                        for item in records
                        if item["role"] == "request"
                    ),
                    "",
                ),
                "analysis_backend": "CYPHER",
                "synthetic_results_allowed": False,
            },
        }
        _write_bytes(
            archive,
            "manifest.json",
            (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode(),
        )
        _write_bytes(
            archive,
            "README.txt",
            (
                "MATRIX KEYMAKER self-contained project export\n"
                "Verify each artifact against manifest.json before reuse.\n"
                "Absolute original paths are provenance only; replay uses archive_path.\n"
                "No engine configuration, credentials, or synthetic scientific result is included.\n"
            ).encode(),
        )
    return target


def verify_simulation_export(path: Path | str) -> dict[str, Any]:
    source = Path(path).expanduser().resolve()
    with zipfile.ZipFile(source) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        if manifest.get("schema") != EXPORT_SCHEMA:
            raise ValueError("unsupported KEYMAKER project export")
        failures = []
        for record in manifest["artifacts"]:
            digest = hashlib.sha256(archive.read(record["archive_path"])).hexdigest()
            if digest != record["sha256"]:
                failures.append(record["archive_path"])
    return {
        "schema": "matrix.keymaker.project_export_verification.v1",
        "valid": not failures,
        "artifact_count": manifest["artifact_count"],
        "failures": failures,
    }


def _write_bytes(archive: zipfile.ZipFile, name: str, data: bytes) -> None:
    info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o644 << 16
    archive.writestr(info, data)


def _unused_path(path: Path) -> Path:
    if not path.exists():
        return path
    index = 2
    while True:
        candidate = path.with_name(f"{path.stem}-{index}{path.suffix}")
        if not candidate.exists():
            return candidate
        index += 1


__all__ = [
    "EXPORT_SCHEMA",
    "export_simulation_project",
    "verify_simulation_export",
]
