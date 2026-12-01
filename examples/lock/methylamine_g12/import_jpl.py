#!/usr/bin/env python3
"""Verify and inspect the public JPL methylamine CALPGM project."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from urllib.request import urlopen

from matrix_rovib import inspect_calpgm_project, read_calpgm_assigned_lines_auto


HERE = Path(__file__).resolve().parent


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _acquire(role: str, record: dict, directory: Path, source: Path | None) -> Path:
    suffix = {"parameters": ".par", "assigned_lines": ".lin", "predicted_catalog": ".cat"}[role]
    path = source / f"c031008{suffix}" if source is not None else directory / f"c031008{suffix}"
    if source is None:
        path.write_bytes(urlopen(record["url"], timeout=60).read())
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.stat().st_size != int(record["bytes"]) or _sha256(path) != record["sha256"]:
        raise ValueError(f"JPL {role} source does not match the frozen manifest")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--out", type=Path, default=HERE / "jpl_project_audit.json")
    args = parser.parse_args()
    manifest = json.loads((HERE / "source_manifest.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix="lock-methylamine-") as temporary:
        directory = Path(temporary)
        paths = {
            role: _acquire(role, record, directory, args.source_dir)
            for role, record in manifest["files"].items()
        }
        project = inspect_calpgm_project(
            paths["parameters"],
            paths["assigned_lines"],
            expected_sha256={
                "parameters": manifest["files"]["parameters"]["sha256"],
                "lines": manifest["files"]["assigned_lines"]["sha256"],
            },
        )
        lines = read_calpgm_assigned_lines_auto(paths["assigned_lines"])
        inventory = project["model"]["operator_inventory"]
        quantum_numbers = [row["raw_quantum_numbers"] for row in lines]
        payload = {
            "schema": "matrix.lock.methylamine_jpl_intake.v1",
            "system": manifest["system"],
            "species_tag": manifest["species_tag"],
            "source_manifest_sha256": _sha256(HERE / "source_manifest.json"),
            "verified_sources": {
                role: {"sha256": _sha256(path), "bytes": path.stat().st_size}
                for role, path in paths.items()
            },
            "model": {
                "state_count": project["model"]["state_count"],
                "reduction": project["model"]["reduction"],
                "parameter_count": inventory["parameter_count"],
                "operator_families": inventory["operator_families"],
                "native_matrix_coverage": inventory["native_matrix_coverage"],
            },
            "assigned_data": {
                **project["lines"],
                "minimum_frequency_MHz": min(row["frequency_MHz"] for row in lines),
                "maximum_frequency_MHz": max(row["frequency_MHz"] for row in lines),
                "minimum_uncertainty_MHz": min(row["uncertainty_MHz"] for row in lines),
                "maximum_uncertainty_MHz": max(row["uncertainty_MHz"] for row in lines),
                "maximum_J": max(abs(row[index]) for row in quantum_numbers for index in (0, 3)),
                "symmetry_codes": sorted(
                    {row[index] for row in quantum_numbers for index in (2, 5)}
                ),
                "reference_count": len({row["reference"] for row in lines}),
            },
            "claims": {
                "assigned_lines_are_experimental": True,
                "predicted_catalog_used_as_fit_input": False,
                "native_spectral_equivalence_established": False,
            },
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"methylamine JPL intake: {payload['assigned_data']['transition_count']} transitions, "
        f"{payload['model']['parameter_count']} parameters"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
