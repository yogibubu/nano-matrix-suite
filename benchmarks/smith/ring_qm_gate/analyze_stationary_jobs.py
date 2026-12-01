#!/usr/bin/env python3
"""Normalize optimized geometries/frequencies and apply the stationary gate."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
for source_root in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(source_root))

from matrix_chem import write_xyz  # noqa: E402
from matrix_gaussian import (  # noqa: E402
    read_gaussian_log_geometry,
    read_gaussian_log_normal_modes,
    read_gaussian_point_result,
    summarize_gaussian_log,
)


HERE = Path(__file__).resolve().parent


def main() -> None:
    protocol = json.loads((HERE / "stationary_protocol.json").read_text(encoding="utf-8"))
    results_dir = HERE / "stationary_results"
    optimized_dir = results_dir / "optimized_geometries"
    optimized_dir.mkdir(parents=True, exist_ok=True)
    mode_projection_path = HERE / "stationary_mode_projection.json"
    mode_projection_payload = json.loads(mode_projection_path.read_text(encoding="utf-8"))
    mode_projection_by_name = {
        str(record["name"]): record for record in mode_projection_payload["records"]
    }
    records = []
    cutoff = float(protocol["acceptance"]["imaginary_frequency_cutoff_cm-1"])
    for name, specification in protocol["landmarks"].items():
        path = results_dir / f"{name}.log"
        optimization_path = HERE / "stationary_opt_results" / f"{name}.log"
        optimization_text = optimization_path.read_text(encoding="utf-8", errors="replace")
        summary = summarize_gaussian_log(path)
        optimization_summary = summarize_gaussian_log(optimization_path)
        point = read_gaussian_point_result(path, require_gradient=False)
        geometry = read_gaussian_log_geometry(path)
        normal_modes = read_gaussian_log_normal_modes(path)
        frequencies = np.asarray(normal_modes.frequencies_cm, dtype=float)
        imaginary = frequencies[frequencies < cutoff]
        optimization_completed = "Optimization completed" in optimization_text
        expected = int(specification["expected_imaginary_frequencies"])
        stationary_order = int(imaginary.size)
        mode_projection = mode_projection_by_name.get(name)
        mode_projection_accepted = expected == 0 or (
            mode_projection is not None
            and all(
                bool(model["accepted_nonzero_overlap"])
                for model in mode_projection["models"]
            )
        )
        passed = (
            summary.normal_termination
            and optimization_summary.normal_termination
            and optimization_completed
            and stationary_order == expected
            and mode_projection_accepted
        )
        target = optimized_dir / f"{name}.xyz"
        checkpoint = results_dir / "formatted_checkpoints" / f"{name}.fchk"
        write_xyz(
            target,
            geometry.atoms,
            geometry.coordinates_angstrom,
            comment=f"{name}; MP2/cc-pVTZ optimized; stationary order {stationary_order}",
        )
        step_matches = re.findall(r"Step number\s+(\d+)", optimization_text)
        records.append(
            {
                "name": name,
                "role": specification["role"],
                "optimization_program": specification["optimization_program"],
                "frequency_program": protocol["frequency_program"],
                "energy_eh": point.energy_hartree,
                "optimization_completed": optimization_completed,
                "normal_termination": (
                    optimization_summary.normal_termination and summary.normal_termination
                ),
                "optimization_normal_termination": optimization_summary.normal_termination,
                "frequency_normal_termination": summary.normal_termination,
                "optimization_steps": max(map(int, step_matches)) if step_matches else None,
                "expected_imaginary_frequencies": expected,
                "imaginary_frequencies_cm-1": imaginary.tolist(),
                "stationary_order": stationary_order,
                "mode_projection_accepted": mode_projection_accepted,
                "mode_projection": mode_projection,
                "frequency_count": int(frequencies.size),
                "minimum_frequency_cm-1": float(np.min(frequencies)),
                "accepted": passed,
                "matrix_output_adapters": [
                    "matrix_gaussian.read_gaussian_point_result",
                    "matrix_gaussian.read_gaussian_log_geometry",
                    "matrix_gaussian.read_gaussian_log_normal_modes",
                ],
                "log_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "optimization_log_sha256": hashlib.sha256(
                    optimization_path.read_bytes()
                ).hexdigest(),
                "optimized_geometry": str(target.relative_to(ROOT)),
                "optimized_geometry_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                "formatted_checkpoint": str(checkpoint.relative_to(ROOT)),
                "formatted_checkpoint_sha256": hashlib.sha256(
                    checkpoint.read_bytes()
                ).hexdigest(),
            }
        )
    if records:
        minimum_energy = min(float(record["energy_eh"]) for record in records)
        for record in records:
            record["relative_energy_kcal_per_mol"] = (
                float(record["energy_eh"]) - minimum_energy
            ) * 627.5094740631
    payload = {
        "schema": "matrix.smith.ring-stationary-results.v1",
        "complete": len(records) == len(protocol["landmarks"]),
        "accepted": bool(records) and all(bool(record["accepted"]) for record in records),
        "mode_projection_manifest": str(mode_projection_path.relative_to(ROOT)),
        "mode_projection_manifest_sha256": hashlib.sha256(
            mode_projection_path.read_bytes()
        ).hexdigest(),
        "results": records,
    }
    (HERE / "stationary_summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
