#!/usr/bin/env python3
"""Summarize ORCA .engrad files and apply the frozen stationarity gate."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[3]
for source_root in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(source_root))

from matrix_orca import read_orca_point_result  # noqa: E402


def main() -> None:
    protocol = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
    limits = protocol["stationarity_gate"]
    results = []
    for path in sorted((HERE / "results").glob("*.out")):
        point = read_orca_point_result(path)
        energy = point.energy_hartree
        gradient = point.gradient_hartree_per_bohr
        maximum = float(np.max(np.abs(gradient)))
        rms = float(np.sqrt(np.mean(gradient * gradient)))
        passed = (
            maximum <= limits["maximum_absolute_gradient_eh_per_bohr"]
            and rms <= limits["rms_gradient_eh_per_bohr"]
        )
        results.append(
            {
                "name": path.stem,
                "energy_eh": energy,
                "matrix_output_adapter": "matrix_orca.read_orca_point_result",
                "normal_termination": point.normal_termination,
                "output_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "engrad_sha256": hashlib.sha256(path.with_suffix(".engrad").read_bytes()).hexdigest(),
                "maximum_absolute_gradient_eh_per_bohr": maximum,
                "rms_gradient_eh_per_bohr": rms,
                "stationary": passed,
                "next_action": "hessian" if passed else "constrained_landmark_optimization",
            }
        )
    if results:
        minimum_energy = min(float(item["energy_eh"]) for item in results)
        for item in results:
            item["relative_energy_kcal_per_mol"] = (
                float(item["energy_eh"]) - minimum_energy
            ) * 627.5094740631
    summary = {
        "schema": "matrix.smith.ring-qm-gradient-results.v1",
        "complete": len(results) == len(protocol["landmarks"]),
        "results": results,
    }
    (HERE / "gradient_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
