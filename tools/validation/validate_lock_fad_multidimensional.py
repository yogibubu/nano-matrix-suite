#!/usr/bin/env python3
"""Qualify the molecular formic-acid-dimer two-dimensional LOCK manifold."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from matrix_rovib import converge_curvilinear_manifold_splitting
from matrix_smith import build_curvilinear_tunneling_manifold


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "benchmarks/pdvci/molecular/formic_acid_dimer/results/curvilinear_b3lyp"
DEFAULT = ROOT / "docs/reports/lock_fad_multidimensional_qualification_20261018.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_report() -> dict[str, object]:
    plan_path = DATA / "corrected_nmode_sampling_plan.json"
    energy_path = DATA / "corrected_nmode_energies.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    energy = json.loads(energy_path.read_text(encoding="utf-8"))
    path_axis = np.asarray(plan["path_coordinates_sqrt_amu_angstrom"], dtype=float)
    transverse_axis = np.asarray(plan["dimensionless_grid"], dtype=float)
    shape = (len(plan["components"]), len(path_axis), len(transverse_axis))
    geometries = np.asarray(
        [row["geometry_angstrom"] for row in plan["samples"]], dtype=float
    ).reshape(shape + (len(plan["symbols"]), 3))
    energies = np.asarray(energy["energies_hartree"], dtype=float).reshape(shape)
    component = 1  # lowest-frequency transverse coordinate, mode 2
    manifold = build_curvilinear_tunneling_manifold(
        (path_axis, transverse_axis),
        geometries[component],
        energies[component],
        plan["masses_amu"],
        center_indices=(int(np.argmin(np.abs(path_axis))), int(np.argmin(np.abs(transverse_axis)))),
        labels=("double_proton_transfer", "mode_2"),
        metadata={"molecule": "formic acid dimer", "electronic_model": energy["electronic_model"]},
    )
    metric_eigenvalues = np.linalg.eigvalsh(manifold.kinetic_metric)
    convergence = converge_curvilinear_manifold_splitting(
        manifold,
        grid_shapes=((7, 7), (9, 9), (11, 9), (13, 9)),
        tolerance_MHz=1.0,
        maximum_boundary_probability=1.0e-3,
    )
    checks = {
        "all_117_molecular_samples_loaded": geometries[component].shape[:2] == (13, 9),
        "full_metric_positive_definite": float(np.min(metric_eigenvalues)) > 0.0,
        "off_diagonal_metric_retained": float(np.max(np.abs(manifold.kinetic_metric[..., 0, 1]))) > 0.0,
        "insufficient_domain_detected": not convergence.converged,
    }
    return {
        "schema": "matrix.lock.molecular_multidimensional_qualification.v1",
        "system": "formic acid dimer DCOOH-HCOOH",
        "source": {
            "sampling_plan": str(plan_path.relative_to(ROOT)),
            "sampling_plan_sha256": _sha256(plan_path),
            "energies": str(energy_path.relative_to(ROOT)),
            "energies_sha256": _sha256(energy_path),
            "electronic_model": energy["electronic_model"],
            "transverse_mode_one_based": plan["components"][component]["transverse_mode_one_based"],
        },
        "surface": {
            "sample_count": int(np.prod(geometries[component].shape[:2])),
            "source_grid_shape": list(geometries[component].shape[:2]),
            "minimum_metric_eigenvalue": float(np.min(metric_eigenvalues)),
            "maximum_metric_eigenvalue": float(np.max(metric_eigenvalues)),
            "maximum_off_diagonal_metric": float(np.max(np.abs(manifold.kinetic_metric[..., 0, 1]))),
        },
        "convergence": {
            "grid_shapes": [list(item) for item in convergence.grid_shapes],
            "splittings_MHz": list(convergence.splittings_MHz),
            "boundary_probabilities": list(convergence.boundary_probabilities),
            "tolerance_MHz": convergence.tolerance_MHz,
            "converged": convergence.converged,
        },
        "scientific_decision": (
            "The general two-dimensional molecular pipeline is numerically admissible, but this "
            "117-point electronic surface is too narrow for a converged splitting. LOCK rejects "
            "the value rather than reporting it as a molecular prediction."
        ),
        "checks": checks,
        "passed": all(checks.values()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = build_report()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "checks": report["checks"]}, indent=2))
    return int(args.check and not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
