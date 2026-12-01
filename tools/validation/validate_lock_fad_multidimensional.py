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
PORTABLE_INPUT = ROOT / "examples/lock/molecular_tensor_validation/tensor_inputs.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_report(data: Path = DATA) -> dict[str, object]:
    plan_path = data / "corrected_nmode_sampling_plan.json"
    energy_path = data / "corrected_nmode_energies.json"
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
            "sampling_plan": plan_path.relative_to(ROOT).as_posix() if plan_path.is_relative_to(ROOT) else plan_path.name,
            "sampling_plan_sha256": _sha256(plan_path),
            "energies": energy_path.relative_to(ROOT).as_posix() if energy_path.is_relative_to(ROOT) else energy_path.name,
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



def build_portable_report() -> dict[str, object]:
    """Recompute the molecular metric and check the recorded convergence decision."""
    snapshot = json.loads(PORTABLE_INPUT.read_text(encoding="utf-8"))
    reference = json.loads(DEFAULT.read_text(encoding="utf-8"))
    plan = snapshot["plan"]
    axes = tuple(
        np.asarray(plan[key], dtype=float)
        for key in ("path_coordinates_sqrt_amu_angstrom", "dimensionless_grid")
    )
    path_axis, transverse_axis = axes
    shape = (len(path_axis), len(transverse_axis))
    samples = plan["samples"]
    source = reference["source"]
    mode = source["transverse_mode_one_based"]
    component, = [item["component"] for item in plan["components"] if item["transverse_mode_one_based"] == mode]
    coordinates = [
        (row["path_index"], row["dimensionless_transverse_coordinates"][0])
        for row in samples
    ]
    expected_coordinates = [
        (index, coordinate) for index in range(len(path_axis)) for coordinate in transverse_axis
    ]
    if any(row["component"] != component for row in samples) or coordinates != expected_coordinates:
        raise ValueError("portable formic-acid-dimer geometries do not cover the expected grid")
    geometries = np.asarray([row["geometry_angstrom"] for row in samples], dtype=float)
    geometries = geometries.reshape(shape + (len(plan["symbols"]), 3))
    # The metric depends only on the geometries and masses. The zero potential
    # supplies the manifold shape and is never used for a splitting calculation.
    manifold = build_curvilinear_tunneling_manifold(
        axes, geometries, np.zeros(shape), plan["masses_amu"],
        center_indices=tuple(int(np.argmin(np.abs(axis))) for axis in axes),
    )
    eigenvalues = np.linalg.eigvalsh(manifold.kinetic_metric)
    metric = {
        "minimum_metric_eigenvalue": float(eigenvalues.min()),
        "maximum_metric_eigenvalue": float(eigenvalues.max()),
        "maximum_off_diagonal_metric": float(np.max(np.abs(manifold.kinetic_metric[..., 0, 1]))),
    }
    recorded = reference["convergence"]
    boundary_probabilities = np.asarray(recorded["boundary_probabilities"], dtype=float)
    splittings = np.asarray(recorded["splittings_MHz"], dtype=float)
    checks = {
        "historical_sampling_plan_identity": (
            snapshot["source_sha256"].get(source["sampling_plan"]) == source["sampling_plan_sha256"]
        ),
        "molecular_grid_reproduced": shape == tuple(reference["surface"]["source_grid_shape"]),
        "full_metric_reproduced": (
            eigenvalues.min() > 0.0
            and metric["maximum_off_diagonal_metric"] > 0.0
            and all(np.isclose(value, reference["surface"][name], rtol=1e-8, atol=1e-10)
                    for name, value in metric.items())
        ),
        "archived_nonconvergence_is_supported": (
            recorded["converged"] is False
            and len(recorded["grid_shapes"]) == len(boundary_probabilities) == len(splittings) >= 2
            and np.all(np.isfinite(splittings))
            and np.all((0.0 <= boundary_probabilities) & (boundary_probabilities <= 1.0))
            and boundary_probabilities[-1] > 1e-3
            and abs(splittings[-1] - splittings[-2]) > recorded["tolerance_MHz"]
        ),
    }
    checks = {name: bool(value) for name, value in checks.items()}
    return {
        "schema": "matrix.lock.molecular_multidimensional_replay.v1",
        "scope": "Recomputed molecular metric and archived convergence audit",
        "snapshot_sha256": _sha256(PORTABLE_INPUT),
        "historical_report_sha256": _sha256(DEFAULT),
        "historical_source": source,
        "surface": metric,
        "checks": checks,
        "passed": all(checks.values()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--data-dir", type=Path, help="directory with the original sampling plan and energies")
    inputs.add_argument("--portable", action="store_true", help="recompute the metric from the tracked archive")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.portable and args.out is None:
        parser.error("--portable requires --out so the historical report remains intact")
    report = build_portable_report() if args.portable else build_report(args.data_dir or DATA)
    output = args.out or DEFAULT
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "checks": report["checks"]}, indent=2))
    return int(args.check and not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
