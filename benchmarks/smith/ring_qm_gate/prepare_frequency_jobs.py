#!/usr/bin/env python3
"""Project optimized landmarks onto their point groups and write Freq jobs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[3]
for source_root in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(source_root))

from matrix_chem import (  # noqa: E402
    analyze_molecular_symmetry,
    symmetry_projection_diagnostics,
    write_xyz,
)
from matrix_chem.symmetry import symmetrize_molecular_geometry  # noqa: E402
from matrix_gaussian import (  # noqa: E402
    read_gaussian_log_geometry,
    write_gaussian_point_input,
)


HERE = Path(__file__).resolve().parent
TARGET_GROUPS = {
    "chair_d3d": "D3d",
    "twist_boat_d2": "D2",
    "boat_c2v": "C2v",
    "half_chair_c2": "C2",
}
DETECTION_TOLERANCES_ANGSTROM = (1.0e-3, 3.0e-3, 1.0e-2, 3.0e-2, 5.0e-2)


def _detect_target_group(geometry, target_group: str):
    for tolerance in DETECTION_TOLERANCES_ANGSTROM:
        symmetry = analyze_molecular_symmetry(
            geometry,
            distance_tolerance=tolerance,
            inertia_tolerance=tolerance,
            max_rotation_order=6,
        )
        if symmetry.point_group.upper() == target_group.upper():
            return symmetry, tolerance, symmetry.point_group
    raise RuntimeError(f"optimized geometry cannot be assigned to target group {target_group}")


def main() -> None:
    optimization_results = HERE / "stationary_opt_results"
    frequency_inputs = HERE / "stationary_frequency_inputs"
    symmetrized_geometries = HERE / "stationary_symmetrized_geometries"
    frequency_inputs.mkdir(parents=True, exist_ok=True)
    symmetrized_geometries.mkdir(parents=True, exist_ok=True)
    records = []
    for name, target_group in TARGET_GROUPS.items():
        optimization_log = optimization_results / f"{name}.log"
        if not optimization_log.exists():
            continue
        text = optimization_log.read_text(encoding="utf-8", errors="replace")
        if "Optimization completed" not in text:
            raise RuntimeError(f"optimization did not complete: {optimization_log}")
        optimized = read_gaussian_log_geometry(optimization_log)
        assigned, tolerance, raw_assigned_group = _detect_target_group(
            optimized, target_group
        )
        projected = symmetrize_molecular_geometry(
            optimized,
            assigned,
            minimum_deviation_angstrom=0.0,
        )
        diagnostics = symmetry_projection_diagnostics(optimized, projected, assigned)
        verified, _verification_tolerance, raw_verified_group = _detect_target_group(
            projected,
            target_group,
        )
        if verified.point_group.upper() != target_group.upper():
            raise RuntimeError(
                f"projected {name} verifies as {verified.point_group}, expected {target_group}"
            )
        geometry_path = symmetrized_geometries / f"{name}.xyz"
        write_xyz(
            geometry_path,
            projected.atoms,
            projected.coordinates_angstrom,
            comment=f"{name}; MP2/cc-pVTZ optimized then projected to {target_group}",
        )
        job_dir = frequency_inputs / name
        input_path = job_dir / "gauin.gjf"
        write_gaussian_point_input(
            input_path,
            list(projected.atoms),
            projected.coordinates_angstrom,
            route="#p MP2/cc-pVTZ SCF=XQC Symmetry=Follow Freq",
            title=f"MATRIX ring frequency gate: {name}; projected {target_group}",
            charge=projected.charge or 0,
            multiplicity=projected.multiplicity or 1,
            link0=(f"%chk={name}_freq.chk", "%mem=32GB", "%nprocshared=8"),
            ensure_force=False,
        )
        records.append(
            {
                "name": name,
                "target_point_group": target_group,
                "raw_detector_point_group_before_projection": raw_assigned_group,
                "assigned_point_group_before_projection": assigned.point_group,
                "raw_detector_point_group_after_projection": raw_verified_group,
                "verified_point_group_after_projection": verified.point_group,
                "detection_tolerance_angstrom": tolerance,
                "projection_status": diagnostics.status,
                "projection_max_displacement_angstrom": diagnostics.max_displacement_angstrom,
                "projection_rms_displacement_angstrom": diagnostics.rms_displacement_angstrom,
                "optimization_log_sha256": hashlib.sha256(
                    optimization_log.read_bytes()
                ).hexdigest(),
                "symmetrized_geometry": str(geometry_path.relative_to(ROOT)),
                "frequency_input": str(input_path.relative_to(ROOT)),
            }
        )
    (HERE / "stationary_frequency_manifest.json").write_text(
        json.dumps(
            {
                "schema": "matrix.smith.ring-frequency-inputs.v1",
                "workflow": "OPTIMIZE_THEN_CARTESIAN_POINT_GROUP_PROJECT_THEN_FREQ",
                "records": records,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(records, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
