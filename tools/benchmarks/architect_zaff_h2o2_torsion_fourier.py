"""Check the five-point even Fourier acquisition against saved H2O2 QM points."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "packages/matrix-architect/src"))
sys.path.insert(0, str(ROOT / "packages/matrix-chem/src"))

from matrix_architect import fit_zaff_reflection_symmetric_torsion  # noqa: E402
from matrix_chem.nonbonded import nonbonded_cartesian_hessian_components  # noqa: E402


HARTREE_TO_WAVENUMBER = 219474.63137
SCAN = ROOT / "tests/fixtures/pdvci_h2o2_torsion_scan_g16.npz"
ORIGIN = ROOT / "tests/fixtures/trinity_h2o2_torsion_scan_g16.json"
MINIMUM = ROOT / "benchmarks/trinity_esalci_h2o2_b3lyp/analytic_dipole_control.json"
CHARGES = ROOT / "data/lcb26/enriched/PCS2/hydrogen_peroxide.cm5_mayer.json"
REPORT = ROOT / "docs/reports/architect_zaff_h2o2_torsion_fourier_20261014.json"


def main() -> None:
    scan = np.load(SCAN)
    origin = json.loads(ORIGIN.read_text())
    minimum = json.loads(MINIMUM.read_text())
    angles = np.asarray(scan["angles_rad"], dtype=float)
    energy = np.asarray(scan["energy_hartree"], dtype=float)
    geometry = np.asarray(scan["geometry_bohr"], dtype=float)
    gradient = np.asarray(scan["gradient_hartree_per_bohr"], dtype=float).reshape(-1, 4, 3)
    axis = geometry[:, 1] - geometry[:, 0]
    axis /= np.linalg.norm(axis, axis=1)[:, None]
    dr_dphi = np.cross(axis, geometry[:, 3] - geometry[:, 1])
    phase_gradient = np.einsum("ni,ni->n", gradient[:, 3], dr_dphi)
    charges = np.asarray(json.loads(CHARGES.read_text())["cm5_charges_e"], dtype=float)

    def nonbonded(point: np.ndarray):
        return nonbonded_cartesian_hessian_components(
            point, (8, 8, 1, 1), ((0, 1), (0, 2), (1, 3)),
            charges=charges, charge_source="LCB26_PBE0_CM5_FROZEN",
            electrostatic=True, uff_vdw=True,
            vdw_model="damped_exppe_from_uff",
            vdw_damping_scale=0.8, vdw_damping_exponent=24,
            one_four_scale=1.0, electrostatic_model="gaussian_erf_all_pairs",
            topology_scaling="collective_all_pairs",
        )

    nonbonded_points = [nonbonded(point) for point in geometry]
    nonbonded_energy = np.asarray([point.total_energy for point in nonbonded_points])
    nonbonded_phase_gradient = np.asarray([
        np.dot(point.total_gradient.reshape(4, 3)[3], direction)
        for point, direction in zip(nonbonded_points, dr_dphi, strict=True)
    ])
    minimum_geometry = np.asarray(origin["reference_geometry_angstrom"]) / 0.529177210903
    minimum_nonbonded = nonbonded(minimum_geometry)
    residual_energy = energy - nonbonded_energy
    residual_phase_gradient = phase_gradient - nonbonded_phase_gradient
    chosen = np.asarray((0, 4, 8, 12), dtype=int)
    raw_fit = fit_zaff_reflection_symmetric_torsion(
        angles[chosen],
        energy[chosen],
        phase_gradient[chosen],
        minimum_angle_radian=float(origin["reference_dihedral_rad"]),
        minimum_energy_hartree=float(minimum["reference"]["g16_energy_hartree"]),
    )
    curvature_index = 8
    tangent = np.zeros(12)
    tangent[9:12] = dr_dphi[curvature_index]
    acceleration = np.zeros(12)
    acceleration[9:12] = np.cross(axis[curvature_index], dr_dphi[curvature_index])
    qm_curvature = (
        tangent @ scan["hessian_hartree_per_bohr2"][curvature_index] @ tangent
        + gradient[curvature_index].reshape(-1) @ acceleration
    )
    nonbonded_point = nonbonded_points[curvature_index]
    nonbonded_curvature = (
        tangent @ nonbonded_point.total @ tangent
        + nonbonded_point.total_gradient @ acceleration
    )
    fit = fit_zaff_reflection_symmetric_torsion(
        angles[chosen],
        residual_energy[chosen],
        residual_phase_gradient[chosen],
        minimum_angle_radian=float(origin["reference_dihedral_rad"]),
        minimum_energy_hartree=(
            float(minimum["reference"]["g16_energy_hartree"])
            - minimum_nonbonded.total_energy
        ),
        reference_curvature_hartree_per_radian2=float(qm_curvature - nonbonded_curvature),
        curvature_angle_radian=float(angles[curvature_index]),
    )
    held_out = np.setdiff1d(np.arange(len(angles)), chosen)
    raw_residual = np.asarray([raw_fit.energy(phi) for phi in angles]) - (energy - energy[0])
    energy_residual = (
        np.asarray([fit.energy(phi) for phi in angles])
        - (residual_energy - residual_energy[0])
    )
    gradient_residual = (
        np.asarray([fit.phase_gradient(phi) for phi in angles])
        - residual_phase_gradient
    )
    reflected = energy[1:12] - energy[-1:-12:-1]
    report = {
        "schema": "matrix.architect.h2o2_even_torsion_fourier.v1",
        "electronic_level": "G16.C02 B3LYP/6-31G(d), rigid torsion at fixed other internals",
        "fit_angles_degree": [0, 60, 120, 180],
        "minimum_angle_degree": float(np.degrees(origin["reference_dihedral_rad"])),
        "harmonic_order": 6,
        "curvature_angle_degree": float(np.degrees(angles[curvature_index])),
        "curvature_note": "The saved analytic Hessian is at 120 degrees, not at the exact reference minimum.",
        "fit_coefficients_hartree": fit.to_dict(),
        "raw_qm_fifth_harmonic_held_out_energy_max_cm_1": float(
            np.max(np.abs(raw_residual[held_out])) * HARTREE_TO_WAVENUMBER
        ),
        "raw_qm_fifth_harmonic_held_out_energy_rmse_cm_1": float(
            np.sqrt(np.mean(raw_residual[held_out] ** 2)) * HARTREE_TO_WAVENUMBER
        ),
        "nonbonded_model": "frozen CM5 Gaussian electrostatics plus damped UFF Exp-PE",
        "symmetry_reflection_max_cm_1": float(np.max(np.abs(reflected)) * HARTREE_TO_WAVENUMBER),
        "held_out_count": int(len(held_out)),
        "held_out_energy_max_cm_1": float(
            np.max(np.abs(energy_residual[held_out])) * HARTREE_TO_WAVENUMBER
        ),
        "held_out_energy_rmse_cm_1": float(
            np.sqrt(np.mean(energy_residual[held_out] ** 2)) * HARTREE_TO_WAVENUMBER
        ),
        "held_out_phase_gradient_max_hartree_per_radian": float(
            np.max(np.abs(gradient_residual[held_out]))
        ),
        "interpretation": (
            "Existing 24-point G16 scan validates a five-point symmetric Fourier fit "
            "to the residual QM minus frozen electrostatic and van der Waals surface. "
            "The sixth harmonic is constrained by the saved analytic curvature at "
            "120 degrees; an exact-minimum curvature is needed for the production fit. "
            "Other ZAFF internal coordinates remain fixed in this rigid-torsion check."
        ),
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in (
        "symmetry_reflection_max_cm_1",
        "held_out_count",
        "held_out_energy_max_cm_1",
        "held_out_energy_rmse_cm_1",
        "held_out_phase_gradient_max_hartree_per_radian",
    )}, indent=2))


if __name__ == "__main__":
    main()
