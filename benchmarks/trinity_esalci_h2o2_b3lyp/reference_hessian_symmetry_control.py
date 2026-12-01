"""Audit C2 projection of the saved H2O2 reference Hessian without QM calls."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_gf.internal import gf_from_cartesian_hessian_and_gic_b_matrix

from .analytic_dipole_control import G16H2O2
from .compare import MASSES, align_eckart, cartesian_modes, h2o2_chart
from .property_symmetry_control import CHART_ACTION, COMPONENT_ACTION


ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "reference_hessian_symmetry_control.json"


def run() -> dict:
    prior = json.loads((ROOT / "comparison_single_mode.json").read_text())
    xyz = np.asarray(prior["optimized_geometry_angstrom"], dtype=float)
    reference = align_eckart(xyz / BOHR_TO_ANGSTROM, xyz / BOHR_TO_ANGSTROM)
    backend = G16H2O2(reference)
    point = backend.point(backend.reference_xyz)
    _, b, _ = h2o2_chart(xyz)
    action = np.zeros((12, 12))
    for atom, partner in enumerate((1, 0, 3, 2)):
        action[3 * atom:3 * atom + 3, 3 * partner:3 * partner + 3] = COMPONENT_ACTION
    hessian = np.asarray(point["hessian"], dtype=float)
    hessian = 0.5 * (hessian + hessian.T)
    projected = 0.5 * (hessian + action.T @ hessian @ action)
    projected = 0.5 * (projected + projected.T)
    jacobian = np.asarray(point["dipole_jacobian"], dtype=float)
    projected_jacobian = 0.5 * (
        jacobian + COMPONENT_ACTION.T @ jacobian @ action
    )

    def mode_report(field: np.ndarray) -> tuple[float, float, np.ndarray]:
        cartesian = cartesian_modes(field)
        cart_action = np.linalg.pinv(cartesian) @ action @ cartesian
        gf = gf_from_cartesian_hessian_and_gic_b_matrix(
            field, b, MASSES, gic_labels=tuple(f"mode-{i}" for i in range(6)),
        )
        internal_action = np.linalg.solve(
            gf.modes_internal, CHART_ACTION @ gf.modes_internal,
        )
        return (
            float(np.max(abs(cart_action - np.diag(np.diag(cart_action))))),
            float(np.max(abs(internal_action - np.diag(np.diag(internal_action))))),
            np.asarray(gf.frequencies_cm),
        )

    raw_cart, raw_internal, raw_frequencies = mode_report(hessian)
    clean_cart, clean_internal, clean_frequencies = mode_report(projected)
    report = {
        "schema": "matrix.trinity.h2o2.reference_symmetry_control.v1",
        "electronic_calculations": 0,
        "source": "saved B3LYP/6-31G* G16.C02 analytic reference Hessian",
        "hessian_c2_residual_hartree_per_bohr2": float(np.max(abs(hessian - projected))),
        "dipole_jacobian_c2_residual_au_per_bohr": float(np.max(abs(jacobian - projected_jacobian))),
        "projected_hessian_c2_residual": float(np.max(abs(projected - action.T @ projected @ action))),
        "projected_dipole_jacobian_c2_residual": float(np.max(abs(
            projected_jacobian - COMPONENT_ACTION.T @ projected_jacobian @ action))),
        "raw_cartesian_mode_action_offdiagonal_max": raw_cart,
        "projected_cartesian_mode_action_offdiagonal_max": clean_cart,
        "raw_esalci_mode_action_offdiagonal_max": raw_internal,
        "projected_esalci_mode_action_offdiagonal_max": clean_internal,
        "max_harmonic_frequency_change_cm": float(np.max(abs(raw_frequencies - clean_frequencies))),
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
