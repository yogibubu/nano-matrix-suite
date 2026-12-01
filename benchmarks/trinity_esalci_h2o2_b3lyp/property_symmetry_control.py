"""Audit the C2 covariance of saved H2O2 ESALC-I dipole derivatives."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_trinity import SonicPropertyDerivatives, SonicVPT2Input
from matrix_trinity import project_sonic_property_derivatives
from matrix_trinity import solve_sonic_gvpt2, sonic_gvpt2_spectrum
from matrix_trinity.gvpt2_spectroscopy import IR_TRANSITION_FACTOR

from benchmarks.trinity_esalci_h2o2_b3lyp.compare import h2o2_chart
from benchmarks.trinity_esalci_h2o2_b3lyp.morse_reduced_control import ARCHIVE


ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "property_symmetry_control.json"
COMPONENT_ACTION = np.diag((-1.0, -1.0, 1.0))
CHART_ACTION = np.diag((1.0, -1.0, 1.0, 1.0, -1.0, 1.0))


def run() -> dict:
    with np.load(ARCHIVE) as saved:
        field = SonicVPT2Input(**{
            name: saved[name] for name in (
                "harmonic_sonic", "cubic_sonic", "quartic_sonic", "metric_sonic",
                "metric_first_sonic", "metric_second_sonic", "pseudopotential_cm",
            )
        })
        dipole = SonicPropertyDerivatives(**{
            name: saved[f"dipole_{name}"] for name in ("first", "second", "third")
        })
        displacement = saved["displacement_per_q"]
    reference = json.loads((ROOT / "comparison_single_mode.json").read_text())
    xyz_angstrom = np.asarray(reference["optimized_geometry_angstrom"])
    geometry, b, _ = h2o2_chart(xyz_angstrom)
    zero = geometry(np.zeros(6))
    exchange = (1, 0, 3, 2)
    geometry_residual_angstrom = float(np.max(abs(
        zero - zero[list(exchange)] @ COMPONENT_ACTION.T))) * BOHR_TO_ANGSTROM
    if geometry_residual_angstrom > 1e-5:
        raise AssertionError("reference H2O2 geometry is not sufficiently C2 symmetric")
    h = 1e-5
    tangent = np.column_stack([
        ((geometry(h * np.eye(6)[i]) - geometry(-h * np.eye(6)[i]))
         / (2 * h)).reshape(-1) for i in range(6)
    ])
    cartesian_action = np.zeros((12, 12))
    for atom, partner in enumerate(exchange):
        cartesian_action[3 * atom:3 * atom + 3, 3 * partner:3 * partner + 3] = COMPONENT_ACTION
    measured_chart_action = b @ cartesian_action @ tangent
    chart_action_residual = float(np.max(abs(measured_chart_action - CHART_ACTION)))
    if chart_action_residual > 1e-4:
        raise AssertionError("C2 action does not match the ESALC-I chart parities")

    mode_action = np.linalg.solve(displacement, CHART_ACTION @ displacement)
    projected = project_sonic_property_derivatives(
        dipole, mode_action, COMPONENT_ACTION)
    solution = solve_sonic_gvpt2(field, max_quanta=2, max_states=30,
                                 resonance_policy="none")
    raw = sonic_gvpt2_spectrum(solution, field=field, dipole=dipole,
                               transition_order="second")
    clean = sonic_gvpt2_spectrum(solution, field=field, dipole=projected,
                                 transition_order="second")
    original = np.asarray(reference["esalci"]["fundamental_ir_km_mol"])
    bands = []
    for mode in range(6):
        state = tuple(int(i == mode) for i in range(6))
        index = raw.states.index(state)
        moment = clean.dipole_moments_au[index]
        rows = {
            "mode_zero_based": mode,
            "harmonic_cm": float(solution.frequencies_cm[mode]),
            "raw_ir_km_mol": float(raw.ir_intensities_km_mol[index]),
            "projected_ir_km_mol": float(clean.ir_intensities_km_mol[index]),
            "projected_moment_au": moment.tolist(),
        }
        if mode == 1:
            rows["forbidden_xy_ir_km_mol"] = float(
                IR_TRANSITION_FACTOR * clean.transition_energies_cm[index]
                * np.dot(moment[:2], moment[:2]))
            rows["raw_forbidden_xy_ir_km_mol"] = float(
                IR_TRANSITION_FACTOR * raw.transition_energies_cm[index]
                * np.dot(raw.dipole_moments_au[index, :2], raw.dipole_moments_au[index, :2]))
        bands.append(rows)
    if np.max(abs([band["raw_ir_km_mol"] for band in bands] - original)) > 1e-8:
        raise AssertionError("saved field and published reduced-stencil intensities disagree")
    if bands[1]["forbidden_xy_ir_km_mol"] > 1e-5:
        raise AssertionError("symmetry-projected OO dipole still has forbidden intensity")
    report = {
        "schema": "matrix.trinity.h2o2_property_symmetry_control.v1",
        "field_archive": str(ARCHIVE),
        "electronic_calculations": 0,
        "reference_c2_residual_angstrom": geometry_residual_angstrom,
        "chart_action_residual": chart_action_residual,
        "mode_action_offdiagonal_max": float(np.max(abs(
            mode_action - np.diag(np.diag(mode_action))))),
        "field_policy": "unchanged; only D1/D2/D3 projected under C2",
        "bands": bands,
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
