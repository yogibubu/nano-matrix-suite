"""Independent sinc-DVR check of one-mode GVPT2 transition moments."""

from __future__ import annotations

import json
from pathlib import Path
from math import sqrt

import numpy as np
from scipy.linalg import eigh

from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from matrix_trinity import (
    SonicPropertyDerivatives, SonicVPT2Input, solve_sonic_gvpt2,
    sonic_gvpt2_spectrum,
)
from matrix_trinity.gvpt2_spectroscopy import IR_TRANSITION_FACTOR


ROOT = Path(__file__).resolve().parent
FREQUENCY = 1500.0  # cm^-1
CUBIC = -100.0       # cm^-1 per dimensionless q^3
QUARTIC = 40.0       # cm^-1 per dimensionless q^4
D1, D2, D3 = 0.100, 0.020, 0.005  # atomic dipole units


def trinity(scale: float) -> dict:
    w = FREQUENCY
    f3, f4 = scale * CUBIC, scale**2 * QUARTIC
    d1, d2, d3 = D1, scale * D2, scale**2 * D3
    gamma = sqrt(w * CM_PER_HARTREE) / HESSIAN_EIGENVALUE_TO_CM
    field = SonicVPT2Input(
        harmonic_sonic=np.array([[(w / HESSIAN_EIGENVALUE_TO_CM)**2]]),
        cubic_sonic=np.array([[[f3 * gamma**3 / CM_PER_HARTREE]]]),
        quartic_sonic=np.array([[[[f4 * gamma**4 / CM_PER_HARTREE]]]]),
        metric_sonic=np.eye(1),
        metric_first_sonic=np.zeros((1, 1, 1)),
        metric_second_sonic=np.zeros((1, 1, 1, 1)),
        pseudopotential_cm=0.0,
    )
    dipole = SonicPropertyDerivatives(
        np.array([[d1], [0.0], [0.0]]),
        np.array([[[d2]], [[0.0]], [[0.0]]]),
        np.array([[[[d3]]], [[[0.0]]], [[[0.0]]]]),
    )
    solved = solve_sonic_gvpt2(field, max_quanta=2, resonance_policy="none")
    spectrum = sonic_gvpt2_spectrum(
        solved, dipole=dipole, field=field, transition_order="second",
    )
    # Rectilinear limit of the manuscript's explicit one-mode equations:
    # eta = b = f4, rho = sigma = f3.
    m10 = (d1 + d3 / 4 - 5 * d2 * f3 / (12 * w)
           + d1 * (-f4 / (16 * w) + 11 * f3**2 / (144 * w**2))) / sqrt(2)
    m20 = (d2 / 2 + d1 * f3 / (6 * w)) / sqrt(2)
    return {
        "transition_cm": spectrum.transition_energies_cm[1:3].tolist(),
        "moment_au": spectrum.dipole_moments_au[1:3, 0].tolist(),
        "intensity_km_mol": spectrum.ir_intensities_km_mol[1:3].tolist(),
        "closed_formula_moment_au": [m10, m20],
    }


def sinc_dvr(scale: float, *, grid_points: int, half_width: float = 8.0) -> dict:
    """Diagonalize T+V in coordinate space, without oscillator/PT operators."""
    w = FREQUENCY
    f3, f4 = scale * CUBIC, scale**2 * QUARTIC
    d1, d2, d3 = D1, scale * D2, scale**2 * D3
    q = np.linspace(-half_width, half_width, grid_points)
    step = float(q[1] - q[0])
    delta = np.arange(grid_points)[:, None] - np.arange(grid_points)[None, :]
    kinetic = np.empty((grid_points, grid_points))
    np.fill_diagonal(kinetic, np.pi**2 / (3 * step**2))
    off_diagonal = delta != 0
    kinetic[off_diagonal] = (
        2 * (-1.0)**delta[off_diagonal]
        / (step**2 * delta[off_diagonal]**2)
    )
    kinetic *= w / 2
    potential = w * q**2 / 2 + f3 * q**3 / 6 + f4 * q**4 / 24
    energies, vectors = eigh(
        kinetic + np.diag(potential), subset_by_index=(0, 2),
    )
    dipole = d1 * q + d2 * q**2 / 2 + d3 * q**3 / 6
    moments = np.array([
        abs(np.dot(vectors[:, 0] * dipole, vectors[:, level]))
        for level in (1, 2)
    ])
    transitions = energies[1:3] - energies[0]
    return {
        "transition_cm": transitions.tolist(),
        "moment_abs_au": moments.tolist(),
        "intensity_km_mol": (IR_TRANSITION_FACTOR * transitions * moments**2).tolist(),
    }


def run() -> dict:
    cases = {}
    for scale in (0.5, 1.0):
        pt = trinity(scale)
        grid_201 = sinc_dvr(scale, grid_points=201)
        grid_301 = sinc_dvr(scale, grid_points=301)
        grid_401 = sinc_dvr(scale, grid_points=401)
        boundary_351 = sinc_dvr(scale, grid_points=351, half_width=7.0)
        if not np.allclose(pt["moment_au"], pt["closed_formula_moment_au"],
                           rtol=0, atol=1e-12):
            raise AssertionError("TRINITY disagrees with the closed one-mode equations")
        grid_difference = float(np.max(abs(
            np.asarray(grid_301["transition_cm"])
            - np.asarray(grid_401["transition_cm"])
        )))
        if grid_difference > 1e-6:
            raise AssertionError("DVR transition energies are not grid-converged")
        boundary_difference = float(np.max(abs(
            np.asarray(boundary_351["transition_cm"])
            - np.asarray(grid_401["transition_cm"])
        )))
        if boundary_difference > 1e-6:
            raise AssertionError("DVR transition energies depend on the boundary")
        cases[str(scale)] = {
            "trinity_pt2": pt,
            "dvr_201": grid_201,
            "dvr_301": grid_301,
            "dvr_401": grid_401,
            "dvr_351_halfwidth_7": boundary_351,
            "dvr_grid_max_energy_change_cm": grid_difference,
            "dvr_boundary_max_energy_change_cm": boundary_difference,
            "pt2_minus_dvr_transition_cm": (
                np.asarray(pt["transition_cm"])
                - np.asarray(grid_401["transition_cm"])
            ).tolist(),
            "pt2_minus_dvr_moment_abs_au": (
                abs(np.asarray(pt["moment_au"]))
                - np.asarray(grid_401["moment_abs_au"])
            ).tolist(),
        }
    payload = {
        "schema": "matrix.trinity.one_mode_dvr_validation.v1",
        "potential_cm": "1500 q^2/2 + scale*(-100) q^3/6 + scale^2*40 q^4/24",
        "dipole_au": "0.100 q + scale*0.020 q^2/2 + scale^2*0.005 q^3/6",
        "kinetic_cm": "-1500 d^2/(2 dq^2)",
        "dvr_interval": [-8.0, 8.0],
        "cases": cases,
    }
    (ROOT / "comparison.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload


if __name__ == "__main__":
    result = run()
    for scale, case in result["cases"].items():
        print(scale, case["pt2_minus_dvr_transition_cm"],
              case["pt2_minus_dvr_moment_abs_au"])
