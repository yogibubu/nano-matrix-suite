"""Interpolate acquired Qim/Q5 energies and active gradients for a 2D DVR.

The electronic surface comes from constrained B3LYP-D3BJ calculations with
19 inactive modes relaxed. Their harmonic ZPE is evaluated on the valley.
"""

from __future__ import annotations

import json
from typing import Callable

import numpy as np
from scipy.interpolate import CubicHermiteSpline, CubicSpline

from explicit_transverse_2d import HARTREE_TO_CM, HERE, RESULTS, path_data, solve_2d
from metric_transverse import relaxed_bath_metric


Q_NODES = (0., .2, .4, .6, .8, 1., 1.2)
T_NODES = (-1.2, -.8, -.4, 0., .4, .8, 1.2)


def acquired_surface() -> tuple[Callable[[np.ndarray, np.ndarray], np.ndarray], dict]:
    valley_energies = []
    energies = np.zeros((len(Q_NODES), len(T_NODES)))
    derivatives = np.zeros_like(energies)
    for i, q in enumerate(Q_NODES):
        valley = json.loads((HERE / f"Q{q:.5f}" / "optimized.json").read_text())
        valley_energies.append(float(valley["energy_hartree"]))
        for j, t in enumerate(T_NODES):
            if t == 0:
                energies[i, j] = valley_energies[-1]
                derivatives[i, j] = 0.
            else:
                path = HERE / f"S_q{q:.5f}_t{t:+.5f}" / "optimized.json"
                record = json.loads(path.read_text())
                if abs(record["q_im_sqrt_amu_angstrom"] - q) > 1e-8:
                    raise ValueError(f"wrong Qim in {path}")
                energies[i, j] = record["energy_hartree"]
                derivatives[i, j] = record["active_transverse_gradient"]
    reference = min(valley_energies)
    energy_cm = (energies - reference) * HARTREE_TO_CM
    derivative_cm = derivatives * HARTREE_TO_CM
    hermite = CubicHermiteSpline(T_NODES, energy_cm, derivative_cm, axis=1)
    # Positive curvature beyond the last sampled displacements keeps the
    # numerical box confining without using a global quartic extrapolation.
    negative_curvature = np.maximum((derivative_cm[:, 1] - derivative_cm[:, 0]) / .4, 0.)
    positive_curvature = np.maximum((derivative_cm[:, -1] - derivative_cm[:, -2]) / .4, 0.)

    def potential(abs_q: np.ndarray, t_grid: np.ndarray) -> np.ndarray:
        clipped = np.clip(t_grid, T_NODES[0], T_NODES[-1])
        values = np.asarray(hermite(clipped))  # sampled Q x requested T
        for j, t in enumerate(t_grid):
            if t < T_NODES[0]:
                delta = t - T_NODES[0]
                values[:, j] += derivative_cm[:, 0] * delta + .5 * negative_curvature * delta**2
            elif t > T_NODES[-1]:
                delta = t - T_NODES[-1]
                values[:, j] += derivative_cm[:, -1] * delta + .5 * positive_curvature * delta**2
        if np.min(values) < -1e-3:
            raise ValueError("acquired transverse potential fell below the electronic minimum")
        q_interpolation = CubicSpline(
            Q_NODES, values,
            bc_type=((1, np.zeros(values.shape[1])), "natural"), axis=0,
        )
        return np.asarray(q_interpolation(abs_q))

    metadata = {
        "q_nodes": list(Q_NODES), "t_nodes": list(T_NODES),
        "sampled_electronic_energies_cm": energy_cm.tolist(),
        "sampled_active_gradients_cm_per_sqrt_amu_angstrom": derivative_cm.tolist(),
        "negative_tail_curvature_cm_per_amu_angstrom2": negative_curvature.tolist(),
        "positive_tail_curvature_cm_per_amu_angstrom2": positive_curvature.tolist(),
    }
    return potential, metadata


def main() -> None:
    surface, metadata = acquired_surface()
    q, electronic, center, stiffness, inactive_zpe = path_data()
    calculations = []
    for halfwidth, nq, nt in ((1.2, 360, 80), (1.4, 480, 100),
                              (1.6, 600, 120)):
        result = solve_2d(q, electronic, center, stiffness, inactive_zpe,
                          qmax=1.2, transverse_halfwidth=halfwidth,
                          nq=nq, nt=nt, electronic_surface=surface)
        calculations.append(result)
        print(halfwidth, nq, nt, result["splitting_cm"], flush=True)
    metric = relaxed_bath_metric()
    for halfwidth, nq, nt in ((1.4, 480, 100), (1.6, 600, 120),
                              (1.6, 720, 120)):
        result = solve_2d(q, electronic, center, stiffness, inactive_zpe,
                          qmax=1.2, transverse_halfwidth=halfwidth,
                          nq=nq, nt=nt, electronic_surface=surface,
                          metric_surface=metric)
        calculations.append(result)
        print("full metric", halfwidth, nq, nt, result["splitting_cm"], flush=True)
    output = {
        "status": "explicit 2D electronic surface with 19 relaxed modes and valley harmonic ZPE",
        "interpolation": "Hermite in transverse displacement from acquired energies and gradients; even cubic spline in Qim",
        "surface": metadata,
        "calculations": calculations,
    }
    (RESULTS / "acquired_transverse_2d.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
