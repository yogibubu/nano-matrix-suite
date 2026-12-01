"""Parity-resolved 1D DVR on the symmetry-paired, relaxed Qim surface.

The localized well states are explicitly (even +/- odd)/sqrt(2). This is an
electronic-surface diagnostic: transverse zero-point and kinetic couplings are
not included, so its splitting is not a final multidimensional prediction.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.sparse import diags
from scipy.sparse.linalg import eigsh


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
KINETIC_CM = 16.857629206
HARTREE_TO_CM = 219474.6313705


def acquired_points() -> tuple[np.ndarray, np.ndarray]:
    records = []
    for path in HERE.glob("Q*/optimized.json"):
        record = json.loads(path.read_text())
        q = float(record["q_im_sqrt_amu_angstrom"])
        if abs(float(record["partner_q_im_sqrt_amu_angstrom"]) + q) > 1e-6:
            raise ValueError(f"symmetry partner failed for {path}")
        records.append((q, float(record["energy_hartree"])))
    records.sort()
    q, energies = np.asarray(records).T
    if len(q) < 6 or q[0] != 0 or not np.allclose(np.diff(q), .1, atol=1e-8):
        raise ValueError("need the complete 0.0, 0.1, ... constrained-Qim grid")
    return q, (energies - energies.min()) * HARTREE_TO_CM


def solve(q: np.ndarray, potential: np.ndarray, qmax: float, n: int) -> dict:
    if qmax > q[-1] + 1e-9 or qmax <= q[np.argmin(potential)]:
        raise ValueError("outer boundary must lie beyond the well and within acquired data")
    spline = CubicSpline(q, potential, bc_type=((1, 0.0), "natural"))
    grid = np.linspace(-qmax, qmax, n + 2)[1:-1]
    step = grid[1] - grid[0]
    values = spline(abs(grid))
    kinetic = KINETIC_CM / step**2
    hamiltonian = diags((-kinetic * np.ones(n - 1),
                         2 * kinetic + values,
                         -kinetic * np.ones(n - 1)), (-1, 0, 1), format="csr")
    energies, vectors = eigsh(hamiltonian, k=4, which="SA", tol=1e-10)
    order = np.argsort(energies)
    energies, vectors = energies[order], vectors[:, order]
    parity = [float(vectors[:, i] @ vectors[::-1, i]) for i in range(4)]
    if parity[0] < .999 or parity[1] > -.999:
        raise ValueError("ground doublet lacks exact even/odd parity")
    even = vectors[:, 0]
    odd = vectors[:, 1]
    if np.sum(grid * (even + odd)**2) < 0:
        odd = -odd
    localized_right = (even + odd) / np.sqrt(2)
    localized_left = (even - odd) / np.sqrt(2)
    return {
        "qmax": qmax, "grid_interior_points": n,
        "levels_cm": energies.tolist(),
        "parity_expectations": parity,
        "splitting_cm": float(energies[1] - energies[0]),
        "localized_right_mean_q": float(np.sum(grid * localized_right**2)),
        "localized_left_mean_q": float(np.sum(grid * localized_left**2)),
        "localized_state_overlap": float(localized_left @ localized_right),
        "outer_potential_cm": float(spline(qmax)),
    }


def main() -> None:
    q, potential = acquired_points()
    calculations = [solve(q, potential, qmax, n)
                    for qmax in (.6, .7, .8, .9, 1.0, 1.1, 1.2)
                    if qmax <= q[-1] + 1e-9
                    for n in (600, 1200)]
    result = {
        "status": "symmetry-resolved electronic 1D diagnostic, not final 2D/3D splitting",
        "coordinate": "TS imaginary normal mode Qim, mass-weighted sqrt(amu) angstrom",
        "symmetry": "C2-related minima; V(-Qim)=V(+Qim) exactly",
        "localized_states": "(psi_even +/- psi_odd)/sqrt(2)",
        "positive_q_grid": q.tolist(), "positive_q_potential_cm": potential.tolist(),
        "calculations": calculations,
    }
    (RESULTS / "symmetric_qim_dvr.json").write_text(json.dumps(result, indent=2) + "\n")
    for row in calculations:
        print(row["qmax"], row["grid_interior_points"], row["splitting_cm"],
              row["localized_left_mean_q"], row["localized_right_mean_q"])


if __name__ == "__main__":
    main()
