"""Isolate the rectilinear J=0 Coriolis operator from a saved Hessian.

This evaluates the explicit zeta/inertia contraction, without changing the
potential, the Eckart metric, or any electronic-structure data.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.constants import atomic_mass, c, h, physical_constants

from matrix_gaussian import read_gaussian_fchk
from matrix_gaussian.fchk import lower_to_symmetric
from matrix_trinity.keymaker_esalci_gvpt2 import _eckart_projected_cartesian_modes

from benchmarks.trinity_esalci_water_b3lyp.compare import MASSES


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "h2o/reference/h2o_anharm.fchk"
REPORT = ROOT / "h2o/coriolis_isolation.json"
BOHR_M = physical_constants["Bohr radius"][0]


def run() -> dict:
    reference = read_gaussian_fchk(SOURCE)
    xyz = np.asarray(reference.cartesian_coordinates_bohr).reshape(-1, 3)
    masses = np.asarray(MASSES, dtype=float)
    frequencies, cartesian_modes = _eckart_projected_cartesian_modes(
        lower_to_symmetric(reference.cartesian_hessian_lower), xyz, masses, 3,
    )
    centered = xyz - np.average(xyz, axis=0, weights=masses)
    inertia = np.einsum("a,ai,aj->ij", masses, centered, centered)
    inertia = np.trace(inertia) * np.eye(3) - inertia
    inertia_values, principal_axes = np.linalg.eigh(inertia)
    rotational_cm = h / (8 * np.pi**2 * c * 100 * atomic_mass * BOHR_M**2
                         * inertia_values)
    weighted_modes = (cartesian_modes.reshape(len(masses), 3, -1)
                      * np.sqrt(masses)[:, None, None])
    zeta = np.array([
        [np.sum(np.cross(weighted_modes[:, :, i], weighted_modes[:, :, j]), axis=0)
         for j in range(len(frequencies))]
        for i in range(len(frequencies))
    ]) @ principal_axes
    kappa = np.einsum("a,ija,ija->ij", 2 * rotational_cm, zeta, zeta)
    ratio = frequencies[:, None] / frequencies[None, :]
    chi = 0.5 * kappa * (ratio + 1 / ratio)
    np.fill_diagonal(chi, 0.0)
    shifts = 0.5 * np.sum(chi, axis=1)
    zero_point_nonscalar = sum(
        0.5 * kappa[i, j] * (0.25 * (ratio[i, j] + 1 / ratio[i, j]) - 0.5)
        for i in range(len(frequencies)) for j in range(i + 1, len(frequencies))
    )
    # Independent oscillator-matrix check of the dominant bend/antisymmetric
    # pair, including the noncommuting p-q ordering of the Coriolis operator.
    annihilation = np.diag(np.sqrt(np.arange(1, 5)), 1)
    q = (annihilation + annihilation.T) / np.sqrt(2)
    p = 1j * (annihilation.T - annihilation) / np.sqrt(2)
    ratio_02 = frequencies[2] / frequencies[0]
    angular = (np.sqrt(ratio_02) * np.kron(q, p)
               - np.kron(p, q) / np.sqrt(ratio_02))
    direct = sum(rotational_cm[axis] * zeta[0, 2, axis]**2
                 * (angular @ angular) for axis in range(3))
    direct_shift = float(np.real(direct[5, 5] - direct[0, 0]))
    pair_shift = float(0.5 * chi[0, 2])
    if abs(direct_shift - pair_shift) > 1e-9:
        raise AssertionError("Coriolis contraction and oscillator operator disagree")
    # The Watson scalar is state independent and cancels from every band origin.
    report = {
        "schema": "matrix.trinity.isolated_rectilinear_coriolis.v1",
        "source": str(SOURCE),
        "harmonic_cm": frequencies.tolist(),
        "rotational_constants_principal_cm": rotational_cm.tolist(),
        "zeta_principal": zeta.tolist(),
        "delta_chi_coriolis_cm": chi.tolist(),
        "fundamental_shift_coriolis_cm": shifts.tolist(),
        "zero_point_shift_excluding_watson_cm": float(zero_point_nonscalar),
        "dominant_pair_ho_matrix_shift_cm": direct_shift,
        "interpretation": "explicit J=0 Coriolis operator only; not the net I/C difference",
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    result = run()
    print("fundamental Coriolis shifts (cm^-1):",
          result["fundamental_shift_coriolis_cm"])
