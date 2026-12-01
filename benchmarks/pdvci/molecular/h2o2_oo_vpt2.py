"""Periodic H2O2 torsion with the O--O stretch eliminated by VPT2.

Only the torsion is diagonalized.  The fixed ESALC-I quartic supplies the
O--O Taylor coefficients at each torsional angle; its linear term relaxes
the local harmonic reference.  Cubic second order and quartic first order
give the diagonal stretch correction.  No O--O oscillator state enters the
variational basis.
"""

import bootstrap  # noqa: F401

import json
from math import factorial

import numpy as np

from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_pdvci.diagonal_vpt2 import curvilinear_vpt2_ground, morse_vpt2_ground
from matrix_trinity.curvilinear_vpt2 import sonic_rovibrational_metric
from matrix_trinity.torsional_dvr import AMU_TO_ELECTRON_MASS, solve_periodic_torsion_dvr

from benchmarks.trinity_esalci_h2o2_b3lyp.compare import MASSES, h2o2_chart
from h2o2_fixed_internal_quartic import SCAN_REPORT, build_model, scanned_torsion_profile_cm


__all__ = ["curvilinear_vpt2_ground", "morse_vpt2_ground", "run"]


def stretching_coefficients(model, z: float) -> np.ndarray:
    """Pure O--O coefficients of the fixed quartic at one torsion angle."""
    coefficients = np.zeros(5)
    for powers, coefficient in model.coefficients_hartree.items():
        if any(powers[index] for index in (0, 1, 3, 4)):
            continue
        degree = powers[2]
        coefficients[degree] += coefficient * z**powers[5] * factorial(degree)
    return coefficients


def run(*, grid_count: int = 256) -> dict:
    model = build_model()
    scan = json.loads(SCAN_REPORT.read_text())
    geometry, _, _ = h2o2_chart(np.asarray(scan["reference_geometry_angstrom"]))
    phi = 2 * np.pi * np.arange(grid_count) / grid_count
    z = np.cos(phi) - np.cos(model.phi0)
    path = scanned_torsion_profile_cm(model, phi)
    correction = np.empty(grid_count)
    inertia = np.empty(grid_count)
    harmonic_length = np.empty(grid_count)
    for index, angle in enumerate(phi):
        internal = np.zeros(6)
        internal[5] = angle - model.phi0
        f = stretching_coefficients(model, z[index])
        if f[2] <= 0:
            raise ValueError("the fixed quartic loses positive O--O curvature")
        # Shift only the harmonic reference.  The fixed quartic coefficients
        # are not fitted anew at each point of the periodic scan.
        relaxed = -f[1] / f[2]
        internal[2] = relaxed
        metric = sonic_rovibrational_metric(geometry, internal, MASSES)[:6, :6]
        metric_step = 1e-3
        internal[2] = relaxed + metric_step
        metric_plus = sonic_rovibrational_metric(geometry, internal, MASSES)[2, 2]
        internal[2] = relaxed - metric_step
        metric_minus = sonic_rovibrational_metric(geometry, internal, MASSES)[2, 2]
        internal[2] = relaxed
        g0 = metric[2, 2]
        g1 = (metric_plus - metric_minus) / (2 * metric_step)
        g2 = (metric_plus + metric_minus - 2 * g0) / metric_step**2
        harmonic_length[index] = np.sqrt(
            g0 / (2 * AMU_TO_ELECTRON_MASS
                  * np.sqrt(g0 * f[2] / AMU_TO_ELECTRON_MASS)))
        f3 = f[3] + f[4] * relaxed
        f2 = f[2] + f[3] * relaxed + 0.5 * f[4] * relaxed**2
        if f2 <= 0:
            raise ValueError("the relaxed O--O reference is unstable")
        correction[index] = CM_PER_HARTREE * (
            f[1] * relaxed + f[2] * relaxed**2 / 2
            + f[3] * relaxed**3 / 6 + f[4] * relaxed**4 / 24
            + curvilinear_vpt2_ground(f2, f3, f[4], g0, g1, g2))
        # With all other small-amplitude coordinates frozen, the covariant
        # torsional metric is the inverse of the contravariant G block.
        inertia[index] = np.linalg.inv(metric)[5, 5]
    partner = (-np.arange(grid_count)) % grid_count
    raw_reflection_residual = float(np.max(abs(correction - correction[partner])))
    correction = 0.5 * (correction + correction[partner])
    inertia = 0.5 * (inertia + inertia[partner])
    result = solve_periodic_torsion_dvr(path + correction, inertia,
                                        level_count=8)
    gaps = result.energies_cm - result.energies_cm[0]
    return {
        "schema": "matrix.pdvci.h2o2.torsion_oo_vpt2.v1",
        "variational_coordinates": ["periodic torsion"],
        "perturbative_coordinates": ["O--O stretch: curvilinear VPT2 through G''"],
        "grid_count": grid_count,
        "splitting_cm": float(gaps[1]),
        "gaps_cm": gaps.tolist(),
        "stretch_correction_range_cm": [float(correction.min()), float(correction.max())],
        "stretch_harmonic_length_range_bohr": [float(harmonic_length.min()),
                                               float(harmonic_length.max())],
        "raw_metric_reflection_residual_cm": raw_reflection_residual,
        "reflection_residual_cm": float(np.max(abs(correction - correction[partner]))),
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
