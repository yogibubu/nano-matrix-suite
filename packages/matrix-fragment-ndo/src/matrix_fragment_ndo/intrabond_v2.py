"""Quadratic-coupling intrabond correction fitted to LCB26 H/C/N/O data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from .intrabond import IntrabondChannel, IntrabondCorrection
from .model import FragmentNDOError


@dataclass(frozen=True)
class IntrabondClassParametersV2:
    amplitude_a_hartree: float
    linear_b_hartree_per_bohr: float
    quadratic_c_hartree_per_bohr2: float
    gap_at_median_hartree: float
    median_distance_bohr: float
    gap_log_slope_per_bohr: float


@dataclass(frozen=True)
class IntrabondGeminalModelV2:
    beta_per_bohr2: float
    classes: Mapping[str, IntrabondClassParametersV2]

    @classmethod
    def from_fit_report(cls, report: Mapping[str, object]) -> "IntrabondGeminalModelV2":
        if report.get("schema") != "matrix.localized_gfn2_lcb26_geminal_fit.v2":
            raise FragmentNDOError("unrecognized v2 intrabond fit report")
        classes = {
            name: IntrabondClassParametersV2(
                amplitude_a_hartree=float(values["amplitude_a_hartree"]),
                linear_b_hartree_per_bohr=float(values["linear_b_hartree_per_bohr"]),
                quadratic_c_hartree_per_bohr2=float(values["quadratic_c_hartree_per_bohr2"]),
                gap_at_median_hartree=float(values["gap_at_median_hartree"]),
                median_distance_bohr=float(values["median_distance_bohr"]),
                gap_log_slope_per_bohr=float(values["gap_log_slope_per_bohr"]),
            )
            for name, values in report["classes"].items()
        }
        return cls(beta_per_bohr2=float(report["beta_per_bohr2"]), classes=classes)


def radial_pair_energy_derivatives_v2(
    distance_bohr: float,
    parameters: IntrabondClassParametersV2,
    beta_per_bohr2: float,
) -> tuple[float, float, float]:
    """Return energy, radial force derivative, and radial curvature."""
    distance = float(distance_bohr)
    beta = float(beta_per_bohr2)
    a = float(parameters.amplitude_a_hartree)
    b = float(parameters.linear_b_hartree_per_bohr)
    c = float(parameters.quadratic_c_hartree_per_bohr2)
    gap = float(parameters.gap_at_median_hartree)
    median = float(parameters.median_distance_bohr)
    slope = float(parameters.gap_log_slope_per_bohr)
    if (not np.all(np.isfinite((distance, beta, a, b, c, gap, median, slope)))
            or distance <= 0.0 or beta <= 0.0 or gap <= 0.0):
        raise FragmentNDOError("fitted v2 intrabond parameters are invalid")
    x = distance - median
    envelope = float(np.exp(-beta * x * x))
    polynomial = a + b * x + c * x * x
    derivative = b + 2.0 * c * x
    q = envelope * polynomial
    dq = envelope * (derivative - 2.0 * beta * x * polynomial)
    d2q = envelope * (
        2.0 * c - 4.0 * beta * x * derivative
        + (4.0 * beta**2 * x**2 - 2.0 * beta) * polynomial
    )
    inverse_gap = float(np.exp(-slope * x)) / gap
    energy = -0.5 * inverse_gap * q * q
    first = -inverse_gap * (q * dq - 0.5 * slope * q * q)
    second = -inverse_gap * (
        dq * dq + q * d2q - 2.0 * slope * q * dq + 0.5 * slope * slope * q * q
    )
    return energy, first, second


def evaluate_intrabond_correction_v2(
    coordinates_bohr: np.ndarray,
    channels: Sequence[IntrabondChannel],
    model: IntrabondGeminalModelV2,
) -> IntrabondCorrection:
    """Evaluate the analytic fitted correction on a frozen bond graph."""
    xyz = np.asarray(coordinates_bohr, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.all(np.isfinite(xyz)):
        raise FragmentNDOError("intrabond coordinates must be finite atom_count by 3")
    gradient = np.zeros_like(xyz)
    hessian = np.zeros((xyz.size, xyz.size))
    energy = 0.0
    active = unsupported = 0
    for channel in channels:
        left, right = int(channel.atom_a), int(channel.atom_b)
        if left == right or min(left, right) < 0 or max(left, right) >= len(xyz):
            raise FragmentNDOError("intrabond channel has invalid atom indices")
        parameters = model.classes.get(channel.bond_class)
        if parameters is None:
            unsupported += 1
            continue
        delta = xyz[left] - xyz[right]
        distance = float(np.linalg.norm(delta))
        value, first, second = radial_pair_energy_derivatives_v2(
            distance, parameters, model.beta_per_bohr2
        )
        direction = delta / distance
        energy += value
        gradient[left] += first * direction
        gradient[right] -= first * direction
        projector = np.outer(direction, direction)
        block = second * projector + (first / distance) * (np.eye(3) - projector)
        l = slice(3 * left, 3 * left + 3)
        r = slice(3 * right, 3 * right + 3)
        hessian[l, l] += block
        hessian[r, r] += block
        hessian[l, r] -= block
        hessian[r, l] -= block
        active += 1
    return IntrabondCorrection(energy, gradient, hessian, active, unsupported)
