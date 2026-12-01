"""Classless perturbative intrabond correction with continuous synthons."""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, isfinite, sqrt
from typing import Sequence

import numpy as np

from .model import FragmentNDOError


ORDER_DECAY_BOHR = 0.30 * 1.8897261246257702


@dataclass(frozen=True)
class SynthonBondChannel:
    atom_a: int
    atom_b: int
    reference_order: float
    reference_distance_bohr: float
    reference_gap_hartree: float
    radial_center_bohr: float
    bonding_polarization: float
    chi_mean_centered: float
    chi_difference: float
    synthon_charge_difference: float
    synthon_delocalization_mean_centered: float
    synthon_pi_mean: float
    synthon_strain_mean: float


@dataclass(frozen=True)
class SynthonIntrabondModel:
    coefficients: tuple[float, ...]

    @classmethod
    def from_fit_report(cls, report: dict) -> "SynthonIntrabondModel":
        if report.get("schema") != "matrix.localized_gfn2_lcb26_intrabond_synthon_fit.v1":
            raise FragmentNDOError("unrecognized synthon intrabond fit report")
        values = tuple(float(value) for value in report["coefficients"])
        if len(values) != 16 or not all(map(isfinite, values)):
            raise FragmentNDOError("synthon intrabond fit requires 16 finite coefficients")
        return cls(values)


@dataclass(frozen=True)
class SynthonIntrabondResult:
    energy_hartree: float
    gradient_hartree_per_bohr: np.ndarray
    hessian_hartree_per_bohr2: np.ndarray | None
    active_channels: int


def radial_energy_derivatives(
    distance_bohr: float,
    channel: SynthonBondChannel,
    model: SynthonIntrabondModel,
) -> tuple[float, float, float]:
    """Return E, dE/dR, d²E/dR² for one intrabond excitation channel."""
    distance = float(distance_bohr)
    if (not isfinite(distance) or distance <= 0.0
            or channel.reference_order <= 0.0
            or channel.reference_distance_bohr <= 0.0
            or channel.reference_gap_hartree <= 0.0):
        raise FragmentNDOError("invalid synthon bond channel")
    (a0, a_order, a_chi_mean, a_chi_diff, a_orbital, a_charge,
     a_delocalization, a_pi, a_strain, b0, b_order, b_chi_diff, b_pi,
     c_radial, beta, gap_slope) = model.coefficients
    order = channel.reference_order * exp(
        -(distance - channel.reference_distance_bohr) / ORDER_DECAY_BOHR
    )
    order_delta = order - 1.0
    order_first = -order / ORDER_DECAY_BOHR
    order_second = order / ORDER_DECAY_BOHR**2
    x = distance - channel.radial_center_bohr
    amplitude = (
        a0 + a_order * order_delta
        + a_chi_mean * channel.chi_mean_centered
        + a_chi_diff * channel.chi_difference
        + a_orbital * (channel.bonding_polarization - 0.05)
        + a_charge * channel.synthon_charge_difference
        + a_delocalization * channel.synthon_delocalization_mean_centered
        + a_pi * channel.synthon_pi_mean
        + a_strain * channel.synthon_strain_mean
    )
    slope = (
        b0 + b_order * order_delta
        + b_chi_diff * channel.chi_difference
        + b_pi * channel.synthon_pi_mean
    )
    polynomial = amplitude + x * slope + c_radial * x**2
    polynomial_first = (
        a_order * order_first + slope + x * b_order * order_first
        + 2.0 * c_radial * x
    )
    polynomial_second = (
        a_order * order_second + 2.0 * b_order * order_first
        + x * b_order * order_second + 2.0 * c_radial
    )
    envelope = exp(-beta * x**2)
    q = envelope * polynomial
    dq = envelope * (polynomial_first - 2.0 * beta * x * polynomial)
    d2q = envelope * (
        polynomial_second - 4.0 * beta * x * polynomial_first
        + (4.0 * beta**2 * x**2 - 2.0 * beta) * polynomial
    )
    inverse_gap = exp(
        -gap_slope * (distance - channel.reference_distance_bohr)
    ) / channel.reference_gap_hartree
    energy = -0.5 * inverse_gap * q**2
    first = -inverse_gap * (q * dq - 0.5 * gap_slope * q**2)
    second = -inverse_gap * (
        dq**2 + q * d2q - 2.0 * gap_slope * q * dq
        + 0.5 * gap_slope**2 * q**2
    )
    return energy, first, second


def evaluate_synthon_intrabond_correction(
    coordinates_bohr: np.ndarray,
    channels: Sequence[SynthonBondChannel],
    model: SynthonIntrabondModel,
    *,
    compute_hessian: bool = False,
    fragment_ids: Sequence[int] | None = None,
) -> SynthonIntrabondResult:
    """Evaluate intrafragment channels; all descriptors except B(R) are frozen."""
    xyz = np.asarray(coordinates_bohr, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.all(np.isfinite(xyz)):
        raise FragmentNDOError("synthon intrabond coordinates must be finite N by 3")
    fragments = None if fragment_ids is None else tuple(int(value) for value in fragment_ids)
    if fragments is not None and len(fragments) != len(xyz):
        raise FragmentNDOError("fragment assignment must contain one id per atom")
    gradient = np.zeros_like(xyz)
    hessian = np.zeros((xyz.size, xyz.size)) if compute_hessian else None
    energy = 0.0
    for channel in channels:
        left, right = int(channel.atom_a), int(channel.atom_b)
        if left == right or min(left, right) < 0 or max(left, right) >= len(xyz):
            raise FragmentNDOError("synthon intrabond channel has invalid atom indices")
        if fragments is not None and fragments[left] != fragments[right]:
            raise FragmentNDOError("interfragment excitation is excluded")
        dx = float(xyz[left, 0] - xyz[right, 0])
        dy = float(xyz[left, 1] - xyz[right, 1])
        dz = float(xyz[left, 2] - xyz[right, 2])
        distance = sqrt(dx * dx + dy * dy + dz * dz)
        value, first, second = radial_energy_derivatives(distance, channel, model)
        scale = first / distance
        energy += value
        gradient[left, 0] += scale * dx
        gradient[left, 1] += scale * dy
        gradient[left, 2] += scale * dz
        gradient[right, 0] -= scale * dx
        gradient[right, 1] -= scale * dy
        gradient[right, 2] -= scale * dz
        if hessian is not None:
            direction = np.asarray((dx / distance, dy / distance, dz / distance))
            projector = np.outer(direction, direction)
            block = second * projector + (first / distance) * (np.eye(3) - projector)
            l = slice(3 * left, 3 * left + 3)
            r = slice(3 * right, 3 * right + 3)
            hessian[l, l] += block
            hessian[r, r] += block
            hessian[l, r] -= block
            hessian[r, l] -= block
    return SynthonIntrabondResult(energy, gradient, hessian, len(channels))
