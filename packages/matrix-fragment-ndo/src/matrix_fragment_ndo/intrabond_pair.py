"""Parametric perturbative correction restricted to one bond or fragment."""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, isfinite, sqrt
from typing import Mapping, Sequence

import numpy as np

from .model import FragmentNDOError


ELECTRONEGATIVITY = {"H": 2.20, "C": 2.55, "N": 3.04, "O": 3.44}
ORDER_DECAY_BOHR = 0.30 * 1.8897261246257702


@dataclass(frozen=True)
class IntrabondPairChannel:
    atom_a: int
    atom_b: int
    bond_class: str
    reference_order: float
    reference_distance_bohr: float
    bonding_polarization: float


@dataclass(frozen=True)
class IntrabondPairClass:
    amplitude_hartree: float
    gap_at_median_hartree: float
    median_distance_bohr: float
    gap_log_slope_per_bohr: float
    median_pauling_order: float
    median_bonding_polarization: float


@dataclass(frozen=True)
class IntrabondPairModel:
    b0_hartree_per_bohr: float
    b_order_hartree_per_bohr: float
    b_electronegativity_hartree_per_bohr: float
    b_polarization_hartree_per_bohr: float
    c_hartree_per_bohr2: float
    beta_per_bohr2: float
    classes: Mapping[str, IntrabondPairClass]

    @classmethod
    def from_fit_report(cls, report: Mapping[str, object]) -> "IntrabondPairModel":
        if report.get("schema") != "matrix.localized_gfn2_lcb26_intrabond_fit.hierarchical.v1":
            raise FragmentNDOError("unrecognized intrabond pair fit report")
        coefficients = [float(value) for value in report["shared_coefficients"]]
        if len(coefficients) != 6:
            raise FragmentNDOError("intrabond pair fit requires six shared coefficients")
        classes = {
            name: IntrabondPairClass(
                amplitude_hartree=float(values["amplitude_a_hartree"]),
                gap_at_median_hartree=float(values["gap_at_median_hartree"]),
                median_distance_bohr=float(values["median_distance_bohr"]),
                gap_log_slope_per_bohr=float(values["gap_log_slope_per_bohr"]),
                median_pauling_order=float(values["median_pauling_order"]),
                median_bonding_polarization=float(values["median_bonding_polarization"]),
            )
            for name, values in report["classes"].items()
        }
        return cls(*coefficients, classes)


@dataclass(frozen=True)
class IntrabondPairResult:
    energy_hartree: float
    gradient_hartree_per_bohr: np.ndarray
    hessian_hartree_per_bohr2: np.ndarray | None
    active_channels: int
    unsupported_channels: int


def radial_pair_energy_derivatives(
    distance_bohr: float,
    channel: IntrabondPairChannel,
    parameters: IntrabondPairClass,
    model: IntrabondPairModel,
) -> tuple[float, float, float]:
    """Evaluate the local -K²/[2(ε*−ε)] term and radial derivatives."""
    distance = float(distance_bohr)
    reference_order = float(channel.reference_order)
    reference_distance = float(channel.reference_distance_bohr)
    polarization = float(channel.bonding_polarization)
    beta = float(model.beta_per_bohr2)
    gap = float(parameters.gap_at_median_hartree)
    if (not all(map(isfinite, (
        distance, reference_order, reference_distance, polarization, beta, gap,
    ))) or min(distance, reference_order, reference_distance, beta, gap) <= 0.0
            or not 0.0 <= polarization <= 1.0):
        raise FragmentNDOError("invalid intrabond pair descriptor or parameter")
    pair = channel.bond_class[:2]
    if len(pair) != 2 or any(symbol not in ELECTRONEGATIVITY for symbol in pair):
        raise FragmentNDOError("unsupported intrabond pair electronegativity")
    delta_chi = abs(ELECTRONEGATIVITY[pair[0]] - ELECTRONEGATIVITY[pair[1]])
    order = reference_order * exp(-(distance - reference_distance) / ORDER_DECAY_BOHR)
    order_first = -order / ORDER_DECAY_BOHR
    order_second = order / ORDER_DECAY_BOHR**2
    x = distance - parameters.median_distance_bohr
    slope = (
        model.b0_hartree_per_bohr
        + model.b_order_hartree_per_bohr * (order - parameters.median_pauling_order)
        + model.b_electronegativity_hartree_per_bohr * delta_chi
        + model.b_polarization_hartree_per_bohr * (
            polarization - parameters.median_bonding_polarization
        )
    )
    polynomial = parameters.amplitude_hartree + x * slope + model.c_hartree_per_bohr2 * x**2
    polynomial_first = (
        slope + x * model.b_order_hartree_per_bohr * order_first
        + 2.0 * model.c_hartree_per_bohr2 * x
    )
    polynomial_second = (
        2.0 * model.b_order_hartree_per_bohr * order_first
        + x * model.b_order_hartree_per_bohr * order_second
        + 2.0 * model.c_hartree_per_bohr2
    )
    envelope = exp(-beta * x**2)
    q = envelope * polynomial
    dq = envelope * (polynomial_first - 2.0 * beta * x * polynomial)
    d2q = envelope * (
        polynomial_second - 4.0 * beta * x * polynomial_first
        + (4.0 * beta**2 * x**2 - 2.0 * beta) * polynomial
    )
    gap_slope = parameters.gap_log_slope_per_bohr
    inverse_gap = exp(-gap_slope * x) / gap
    energy = -0.5 * inverse_gap * q**2
    first = -inverse_gap * (q * dq - 0.5 * gap_slope * q**2)
    second = -inverse_gap * (
        dq**2 + q * d2q - 2.0 * gap_slope * q * dq
        + 0.5 * gap_slope**2 * q**2
    )
    return energy, first, second


def evaluate_intrabond_pair_correction(
    coordinates_bohr: np.ndarray,
    channels: Sequence[IntrabondPairChannel],
    model: IntrabondPairModel,
    *,
    compute_hessian: bool = False,
    fragment_ids: Sequence[int] | None = None,
) -> IntrabondPairResult:
    """Evaluate only intrafragment pair channels and their analytic response."""
    xyz = np.asarray(coordinates_bohr, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.all(np.isfinite(xyz)):
        raise FragmentNDOError("intrabond coordinates must be finite atom_count by 3")
    fragments = None if fragment_ids is None else tuple(int(value) for value in fragment_ids)
    if fragments is not None and len(fragments) != len(xyz):
        raise FragmentNDOError("fragment assignment must contain one id per atom")
    gradient = np.zeros_like(xyz)
    hessian = np.zeros((xyz.size, xyz.size)) if compute_hessian else None
    energy = 0.0
    active = unsupported = 0
    for channel in channels:
        left, right = int(channel.atom_a), int(channel.atom_b)
        if left == right or min(left, right) < 0 or max(left, right) >= len(xyz):
            raise FragmentNDOError("intrabond channel has invalid atom indices")
        if fragments is not None and fragments[left] != fragments[right]:
            raise FragmentNDOError("interfragment pair is excluded from the local correction")
        parameters = model.classes.get(channel.bond_class)
        if parameters is None:
            unsupported += 1
            continue
        dx = float(xyz[left, 0] - xyz[right, 0])
        dy = float(xyz[left, 1] - xyz[right, 1])
        dz = float(xyz[left, 2] - xyz[right, 2])
        distance = sqrt(dx * dx + dy * dy + dz * dz)
        value, first, second = radial_pair_energy_derivatives(
            distance, channel, parameters, model
        )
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
        active += 1
    return IntrabondPairResult(energy, gradient, hessian, active, unsupported)
