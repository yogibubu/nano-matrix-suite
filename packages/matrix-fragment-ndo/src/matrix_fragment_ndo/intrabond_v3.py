"""Bond-order and local-orbital-polarization intrabond correction."""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, isfinite, sqrt
from typing import Mapping, Sequence

import numpy as np

from .model import FragmentNDOError


PAULING_ELECTRONEGATIVITY = {"H": 2.20, "C": 2.55, "N": 3.04, "O": 3.44}
BOND_ORDER_DECAY_BOHR = 0.30 * 1.8897261246257702


@dataclass(frozen=True)
class IntrabondChannelV3:
    atom_a: int
    atom_b: int
    bond_class: str
    reference_order: float
    reference_distance_bohr: float
    bonding_polarization: float


@dataclass(frozen=True)
class IntrabondClassParametersV3:
    amplitude_a_hartree: float
    linear_b_hartree_per_bohr: float
    quadratic_c_hartree_per_bohr2: float
    gap_at_median_hartree: float
    median_distance_bohr: float
    gap_log_slope_per_bohr: float
    median_pauling_order: float
    median_bonding_polarization: float


@dataclass(frozen=True)
class IntrabondGeminalModelV3:
    beta_per_bohr2: float
    d_order_hartree: float
    d_electronegativity_hartree: float
    d_orbital_polarization_hartree: float
    classes: Mapping[str, IntrabondClassParametersV3]

    @classmethod
    def from_fit_report(cls, report: Mapping[str, object]) -> "IntrabondGeminalModelV3":
        if report.get("schema") != "matrix.localized_gfn2_lcb26_geminal_fit.v3":
            raise FragmentNDOError("unrecognized v3 intrabond fit report")
        classes = {
            name: IntrabondClassParametersV3(
                amplitude_a_hartree=float(values["amplitude_a_hartree"]),
                linear_b_hartree_per_bohr=float(values["linear_b_hartree_per_bohr"]),
                quadratic_c_hartree_per_bohr2=float(values["quadratic_c_hartree_per_bohr2"]),
                gap_at_median_hartree=float(values["gap_at_median_hartree"]),
                median_distance_bohr=float(values["median_distance_bohr"]),
                gap_log_slope_per_bohr=float(values["gap_log_slope_per_bohr"]),
                median_pauling_order=float(values["median_pauling_order"]),
                median_bonding_polarization=float(values["median_bonding_polarization"]),
            )
            for name, values in report["classes"].items()
        }
        return cls(
            beta_per_bohr2=float(report["beta_per_bohr2"]),
            d_order_hartree=float(report["d_order_hartree"]),
            d_electronegativity_hartree=float(report["d_electronegativity_hartree"]),
            d_orbital_polarization_hartree=float(report["d_orbital_polarization_hartree"]),
            classes=classes,
        )


@dataclass(frozen=True)
class IntrabondCorrectionV3:
    energy_hartree: float
    gradient_hartree_per_bohr: np.ndarray
    hessian_hartree_per_bohr2: np.ndarray | None
    active_channels: int
    unsupported_channels: int


def radial_pair_energy_derivatives_v3(
    distance_bohr: float,
    channel: IntrabondChannelV3,
    parameters: IntrabondClassParametersV3,
    model: IntrabondGeminalModelV3,
) -> tuple[float, float, float]:
    """Return E, dE/dR, and d²E/dR² including Pauling-order response."""
    distance = float(distance_bohr)
    order_reference = float(channel.reference_order)
    distance_reference = float(channel.reference_distance_bohr)
    polarization = float(channel.bonding_polarization)
    beta = float(model.beta_per_bohr2)
    gap = float(parameters.gap_at_median_hartree)
    if (not all(map(isfinite, (
        distance, order_reference, distance_reference, polarization, beta, gap,
    ))) or min(distance, order_reference, distance_reference, beta, gap) <= 0.0
            or not 0.0 <= polarization <= 1.0):
        raise FragmentNDOError("invalid v3 intrabond descriptor or parameter")
    pair = channel.bond_class[:2]
    if len(pair) != 2 or any(symbol not in PAULING_ELECTRONEGATIVITY for symbol in pair):
        raise FragmentNDOError("unsupported electronegativity pair")
    delta_chi = abs(
        PAULING_ELECTRONEGATIVITY[pair[0]]
        - PAULING_ELECTRONEGATIVITY[pair[1]]
    )
    order = order_reference * exp(
        -(distance - distance_reference) / BOND_ORDER_DECAY_BOHR
    )
    order_first = -order / BOND_ORDER_DECAY_BOHR
    order_second = order / BOND_ORDER_DECAY_BOHR**2
    x = distance - parameters.median_distance_bohr
    order_coefficient = model.d_order_hartree + model.d_electronegativity_hartree * delta_chi
    a = parameters.amplitude_a_hartree
    b = parameters.linear_b_hartree_per_bohr
    c = parameters.quadratic_c_hartree_per_bohr2
    polynomial = (
        a + b * x + c * x**2
        + order_coefficient * (order - parameters.median_pauling_order)
        + model.d_orbital_polarization_hartree * (
            polarization - parameters.median_bonding_polarization
        )
    )
    polynomial_first = b + 2.0 * c * x + order_coefficient * order_first
    polynomial_second = 2.0 * c + order_coefficient * order_second
    envelope = exp(-beta * x**2)
    q = envelope * polynomial
    dq = envelope * (polynomial_first - 2.0 * beta * x * polynomial)
    d2q = envelope * (
        polynomial_second - 4.0 * beta * x * polynomial_first
        + (4.0 * beta**2 * x**2 - 2.0 * beta) * polynomial
    )
    slope = parameters.gap_log_slope_per_bohr
    inverse_gap = exp(-slope * x) / gap
    energy = -0.5 * inverse_gap * q**2
    first = -inverse_gap * (q * dq - 0.5 * slope * q**2)
    second = -inverse_gap * (
        dq**2 + q * d2q - 2.0 * slope * q * dq + 0.5 * slope**2 * q**2
    )
    return energy, first, second


def evaluate_intrabond_correction_v3(
    coordinates_bohr: np.ndarray,
    channels: Sequence[IntrabondChannelV3],
    model: IntrabondGeminalModelV3,
    *,
    compute_hessian: bool = False,
    fragment_ids: Sequence[int] | None = None,
) -> IntrabondCorrectionV3:
    """Evaluate intrafragment radial channels on a fixed bond graph."""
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
        value, first, second = radial_pair_energy_derivatives_v3(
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
    return IntrabondCorrectionV3(energy, gradient, hessian, active, unsupported)
