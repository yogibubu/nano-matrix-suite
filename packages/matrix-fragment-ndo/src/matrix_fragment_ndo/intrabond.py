"""Experimental fitted intrabond pair correction to complete GFN2."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from .model import FragmentNDOError


@dataclass(frozen=True)
class IntrabondChannel:
    atom_a: int
    atom_b: int
    bond_class: str


@dataclass(frozen=True)
class IntrabondClassParameters:
    strength_hartree2: float
    center_bohr: float
    gap_at_median_hartree: float
    median_distance_bohr: float
    gap_log_slope_per_bohr: float


@dataclass(frozen=True)
class IntrabondGeminalModel:
    beta_per_bohr2: float
    classes: Mapping[str, IntrabondClassParameters]

    @classmethod
    def from_fit_report(cls, report: Mapping[str, object]) -> "IntrabondGeminalModel":
        if report.get("schema") != "matrix.localized_gfn2_lcb26_geminal_fit.v1":
            raise FragmentNDOError("unrecognized intrabond fit report")
        parameters = {
            kind: IntrabondClassParameters(
                strength_hartree2=float(values["P_hartree2"]),
                center_bohr=float(values["radial_center_bohr"]),
                gap_at_median_hartree=float(values["gap_at_median_hartree"]),
                median_distance_bohr=float(values["median_distance_bohr"]),
                gap_log_slope_per_bohr=float(values["gap_log_slope_per_bohr"]),
            )
            for kind, values in report["classes"].items()
        }
        return cls(float(report["beta_per_bohr2"]), parameters)


@dataclass(frozen=True)
class IntrabondCorrection:
    energy_hartree: float
    gradient_hartree_per_bohr: np.ndarray
    hessian_hartree_per_bohr2: np.ndarray
    active_channels: int
    unsupported_channels: int


def bond_class(symbol_a: str, symbol_b: str, order: float) -> str:
    """Freeze the fit's element-pair and Pauling-order class rule."""
    value = float(order)
    if not np.isfinite(value) or value <= 0.0:
        raise FragmentNDOError("Pauling bond order must be positive and finite")
    category = 1 if value < 1.3 else 2 if value < 2.3 else 3
    return "".join(sorted((str(symbol_a), str(symbol_b)))) + str(category)


def prepare_intrabond_channels(
    atoms: Sequence[str], coordinates_angstrom: np.ndarray,
) -> tuple[IntrabondChannel, ...]:
    """Perceive and freeze the intramolecular bond list at the initial geometry."""
    from matrix_gfn2 import ELEMENT_SYMBOLS
    from matrix_oracle import perceive_orbital_regions

    symbols = tuple(str(atom) for atom in atoms)
    xyz = np.asarray(coordinates_angstrom, dtype=float)
    if xyz.shape != (len(symbols), 3) or not np.all(np.isfinite(xyz)):
        raise FragmentNDOError("intrabond geometry has the wrong shape or nonfinite coordinates")
    lookup = {symbol: index for index, symbol in enumerate(ELEMENT_SYMBOLS, 1)}
    numbers = np.asarray([lookup[symbol] for symbol in symbols], dtype=int)
    plan = perceive_orbital_regions(xyz, numbers)
    return tuple(
        IntrabondChannel(int(left), int(right), bond_class(symbols[left], symbols[right], order))
        for left, right, order in plan.pauling_bond_orders
    )


def radial_pair_energy_derivatives(
    distance_bohr: float,
    parameters: IntrabondClassParameters,
    beta_per_bohr2: float,
) -> tuple[float, float, float]:
    """Return E, dE/dR, d²E/dR² for one fitted two-electron channel."""
    distance = float(distance_bohr)
    beta = float(beta_per_bohr2)
    strength = float(parameters.strength_hartree2)
    center = float(parameters.center_bohr)
    gap = float(parameters.gap_at_median_hartree)
    median = float(parameters.median_distance_bohr)
    slope = float(parameters.gap_log_slope_per_bohr)
    if (not np.all(np.isfinite((distance, beta, strength, center, gap, median, slope)))
            or distance <= 0.0 or beta <= 0.0 or strength < 0.0 or gap <= 0.0):
        raise FragmentNDOError("fitted intrabond parameters are invalid")
    shift = distance - center
    exponent = -4.0 * beta * shift**2 - slope * (distance - median)
    energy = -strength * float(np.exp(exponent)) / (2.0 * gap)
    log_slope = -8.0 * beta * shift - slope
    return energy, energy * log_slope, energy * (log_slope**2 - 8.0 * beta)


def evaluate_intrabond_correction(
    coordinates_bohr: np.ndarray,
    channels: Sequence[IntrabondChannel],
    model: IntrabondGeminalModel,
) -> IntrabondCorrection:
    """Evaluate the fitted radial energy and its analytic gradient/Hessian."""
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
        value, first, second = radial_pair_energy_derivatives(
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
