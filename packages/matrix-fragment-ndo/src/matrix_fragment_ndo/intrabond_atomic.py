"""Atomic-parameter intrabond correction with synthon and bond-order response."""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, isfinite, log, sqrt
from typing import Sequence

import numpy as np

from .model import FragmentNDOError


ELEMENTS = ("H", "C", "N", "O")
ELEMENT_INDEX = {name: index for index, name in enumerate(ELEMENTS)}
ORDER_DECAY_BOHR = 0.30 * 1.8897261246257702


@dataclass(frozen=True)
class AtomicBondChannel:
    atom_a: int
    atom_b: int
    element_a: str
    element_b: str
    abs_charge_a: float
    abs_charge_b: float
    delocalization_a: float
    delocalization_b: float
    reference_order: float
    reference_distance_bohr: float
    reference_gap_hartree: float
    radial_center_bohr: float


@dataclass(frozen=True)
class AtomicIntrabondModel:
    atomic_strengths: tuple[float, float, float, float]
    atomic_radial_slopes: tuple[float, float, float, float]
    synthon_abs_charge_coefficient: float
    synthon_delocalization_coefficient: float
    bond_order_exponent: float
    beta_per_bohr2: float

    @classmethod
    def from_fit_report(cls, report: dict) -> "AtomicIntrabondModel":
        if report.get("schema") != "matrix.localized_gfn2_lcb26_intrabond_atomic_fit.v2":
            raise FragmentNDOError("unrecognized atomic intrabond fit")
        coefficients = tuple(map(float, report["coefficients"]))
        if (len(coefficients) != 12 or not all(map(isfinite, coefficients))
                or any(value <= 0 for value in coefficients[:4])
                or coefficients[-1] <= 0):
            raise FragmentNDOError("invalid atomic intrabond parameters")
        return cls(tuple(coefficients[:4]), tuple(coefficients[4:8]), *coefficients[8:])


@dataclass(frozen=True)
class AtomicMorseIntrabondModel:
    atomic_strengths: tuple[float, float, float, float]
    atomic_decays: tuple[float, float, float, float]
    synthon_abs_charge_coefficient: float
    synthon_delocalization_coefficient: float
    bond_order_exponent: float
    morse_shape: float

    @classmethod
    def from_fit_report(cls, report: dict) -> "AtomicMorseIntrabondModel":
        if report.get("schema") != "matrix.localized_gfn2_lcb26_intrabond_atomic_morse_fit.v1":
            raise FragmentNDOError("unrecognized Morse-like intrabond fit")
        coefficients = tuple(map(float, report["coefficients"]))
        if (len(coefficients) != 12 or not all(map(isfinite, coefficients))
                or any(value <= 0 for value in coefficients[:8])):
            raise FragmentNDOError("invalid Morse-like intrabond parameters")
        return cls(tuple(coefficients[:4]), tuple(coefficients[4:8]), *coefficients[8:])


@dataclass(frozen=True)
class AtomicIntrabondResult:
    energy_hartree: float
    gradient_hartree_per_bohr: np.ndarray
    hessian_hartree_per_bohr2: np.ndarray | None
    active_channels: int


def radial_energy_derivatives(
    distance_bohr: float, channel: AtomicBondChannel, model: AtomicIntrabondModel,
) -> tuple[float, float, float]:
    """Return E, dE/dR, d²E/dR² with frozen atomic synthons and local gap."""
    distance = float(distance_bohr)
    if (channel.element_a not in ELEMENT_INDEX or channel.element_b not in ELEMENT_INDEX
            or not isfinite(distance) or distance <= 0
            or channel.reference_order <= 0 or channel.reference_distance_bohr <= 0
            or channel.reference_gap_hartree <= 0 or channel.radial_center_bohr <= 0):
        raise FragmentNDOError("invalid atomic intrabond channel")
    left = ELEMENT_INDEX[channel.element_a]
    right = ELEMENT_INDEX[channel.element_b]
    strength_a = model.atomic_strengths[left]
    strength_b = model.atomic_strengths[right]
    if strength_a <= 0 or strength_b <= 0:
        raise FragmentNDOError("atomic intrabond strength must be positive")
    features_charge = channel.abs_charge_a + channel.abs_charge_b
    features_delocalization = channel.delocalization_a + channel.delocalization_b - 2.0
    order_log = log(channel.reference_order) - (
        distance - channel.reference_distance_bohr) / ORDER_DECAY_BOHR
    slope = 0.5 * (model.atomic_radial_slopes[left] + model.atomic_radial_slopes[right])
    x = distance - channel.radial_center_bohr
    log_strength = (
        0.5 * (log(strength_a) + log(strength_b))
        + 0.5 * (model.synthon_abs_charge_coefficient * features_charge
                 + model.synthon_delocalization_coefficient * features_delocalization)
        + model.bond_order_exponent * order_log
        + slope*x - model.beta_per_bohr2*x*x
    )
    strength = exp(log_strength)
    energy = -0.5 * strength*strength / channel.reference_gap_hartree
    log_first = slope - 2.0*model.beta_per_bohr2*x - model.bond_order_exponent/ORDER_DECAY_BOHR
    first = 2.0 * energy * log_first
    second = energy * (4.0*log_first*log_first - 4.0*model.beta_per_bohr2)
    return energy, first, second


def radial_morse_energy_derivatives(
    distance_bohr: float, channel: AtomicBondChannel, model: AtomicMorseIntrabondModel,
) -> tuple[float, float, float]:
    """Return derivatives of an intrabond MP2-like square with Morse-like K."""
    distance = float(distance_bohr)
    if (channel.element_a not in ELEMENT_INDEX or channel.element_b not in ELEMENT_INDEX
            or not isfinite(distance) or distance <= 0
            or channel.reference_order <= 0 or channel.reference_distance_bohr <= 0
            or channel.reference_gap_hartree <= 0 or channel.radial_center_bohr <= 0):
        raise FragmentNDOError("invalid atomic intrabond channel")
    left = ELEMENT_INDEX[channel.element_a]
    right = ELEMENT_INDEX[channel.element_b]
    decay = 0.5*(model.atomic_decays[left]+model.atomic_decays[right])
    charge_sum = channel.abs_charge_a+channel.abs_charge_b
    delocalization_sum = channel.delocalization_a+channel.delocalization_b-2.0
    order_log = log(channel.reference_order) - (
        distance-channel.reference_distance_bohr)/ORDER_DECAY_BOHR
    amplitude = exp(
        0.5*(log(model.atomic_strengths[left])+log(model.atomic_strengths[right]))
        + 0.5*(model.synthon_abs_charge_coefficient*charge_sum
               + model.synthon_delocalization_coefficient*delocalization_sum)
        + model.bond_order_exponent*order_log
    )
    x = distance-channel.radial_center_bohr
    y = exp(-decay*x)
    shape = model.morse_shape
    radial = (1.0+shape)*y-shape*y*y
    radial_first = decay*(-(1.0+shape)*y+2.0*shape*y*y)
    radial_second = decay*decay*((1.0+shape)*y-4.0*shape*y*y)
    order_slope = model.bond_order_exponent/ORDER_DECAY_BOHR
    coupling = amplitude*radial
    coupling_first = amplitude*(radial_first-order_slope*radial)
    coupling_second = amplitude*(radial_second-2.0*order_slope*radial_first
                                 + order_slope*order_slope*radial)
    inverse_gap = 1.0/channel.reference_gap_hartree
    energy = -0.5*inverse_gap*coupling*coupling
    first = -inverse_gap*coupling*coupling_first
    second = -inverse_gap*(coupling_first*coupling_first+coupling*coupling_second)
    return energy, first, second


def evaluate_atomic_intrabond_correction(
    coordinates_bohr: np.ndarray,
    channels: Sequence[AtomicBondChannel],
    model: AtomicIntrabondModel | AtomicMorseIntrabondModel,
    *,
    compute_hessian: bool = False,
    fragment_ids: Sequence[int] | None = None,
) -> AtomicIntrabondResult:
    xyz = np.asarray(coordinates_bohr, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.all(np.isfinite(xyz)):
        raise FragmentNDOError("coordinates must be finite N by 3")
    fragments = None if fragment_ids is None else tuple(map(int, fragment_ids))
    if fragments is not None and len(fragments) != len(xyz):
        raise FragmentNDOError("invalid fragment assignment")
    gradient = np.zeros_like(xyz)
    hessian = np.zeros((xyz.size, xyz.size)) if compute_hessian else None
    energy = 0.0
    for channel in channels:
        left, right = channel.atom_a, channel.atom_b
        if left == right or min(left, right) < 0 or max(left, right) >= len(xyz):
            raise FragmentNDOError("invalid intrabond atom indices")
        if fragments is not None and fragments[left] != fragments[right]:
            raise FragmentNDOError("interfragment excitation is excluded")
        delta = xyz[left] - xyz[right]
        distance = sqrt(float(delta @ delta))
        if isinstance(model, AtomicMorseIntrabondModel):
            value, first, second = radial_morse_energy_derivatives(distance, channel, model)
        else:
            value, first, second = radial_energy_derivatives(distance, channel, model)
        direction = delta / distance
        gradient[left] += first * direction
        gradient[right] -= first * direction
        energy += value
        if hessian is not None:
            projector = np.outer(direction, direction)
            block = second * projector + (first/distance) * (np.eye(3)-projector)
            l = slice(3*left, 3*left+3)
            r = slice(3*right, 3*right+3)
            hessian[l, l] += block
            hessian[r, r] += block
            hessian[l, r] -= block
            hessian[r, l] -= block
    return AtomicIntrabondResult(energy, gradient, hessian, len(channels))
