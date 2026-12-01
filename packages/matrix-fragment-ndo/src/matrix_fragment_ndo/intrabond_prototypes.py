"""Intrabond perturbative correction interpolated from synthon prototypes."""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, isfinite, sqrt
from typing import Sequence

import numpy as np

from .model import FragmentNDOError


@dataclass(frozen=True)
class PrototypeBondChannel:
    atom_a: int
    atom_b: int
    reference_distance_bohr: float
    reference_gap_hartree: float
    radial_center_bohr: float
    prototype_weights: tuple[float, ...]


@dataclass(frozen=True)
class PrototypeIntrabondModel:
    prototype_values: tuple[float, ...]
    prototype_slopes: tuple[float, ...]
    radial_curvature: float
    beta_per_bohr2: float
    gap_log_slope_per_bohr: float

    @classmethod
    def from_fit_report(cls, report: dict) -> "PrototypeIntrabondModel":
        if report.get("schema") != "matrix.localized_gfn2_lcb26_intrabond_prototypes_fit.v3":
            raise FragmentNDOError("unrecognized intrabond prototype fit")
        coefficients = tuple(map(float, report["coefficients"]))
        n = len(report["prototype_definitions"])
        if len(coefficients) != 2*n + 3 or not all(map(isfinite, coefficients)):
            raise FragmentNDOError("invalid intrabond prototype coefficients")
        return cls(tuple(coefficients[:n]), tuple(coefficients[n:2*n]), *coefficients[2*n:])


@dataclass(frozen=True)
class PrototypeIntrabondResult:
    energy_hartree: float
    gradient_hartree_per_bohr: np.ndarray
    hessian_hartree_per_bohr2: np.ndarray | None
    active_channels: int


def interpolate_prototypes(
    bond_descriptor: Sequence[float],
    prototype_descriptors: Sequence[Sequence[float]],
    scales: Sequence[float],
    cardinal_transform: np.ndarray | None = None,
) -> tuple[float, ...]:
    """Return cardinal Gaussian weights, continuous in every descriptor."""
    bond = np.asarray(bond_descriptor, dtype=float)
    prototypes = np.asarray(prototype_descriptors, dtype=float)
    widths = np.asarray(scales, dtype=float)
    if (bond.ndim != 1 or prototypes.ndim != 2 or len(prototypes) == 0
            or prototypes.shape[1] != len(bond) or widths.shape != bond.shape
            or not np.all(np.isfinite(bond)) or not np.all(np.isfinite(prototypes))
            or not np.all(np.isfinite(widths)) or np.any(widths <= 0)):
        raise FragmentNDOError("invalid intrabond prototype descriptor")
    log_weights = -0.5 * np.sum(((prototypes - bond) / widths)**2, axis=1)
    weights = np.exp(log_weights - np.max(log_weights))
    weights /= np.sum(weights)
    transform = (prototype_cardinal_transform(prototypes, widths)
                 if cardinal_transform is None else np.asarray(cardinal_transform, dtype=float))
    if transform.shape != (len(prototypes), len(prototypes)):
        raise FragmentNDOError("invalid prototype cardinal transform")
    return tuple(float(weight) for weight in weights @ transform)


def prototype_cardinal_transform(
    prototype_descriptors: Sequence[Sequence[float]], scales: Sequence[float],
) -> np.ndarray:
    """Construct the small interpolation transform once when building channels."""
    prototypes = np.asarray(prototype_descriptors, dtype=float)
    widths = np.asarray(scales, dtype=float)
    if (prototypes.ndim != 2 or len(prototypes) == 0
            or widths.shape != (prototypes.shape[1],)
            or not np.all(np.isfinite(prototypes)) or not np.all(np.isfinite(widths))
            or np.any(widths <= 0)):
        raise FragmentNDOError("invalid prototype interpolation metric")
    distances = (prototypes[:, None, :] - prototypes[None, :, :]) / widths
    score = -0.5 * np.sum(distances**2, axis=2)
    score -= np.max(score, axis=1, keepdims=True)
    kernel = np.exp(score)
    kernel /= np.sum(kernel, axis=1, keepdims=True)
    if np.linalg.cond(kernel) > 1e8:
        raise FragmentNDOError("prototype interpolation matrix is ill conditioned")
    return np.linalg.inv(kernel)


def radial_energy_derivatives(
    distance_bohr: float,
    channel: PrototypeBondChannel,
    model: PrototypeIntrabondModel,
) -> tuple[float, float, float]:
    """Return E, dE/dR, d²E/dR² with frozen reference synthons and gap."""
    distance = float(distance_bohr)
    weights = channel.prototype_weights
    if (not isfinite(distance) or distance <= 0
            or channel.reference_distance_bohr <= 0 or channel.reference_gap_hartree <= 0
            or len(weights) != len(model.prototype_values)
            or not all(map(isfinite, weights))
            or abs(sum(weights) - 1.0) > 1e-10):
        raise FragmentNDOError("invalid intrabond prototype channel")
    amplitude = sum(weight * value for weight, value in zip(weights, model.prototype_values, strict=True))
    x = distance - channel.radial_center_bohr
    slope_amplitude = sum(weight * value for weight, value in zip(
        weights, model.prototype_slopes, strict=True))
    polynomial = amplitude + slope_amplitude * x + model.radial_curvature * x*x
    polynomial_first = slope_amplitude + 2.0 * model.radial_curvature * x
    polynomial_second = 2.0 * model.radial_curvature
    beta = model.beta_per_bohr2
    envelope = exp(-beta * x*x)
    q = envelope * polynomial
    dq = envelope * (polynomial_first - 2.0 * beta * x * polynomial)
    d2q = envelope * (polynomial_second - 4.0 * beta * x * polynomial_first
                      + (4.0 * beta*beta*x*x - 2.0*beta) * polynomial)
    slope = model.gap_log_slope_per_bohr
    inverse_gap = exp(-slope * (distance - channel.reference_distance_bohr)) / channel.reference_gap_hartree
    energy = -0.5 * inverse_gap * q*q
    first = -inverse_gap * (q*dq - 0.5*slope*q*q)
    second = -inverse_gap * (dq*dq + q*d2q - 2.0*slope*q*dq + 0.5*slope*slope*q*q)
    return energy, first, second


def evaluate_prototype_intrabond_correction(
    coordinates_bohr: np.ndarray,
    channels: Sequence[PrototypeBondChannel],
    model: PrototypeIntrabondModel,
    *,
    compute_hessian: bool = False,
    fragment_ids: Sequence[int] | None = None,
) -> PrototypeIntrabondResult:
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
        value, first, second = radial_energy_derivatives(distance, channel, model)
        direction = delta / distance
        gradient[left] += first * direction
        gradient[right] -= first * direction
        energy += value
        if hessian is not None:
            projector = np.outer(direction, direction)
            block = second * projector + (first / distance) * (np.eye(3) - projector)
            l = slice(3*left, 3*left+3)
            r = slice(3*right, 3*right+3)
            hessian[l, l] += block
            hessian[r, r] += block
            hessian[l, r] -= block
            hessian[r, l] -= block
    return PrototypeIntrabondResult(energy, gradient, hessian, len(channels))
