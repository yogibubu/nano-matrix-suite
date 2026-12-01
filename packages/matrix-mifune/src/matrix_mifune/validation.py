"""Quantitative trajectory validation reports for MIFUNE."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .cartesian import DynamicsDiagnostics, EnergyGradientEvaluator


@dataclass(frozen=True)
class AnalyticGradientAudit:
    """Central-difference diagnostic for an evaluator's declared gradient."""

    coordinate_count: int
    step_bohr: float
    maximum_absolute_error_hartree_per_bohr: float
    rms_error_hartree_per_bohr: float
    analytic_gradient_norm_hartree_per_bohr: float

    def passes(self, *, absolute_tolerance: float) -> bool:
        return self.maximum_absolute_error_hartree_per_bohr <= float(
            absolute_tolerance
        )


@dataclass(frozen=True)
class EnergyConservationReport:
    """Time-normalized NVE energy stability diagnostics."""

    sample_count: int
    elapsed_time_atomic: float
    mean_energy_hartree: float
    rms_fluctuation_hartree: float
    maximum_deviation_hartree: float
    linear_drift_hartree_per_atomic_time: float
    endpoint_drift_hartree: float


def analyze_energy_conservation(
    diagnostics: Sequence[DynamicsDiagnostics],
) -> EnergyConservationReport:
    """Measure bounded fluctuations separately from a secular linear drift."""

    if len(diagnostics) < 2:
        raise ValueError("energy-conservation analysis needs at least two samples")
    time = np.asarray([record.time_atomic for record in diagnostics], dtype=float)
    energy = np.asarray(
        [record.total_energy_hartree for record in diagnostics],
        dtype=float,
    )
    if (
        np.any(~np.isfinite(time))
        or np.any(~np.isfinite(energy))
        or np.any(np.diff(time) <= 0.0)
    ):
        raise ValueError("trajectory diagnostics must be finite and time ordered")
    centered_time = time - np.mean(time)
    centered_energy = energy - np.mean(energy)
    denominator = float(np.dot(centered_time, centered_time))
    slope = float(np.dot(centered_time, centered_energy) / denominator)
    fitted = np.mean(energy) + slope * centered_time
    fluctuation = energy - fitted
    return EnergyConservationReport(
        sample_count=len(energy),
        elapsed_time_atomic=float(time[-1] - time[0]),
        mean_energy_hartree=float(np.mean(energy)),
        rms_fluctuation_hartree=float(np.sqrt(np.mean(fluctuation**2))),
        maximum_deviation_hartree=float(np.max(np.abs(fluctuation))),
        linear_drift_hartree_per_atomic_time=slope,
        endpoint_drift_hartree=float(slope * (time[-1] - time[0])),
    )


def audit_analytic_gradient(
    evaluator: EnergyGradientEvaluator,
    coordinates_bohr: np.ndarray,
    *,
    step_bohr: float = 1.0e-6,
) -> AnalyticGradientAudit:
    """Audit analytic E+G with finite differences outside the production path."""

    coordinates = np.asarray(coordinates_bohr, dtype=float)
    step = float(step_bohr)
    if (
        coordinates.ndim != 2
        or coordinates.shape[1] != 3
        or np.any(~np.isfinite(coordinates))
        or not np.isfinite(step)
        or step <= 0.0
    ):
        raise ValueError("gradient audit requires finite (N,3) coordinates and step")
    analytic = evaluator.energy_gradient(coordinates)
    numerical = np.empty_like(coordinates)
    for index in np.ndindex(coordinates.shape):
        plus = coordinates.copy()
        minus = coordinates.copy()
        plus[index] += step
        minus[index] -= step
        numerical[index] = (
            evaluator.energy_gradient(plus).energy_hartree
            - evaluator.energy_gradient(minus).energy_hartree
        ) / (2.0 * step)
    error = analytic.gradient_hartree_per_bohr - numerical
    return AnalyticGradientAudit(
        coordinate_count=int(coordinates.size),
        step_bohr=step,
        maximum_absolute_error_hartree_per_bohr=float(np.max(np.abs(error))),
        rms_error_hartree_per_bohr=float(np.sqrt(np.mean(error**2))),
        analytic_gradient_norm_hartree_per_bohr=float(
            np.linalg.norm(analytic.gradient_hartree_per_bohr)
        ),
    )


__all__ = [
    "AnalyticGradientAudit",
    "EnergyConservationReport",
    "analyze_energy_conservation",
    "audit_analytic_gradient",
]
