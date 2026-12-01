"""Statistically explicit analysis of umbrella and metadynamics trajectories."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.special import logsumexp


KB_HARTREE_PER_KELVIN = 3.1668115634556e-6


@dataclass(frozen=True)
class ReweightingResult:
    """Normalized weights and overlap diagnostics for one biased trajectory."""

    normalized_weights: np.ndarray
    log_normalization: float
    effective_sample_size: float
    effective_sample_fraction: float


@dataclass(frozen=True)
class WHAMResult:
    """One-dimensional weighted-histogram analysis over umbrella windows."""

    bin_centers: np.ndarray
    probability: np.ndarray
    free_energy_hartree: np.ndarray
    window_free_energy_hartree: np.ndarray
    iterations: int
    converged: bool
    maximum_residual: float
    window_histograms: np.ndarray


def wham_diagnostics(result: WHAMResult) -> dict[str, object]:
    """Return additive overlap and coverage diagnostics for a WHAM result."""

    histograms = np.asarray(result.window_histograms, dtype=float)
    if histograms.ndim != 2 or not len(histograms) or np.any(histograms < 0.0):
        raise ValueError("WHAM result has invalid window histograms")
    counts = np.sum(histograms, axis=1)
    normalized = histograms / np.maximum(counts[:, None], 1.0)
    overlap = np.minimum(normalized[:, None, :], normalized[None, :, :]).sum(axis=2)
    active = np.sum(histograms, axis=0) > 0.0
    return {
        "schema": "matrix.cypher.wham_diagnostics.v1",
        "converged": bool(result.converged),
        "iterations": int(result.iterations),
        "maximum_residual": float(result.maximum_residual),
        "active_bin_count": int(np.sum(active)),
        "window_sample_counts": counts.astype(int),
        "overlap_matrix": overlap,
        "disconnected_windows": bool(
            len(overlap) > 1 and np.any(np.sum(overlap > 1.0e-12, axis=1) < 2)
        ),
    }


@dataclass(frozen=True)
class EnhancedSamplingTrajectory:
    """Generic MIFUNE trajectory with named collective-variable columns."""

    source: Path
    frames_bohr: np.ndarray
    sample_steps: np.ndarray
    collective_variable_names: tuple[str, ...]
    collective_variable_values: np.ndarray
    physical_energy_hartree: np.ndarray
    bias_energy_hartree: np.ndarray

    def __post_init__(self) -> None:
        frames = np.asarray(self.frames_bohr, dtype=float)
        steps = np.asarray(self.sample_steps, dtype=np.int64).reshape(-1)
        values = np.asarray(self.collective_variable_values, dtype=float)
        physical = np.asarray(self.physical_energy_hartree, dtype=float).reshape(-1)
        bias = np.asarray(self.bias_energy_hartree, dtype=float).reshape(-1)
        names = tuple(str(name) for name in self.collective_variable_names)
        if (
            frames.ndim != 3
            or frames.shape[2] != 3
            or not len(frames)
            or np.any(~np.isfinite(frames))
            or steps.shape != (len(frames),)
            or np.any(np.diff(steps) <= 0)
            or values.shape != (len(frames), len(names))
            or np.any(~np.isfinite(values))
            or physical.shape != (len(frames),)
            or bias.shape != (len(frames),)
            or np.any(~np.isfinite(physical))
            or np.any(~np.isfinite(bias))
            or not names
            or len(set(names)) != len(names)
        ):
            raise ValueError("invalid enhanced-sampling trajectory")
        object.__setattr__(self, "source", Path(self.source))
        object.__setattr__(self, "frames_bohr", frames.copy())
        object.__setattr__(self, "sample_steps", steps.copy())
        object.__setattr__(self, "collective_variable_names", names)
        object.__setattr__(self, "collective_variable_values", values.copy())
        object.__setattr__(self, "physical_energy_hartree", physical.copy())
        object.__setattr__(self, "bias_energy_hartree", bias.copy())

    def variable(self, name: str) -> np.ndarray:
        """Return one named collective-variable series."""

        try:
            index = self.collective_variable_names.index(str(name))
        except ValueError as exc:
            raise KeyError(f"trajectory has no collective variable {name!r}") from exc
        return self.collective_variable_values[:, index].copy()


def load_enhanced_sampling_trajectory(
    path: str | Path,
    *,
    stride: int = 1,
) -> EnhancedSamplingTrajectory:
    """Load the generic MIFUNE enhanced-sampling archive contract."""

    source = Path(path)
    if int(stride) < 1:
        raise ValueError("enhanced-sampling trajectory stride must be positive")
    with np.load(source, allow_pickle=False) as archive:
        schema = str(archive["schema"].item()) if "schema" in archive.files else ""
        if schema != "matrix.mifune.trajectory.v1":
            raise ValueError("unsupported enhanced-sampling trajectory schema")
        selection = slice(None, None, int(stride))
        frames = np.asarray(archive["frames_bohr"], dtype=float)[selection]
        steps = (
            np.asarray(archive["sample_steps"], dtype=np.int64)[selection]
            if "sample_steps" in archive.files
            else np.arange(1, len(np.asarray(archive["frames_bohr"])) + 1)[selection]
        )
        return EnhancedSamplingTrajectory(
            source=source,
            frames_bohr=frames,
            sample_steps=steps,
            collective_variable_names=tuple(
                str(value) for value in archive["collective_variable_names"]
            ),
            collective_variable_values=np.asarray(
                archive["collective_variable_values"], dtype=float
            )[selection],
            physical_energy_hartree=np.asarray(
                archive["physical_energy_hartree"], dtype=float
            )[selection],
            bias_energy_hartree=np.asarray(
                archive["bias_energy_hartree"], dtype=float
            )[selection],
        )


def static_bias_reweighting(
    bias_energy_hartree: Sequence[float],
    *,
    temperature_kelvin: float,
) -> ReweightingResult:
    """Remove a time-independent bias with stable Boltzmann weights.

    For samples drawn from ``U + V``, unbiased expectations use weights
    proportional to ``exp(beta V)``.  This contract is valid for static
    umbrellas.  A time-dependent metadynamics bias requires its own offset
    treatment and is deliberately rejected by the caller-facing API.
    """

    bias = np.asarray(bias_energy_hartree, dtype=float).reshape(-1)
    temperature = float(temperature_kelvin)
    if (
        not len(bias)
        or np.any(~np.isfinite(bias))
        or not np.isfinite(temperature)
        or temperature <= 0.0
    ):
        raise ValueError("static-bias reweighting needs finite samples and temperature")
    log_weight = bias / (KB_HARTREE_PER_KELVIN * temperature)
    log_norm = float(logsumexp(log_weight))
    weights = np.exp(log_weight - log_norm)
    effective = float(1.0 / np.sum(weights * weights))
    return ReweightingResult(
        normalized_weights=weights,
        log_normalization=log_norm,
        effective_sample_size=effective,
        effective_sample_fraction=effective / len(weights),
    )


def umbrella_wham(
    samples: Sequence[Sequence[float]],
    *,
    centers: Sequence[float],
    force_constants_hartree: Sequence[float],
    temperature_kelvin: float,
    bin_edges: Sequence[float],
    periods: Sequence[float | None] | None = None,
    tolerance: float = 1.0e-10,
    maximum_iterations: int = 100_000,
    require_converged: bool = False,
) -> WHAMResult:
    """Combine one-dimensional harmonic umbrella windows with discrete WHAM."""

    windows = tuple(np.asarray(values, dtype=float).reshape(-1) for values in samples)
    center = np.asarray(centers, dtype=float).reshape(-1)
    force = np.asarray(force_constants_hartree, dtype=float).reshape(-1)
    edges = np.asarray(bin_edges, dtype=float).reshape(-1)
    temperature = float(temperature_kelvin)
    count = len(windows)
    period = (
        (None,) * count
        if periods is None
        else tuple(None if value is None else float(value) for value in periods)
    )
    if (
        count == 0
        or center.shape != (count,)
        or force.shape != (count,)
        or len(period) != count
        or any(not len(values) or np.any(~np.isfinite(values)) for values in windows)
        or np.any(~np.isfinite(center))
        or np.any(~np.isfinite(force))
        or np.any(force < 0.0)
        or len(edges) < 3
        or np.any(~np.isfinite(edges))
        or np.any(np.diff(edges) <= 0.0)
        or not np.isfinite(temperature)
        or temperature <= 0.0
        or any(value is not None and (not np.isfinite(value) or value <= 0.0) for value in period)
        or not np.isfinite(tolerance)
        or tolerance <= 0.0
        or int(maximum_iterations) < 1
    ):
        raise ValueError("invalid umbrella windows or WHAM controls")

    histograms = np.asarray(
        [np.histogram(values, bins=edges)[0] for values in windows],
        dtype=float,
    )
    retained = np.sum(histograms, axis=1)
    if np.any(retained <= 0.0):
        raise ValueError("every umbrella window must contribute samples inside the bins")
    total_histogram = np.sum(histograms, axis=0)
    active = total_histogram > 0.0
    grid = 0.5 * (edges[:-1] + edges[1:])
    beta = 1.0 / (KB_HARTREE_PER_KELVIN * temperature)
    reduced_bias = np.empty((count, len(grid)), dtype=float)
    for index, (origin, stiffness, repeat) in enumerate(
        zip(center, force, period, strict=True)
    ):
        displacement = grid - origin
        if repeat is not None:
            displacement = (displacement + 0.5 * repeat) % repeat - 0.5 * repeat
        reduced_bias[index] = beta * 0.5 * stiffness * displacement * displacement

    log_population = np.log(retained)
    offsets = np.zeros(count, dtype=float)
    probability = np.zeros(len(grid), dtype=float)
    residual = np.inf
    for iteration in range(1, int(maximum_iterations) + 1):
        log_denominator = logsumexp(
            log_population[:, None] + offsets[:, None] - reduced_bias,
            axis=0,
        )
        log_probability = np.full(len(grid), -np.inf)
        log_probability[active] = (
            np.log(total_histogram[active]) - log_denominator[active]
        )
        log_probability[active] -= logsumexp(log_probability[active])
        probability.fill(0.0)
        probability[active] = np.exp(log_probability[active])
        updated = -logsumexp(
            log_probability[active][None, :]
            - reduced_bias[:, active],
            axis=1,
        )
        updated -= updated[0]
        residual = float(np.max(np.abs(updated - offsets)))
        offsets = updated
        if residual < tolerance:
            break

    free_energy = np.full(len(grid), np.inf)
    free_energy[active] = -np.log(probability[active]) / beta
    free_energy[active] -= np.min(free_energy[active])
    if require_converged and residual >= tolerance:
        raise RuntimeError(
            f"WHAM did not converge; residual={residual:.3e}, "
            f"iterations={iteration}"
        )
    return WHAMResult(
        bin_centers=grid,
        probability=probability,
        free_energy_hartree=free_energy,
        window_free_energy_hartree=offsets / beta,
        iterations=iteration,
        converged=residual < tolerance,
        maximum_residual=residual,
        window_histograms=histograms.astype(np.int64),
    )


def well_tempered_asymptotic_free_energy(
    bias_energy_hartree: Sequence[float],
    *,
    bias_factor: float,
) -> np.ndarray:
    """Return the converged well-tempered free-energy estimate.

    This is the asymptotic relation ``F = -gamma V/(gamma-1)``.  It is not a
    transient reweighting formula; callers must establish bias convergence
    before interpreting the result as a free-energy surface.
    """

    bias = np.asarray(bias_energy_hartree, dtype=float)
    factor = float(bias_factor)
    if (
        bias.size == 0
        or np.any(~np.isfinite(bias))
        or not np.isfinite(factor)
        or factor <= 1.0
    ):
        raise ValueError("well-tempered analysis needs finite bias and gamma > 1")
    result = -factor * bias / (factor - 1.0)
    return result - np.nanmin(result)


__all__ = [
    "EnhancedSamplingTrajectory",
    "ReweightingResult",
    "WHAMResult",
    "load_enhanced_sampling_trajectory",
    "static_bias_reweighting",
    "umbrella_wham",
    "wham_diagnostics",
    "well_tempered_asymptotic_free_energy",
]
