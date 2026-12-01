"""Exact multiple-try Metropolis selection for externally evaluated proposals."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MultipleTrySelection:
    """Selected forward trial and its aggregate Metropolis log ratio."""

    selected_index: int
    log_acceptance_ratio: float


def multiple_try_selection(
    forward_log_weights: np.ndarray,
    reverse_log_weights: np.ndarray,
    *,
    rng: np.random.Generator,
) -> MultipleTrySelection:
    """Select one trial and return the exact multiple-try acceptance ratio.

    The caller supplies the standard multiple-try weights. For a symmetric
    proposal these are simply the unnormalized log target densities. The
    reverse set must contain the current state and the same total number of
    candidates as the forward set.
    """

    forward = np.asarray(forward_log_weights, dtype=float).reshape(-1)
    reverse = np.asarray(reverse_log_weights, dtype=float).reshape(-1)
    if (
        len(forward) == 0
        or len(reverse) != len(forward)
        or np.any(np.isnan(forward))
        or np.any(np.isnan(reverse))
        or not np.any(np.isfinite(forward))
        or not np.any(np.isfinite(reverse))
    ):
        raise ValueError("multiple-try weights must be nonempty compatible log weights")
    selected = select_log_weighted(forward, rng=rng)
    return MultipleTrySelection(
        selected_index=selected,
        log_acceptance_ratio=multiple_try_log_acceptance(forward, reverse),
    )


def select_log_weighted(
    log_weights: np.ndarray,
    *,
    rng: np.random.Generator,
) -> int:
    """Draw an index from unnormalized finite or negative-infinite log weights."""

    weights = np.asarray(log_weights, dtype=float).reshape(-1)
    if (
        len(weights) == 0
        or np.any(np.isnan(weights))
        or not np.any(np.isfinite(weights))
    ):
        raise ValueError("at least one multiple-try log weight must be finite")
    total = _logsumexp(weights)
    return int(rng.choice(len(weights), p=np.exp(weights - total)))


def multiple_try_log_acceptance(
    forward_log_weights: np.ndarray,
    reverse_log_weights: np.ndarray,
) -> float:
    """Return log(sum forward weights / sum reverse weights)."""

    forward = np.asarray(forward_log_weights, dtype=float).reshape(-1)
    reverse = np.asarray(reverse_log_weights, dtype=float).reshape(-1)
    if (
        len(forward) == 0
        or len(reverse) != len(forward)
        or np.any(np.isnan(forward))
        or np.any(np.isnan(reverse))
        or not np.any(np.isfinite(forward))
        or not np.any(np.isfinite(reverse))
    ):
        raise ValueError("multiple-try weights must be nonempty compatible log weights")
    return float(_logsumexp(forward) - _logsumexp(reverse))


def metropolis_correction_from_log_acceptance(
    log_acceptance_ratio: float,
    *,
    current_energy: float,
    proposed_energy: float,
    temperature: float,
) -> float:
    """Convert an aggregate log ratio into a standard MH proposal correction."""

    values = (
        float(log_acceptance_ratio),
        float(current_energy),
        float(proposed_energy),
        float(temperature),
    )
    if not all(np.isfinite(value) for value in values) or temperature <= 0.0:
        raise ValueError("multiple-try energies, temperature and ratio must be finite")
    return float(
        log_acceptance_ratio
        + (proposed_energy - current_energy) / temperature
    )


def _logsumexp(values: np.ndarray) -> float:
    maximum = float(np.max(values))
    if np.isneginf(maximum):
        return maximum
    return float(maximum + np.log(np.sum(np.exp(values - maximum))))


__all__ = [
    "MultipleTrySelection",
    "metropolis_correction_from_log_acceptance",
    "multiple_try_log_acceptance",
    "multiple_try_selection",
    "select_log_weighted",
]
