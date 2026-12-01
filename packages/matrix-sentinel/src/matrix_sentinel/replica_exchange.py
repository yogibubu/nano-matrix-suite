"""Deterministic adjacent-temperature replica-exchange decisions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ReplicaExchangeDecision:
    """Permutation of configurations across fixed temperature slots."""

    permutation: np.ndarray
    attempted_pairs: np.ndarray
    accepted_pairs: np.ndarray


def replica_exchange_decision(
    energies: np.ndarray,
    thermal_energies: np.ndarray,
    *,
    parity: int,
    rng: np.random.Generator,
) -> ReplicaExchangeDecision:
    """Attempt disjoint adjacent swaps with the exact canonical criterion."""

    energy = np.asarray(energies, dtype=float).reshape(-1)
    temperature = np.asarray(thermal_energies, dtype=float).reshape(-1)
    if (
        len(energy) < 2
        or len(temperature) != len(energy)
        or np.any(~np.isfinite(energy))
        or np.any(~np.isfinite(temperature))
        or np.any(temperature <= 0.0)
        or np.any(np.diff(temperature) < 0.0)
    ):
        raise ValueError("replica exchange needs finite ordered positive thermal energies")
    pairs = np.asarray(
        [(left, left + 1) for left in range(int(parity) % 2, len(energy) - 1, 2)],
        dtype=int,
    ).reshape(-1, 2)
    permutation = np.arange(len(energy), dtype=int)
    accepted = []
    for left, right in pairs:
        log_ratio = (
            (1.0 / temperature[left] - 1.0 / temperature[right])
            * (energy[left] - energy[right])
        )
        take = bool(np.log(rng.random()) < min(0.0, float(log_ratio)))
        accepted.append(take)
        if take:
            permutation[left], permutation[right] = (
                permutation[right],
                permutation[left],
            )
    return ReplicaExchangeDecision(
        permutation=permutation,
        attempted_pairs=pairs,
        accepted_pairs=np.asarray(accepted, dtype=bool),
    )


__all__ = ["ReplicaExchangeDecision", "replica_exchange_decision"]
