"""Read-only diagnostics for a running replica dynamics ensemble."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import time
from typing import Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class ReplicaProgressSummary:
    """Aggregated latest progress records from compatible MD replicas."""

    replica_count: int
    completed_steps_minimum: int
    completed_steps_mean: float
    completed_steps_maximum: int
    total_steps: int
    completion_fraction_mean: float
    production_steps_mean: float
    saved_frames_mean: float
    steps_per_second_mean: float
    eta_seconds_slowest: float
    instantaneous_temperature_mean_kelvin: float
    instantaneous_temperature_standard_deviation_kelvin: float
    pair_list_reuse_fraction: float
    electrostatic_backends: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class CheckpointEnsembleDiagnostics:
    """Provisional stationarity diagnostics from atomic MD checkpoints."""

    replica_count: int
    sampled_frames: int
    sampled_frames_per_replica_minimum: int
    sampled_frames_per_replica_maximum: int
    temperature_mean_kelvin: float
    temperature_standard_deviation_kelvin: float
    temperature_replica_standard_error_kelvin: float
    target_temperature_kelvin: float
    energy_kcal_per_mol_per_particle_mean: float
    energy_kcal_per_mol_per_particle_standard_deviation: float
    energy_last_quarter_minus_preceding_quarter_mean: float
    energy_last_quarter_minus_preceding_quarter_replica_standard_error: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def summarize_replica_progress(
    records: Sequence[Mapping[str, object]],
) -> ReplicaProgressSummary:
    """Aggregate compatible ``progress``/``complete`` JSON records."""

    selected = tuple(
        record
        for record in records
        if str(record.get("event", "")) in {"progress", "complete"}
    )
    if not selected:
        raise ValueError("no MD replica progress records were supplied")
    required = (
        "completed_steps",
        "total_steps",
        "production_steps_completed",
        "saved_frames",
        "temperature_kelvin",
        "elapsed_seconds",
        "pair_list_rebuilds",
        "pair_list_reuses",
    )
    if any(any(key not in record for key in required) for record in selected):
        raise ValueError("an MD progress record is incomplete")
    totals = {int(record["total_steps"]) for record in selected}
    if len(totals) != 1:
        raise ValueError("MD replicas have inconsistent target lengths")
    completed = np.asarray(
        [int(record["completed_steps"]) for record in selected],
        dtype=float,
    )
    elapsed = np.asarray(
        [float(record["elapsed_seconds"]) for record in selected],
        dtype=float,
    )
    temperatures = np.asarray(
        [float(record["temperature_kelvin"]) for record in selected],
        dtype=float,
    )
    if (
        np.any(~np.isfinite(elapsed))
        or np.any(elapsed <= 0.0)
        or np.any(~np.isfinite(temperatures))
        or np.any(completed < 0.0)
    ):
        raise ValueError("MD replica progress contains invalid values")
    total = totals.pop()
    rates = completed / elapsed
    remaining = (total - completed) / np.maximum(rates, 1.0e-30)
    rebuilds = sum(int(record["pair_list_rebuilds"]) for record in selected)
    reuses = sum(int(record["pair_list_reuses"]) for record in selected)
    return ReplicaProgressSummary(
        replica_count=len(selected),
        completed_steps_minimum=int(np.min(completed)),
        completed_steps_mean=float(np.mean(completed)),
        completed_steps_maximum=int(np.max(completed)),
        total_steps=total,
        completion_fraction_mean=float(np.mean(completed) / total),
        production_steps_mean=float(
            np.mean(
                [
                    int(record["production_steps_completed"])
                    for record in selected
                ]
            )
        ),
        saved_frames_mean=float(
            np.mean([int(record["saved_frames"]) for record in selected])
        ),
        steps_per_second_mean=float(np.mean(rates)),
        eta_seconds_slowest=float(np.max(remaining)),
        instantaneous_temperature_mean_kelvin=float(np.mean(temperatures)),
        instantaneous_temperature_standard_deviation_kelvin=float(
            np.std(temperatures)
        ),
        pair_list_reuse_fraction=float(reuses / max(rebuilds + reuses, 1)),
        electrostatic_backends=tuple(
            sorted(
                {
                    str(record.get("fmm_backend", "unknown"))
                    for record in selected
                }
            )
        ),
    )


def _read_checkpoint_arrays(
    path: Path,
    *,
    attempts: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    error: Exception | None = None
    for attempt in range(attempts):
        try:
            with np.load(path, allow_pickle=False) as archive:
                return (
                    np.asarray(archive["sample_temperature_kelvin"], dtype=float),
                    np.asarray(archive["sample_energy_kcal_per_mol"], dtype=float),
                )
        except (FileNotFoundError, OSError, ValueError, KeyError) as caught:
            error = caught
            if attempt + 1 < attempts:
                time.sleep(0.05)
    raise ValueError(f"could not read atomic checkpoint {path}") from error


def analyze_checkpoint_ensemble(
    paths: Sequence[str | Path],
    *,
    target_temperature_kelvin: float,
    particle_count: int,
) -> CheckpointEnsembleDiagnostics:
    """Analyze current checkpoint samples without modifying a running job."""

    checkpoint_paths = tuple(Path(path) for path in paths)
    target = float(target_temperature_kelvin)
    particles = int(particle_count)
    if (
        not checkpoint_paths
        or not math.isfinite(target)
        or target <= 0.0
        or particles < 1
    ):
        raise ValueError("checkpoint ensemble parameters are invalid")
    samples = tuple(_read_checkpoint_arrays(path) for path in checkpoint_paths)
    if any(
        len(temperature) != len(energy)
        or len(temperature) < 4
        or np.any(~np.isfinite(temperature))
        or np.any(~np.isfinite(energy))
        for temperature, energy in samples
    ):
        raise ValueError("checkpoint samples are incomplete or nonfinite")
    temperatures = np.concatenate([sample[0] for sample in samples])
    energies = np.concatenate([sample[1] for sample in samples]) / particles
    replica_temperature_means = np.asarray(
        [np.mean(sample[0]) for sample in samples]
    )
    quarter_shifts = []
    for _temperature, energy in samples:
        midpoint = len(energy) // 2
        final = 3 * len(energy) // 4
        quarter_shifts.append(
            float(np.mean(energy[final:]) - np.mean(energy[midpoint:final]))
            / particles
        )
    shifts = np.asarray(quarter_shifts)
    replica_count = len(samples)
    return CheckpointEnsembleDiagnostics(
        replica_count=replica_count,
        sampled_frames=len(temperatures),
        sampled_frames_per_replica_minimum=min(len(sample[0]) for sample in samples),
        sampled_frames_per_replica_maximum=max(len(sample[0]) for sample in samples),
        temperature_mean_kelvin=float(np.mean(temperatures)),
        temperature_standard_deviation_kelvin=float(np.std(temperatures)),
        temperature_replica_standard_error_kelvin=float(
            np.std(replica_temperature_means, ddof=1)
            / math.sqrt(replica_count)
            if replica_count > 1
            else 0.0
        ),
        target_temperature_kelvin=target,
        energy_kcal_per_mol_per_particle_mean=float(np.mean(energies)),
        energy_kcal_per_mol_per_particle_standard_deviation=float(
            np.std(energies)
        ),
        energy_last_quarter_minus_preceding_quarter_mean=float(np.mean(shifts)),
        energy_last_quarter_minus_preceding_quarter_replica_standard_error=float(
            np.std(shifts, ddof=1) / math.sqrt(replica_count)
            if replica_count > 1
            else 0.0
        ),
    )


__all__ = [
    "CheckpointEnsembleDiagnostics",
    "ReplicaProgressSummary",
    "analyze_checkpoint_ensemble",
    "summarize_replica_progress",
]
