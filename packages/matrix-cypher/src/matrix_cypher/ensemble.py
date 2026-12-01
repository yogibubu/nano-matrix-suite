"""Sampler-independent trajectory archives consumed by CYTHER."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Sequence

import numpy as np


_ENERGY_KEYS = (
    "sample_energy_kcal_per_mol",
    "sweep_energy_kcal_per_mol",
    "generation_energy_kcal_per_mol",
)


@dataclass(frozen=True)
class SamplingTrajectory:
    """One MC, MD or GA trajectory normalized to the CYTHER contract."""

    source: Path
    sampler: str
    ensemble: str
    frames_angstrom: np.ndarray
    energy_kcal_per_mol: np.ndarray | None
    acceptance: np.ndarray | None
    axes_angstrom: np.ndarray
    temperature_kelvin: float
    water_count: int
    solute_elements: tuple[str, ...]
    solute_coordinates_angstrom: np.ndarray

    def __post_init__(self) -> None:
        frames = np.asarray(self.frames_angstrom, dtype=float)
        axes = np.asarray(self.axes_angstrom, dtype=float)
        solute = np.asarray(self.solute_coordinates_angstrom, dtype=float)
        energy = (
            None
            if self.energy_kcal_per_mol is None
            else np.asarray(self.energy_kcal_per_mol, dtype=float).reshape(-1)
        )
        acceptance = (
            None
            if self.acceptance is None
            else np.asarray(self.acceptance, dtype=float).reshape(-1)
        )
        invalid_optional = (
            energy is not None
            and (
                len(energy) != len(frames)
                or np.any(~np.isfinite(energy))
            )
        ) or (
            acceptance is not None
            and (
                len(acceptance) != len(frames)
                or np.any(~np.isfinite(acceptance))
                or np.any((acceptance < 0.0) | (acceptance > 1.0))
            )
        )
        if (
            frames.ndim != 4
            or frames.shape[1:] != (int(self.water_count), 3, 3)
            or len(frames) == 0
            or np.any(~np.isfinite(frames))
            or axes.shape != (3,)
            or np.any(~np.isfinite(axes))
            or np.any(axes <= 0.0)
            or not np.isfinite(self.temperature_kelvin)
            or self.temperature_kelvin <= 0.0
            or solute.shape != (len(self.solute_elements), 3)
            or np.any(~np.isfinite(solute))
            or invalid_optional
        ):
            raise ValueError("invalid CYTHER sampling trajectory")
        object.__setattr__(self, "source", Path(self.source))
        object.__setattr__(self, "sampler", str(self.sampler))
        object.__setattr__(self, "ensemble", str(self.ensemble))
        object.__setattr__(self, "frames_angstrom", frames.copy())
        object.__setattr__(self, "energy_kcal_per_mol", energy)
        object.__setattr__(self, "acceptance", acceptance)
        object.__setattr__(self, "axes_angstrom", axes.copy())
        object.__setattr__(self, "solute_coordinates_angstrom", solute.copy())

    def iter_frames(self, *, chunk_size: int = 256):
        """Yield trajectory frame blocks without allocating a second full array."""

        size = int(chunk_size)
        if size < 1:
            raise ValueError("trajectory chunk_size must be positive")
        for start in range(0, len(self.frames_angstrom), size):
            yield self.frames_angstrom[start : start + size]


@dataclass(frozen=True)
class SamplingEnsemble:
    """Compatible independent trajectories ready for common CYTHER analysis."""

    trajectories: tuple[SamplingTrajectory, ...]

    def __post_init__(self) -> None:
        records = tuple(self.trajectories)
        if not records:
            raise ValueError("a CYTHER ensemble needs at least one trajectory")
        reference = records[0]
        for record in records[1:]:
            if (
                record.sampler != reference.sampler
                or record.ensemble != reference.ensemble
                or record.water_count != reference.water_count
                or record.solute_elements != reference.solute_elements
                or not np.allclose(record.axes_angstrom, reference.axes_angstrom)
                or not np.isclose(
                    record.temperature_kelvin, reference.temperature_kelvin
                )
                or not np.allclose(
                    record.solute_coordinates_angstrom,
                    reference.solute_coordinates_angstrom,
                )
            ):
                raise ValueError("CYTHER trajectories describe incompatible ensembles")
        object.__setattr__(self, "trajectories", records)

    @property
    def frames_angstrom(self) -> np.ndarray:
        return np.concatenate(
            [record.frames_angstrom for record in self.trajectories], axis=0
        )

    @property
    def frame_counts(self) -> tuple[int, ...]:
        return tuple(len(record.frames_angstrom) for record in self.trajectories)

    def iter_frames(self, *, chunk_size: int = 256):
        """Yield compatible trajectory blocks without concatenating the ensemble."""

        size = int(chunk_size)
        if size < 1:
            raise ValueError("ensemble chunk_size must be positive")
        for trajectory in self.trajectories:
            yield from trajectory.iter_frames(chunk_size=size)


def _scalar_string(archive: np.lib.npyio.NpzFile, key: str, default: str) -> str:
    return str(archive[key].item()) if key in archive.files else default


def load_sampling_trajectory(
    path: str | Path,
    *,
    stride: int = 1,
) -> SamplingTrajectory:
    """Load MC/MD/GA output through one strict, sampler-neutral interface."""

    source = Path(path)
    if int(stride) < 1:
        raise ValueError("CYTHER trajectory stride must be positive")
    with np.load(source, allow_pickle=False) as archive:
        if "frames_angstrom" not in archive.files:
            raise ValueError("CYTHER archive has no frames_angstrom")
        raw_frames = np.asarray(archive["frames_angstrom"], dtype=float)
        is_population = raw_frames.ndim == 5
        if is_population:
            raw_frames = raw_frames.reshape(
                raw_frames.shape[0] * raw_frames.shape[1],
                *raw_frames.shape[2:],
            )
        frames = raw_frames[:: int(stride)]
        if "sampler" in archive.files:
            sampler = _scalar_string(archive, "sampler", "UNKNOWN")
        elif "sweep_acceptance" in archive.files:
            sampler = "MONTE_CARLO"
        elif is_population or "generation" in archive.files:
            sampler = "GENETIC_ALGORITHM"
        else:
            sampler = "UNKNOWN"
        energy = next(
            (
                np.asarray(archive[key], dtype=float)
                for key in _ENERGY_KEYS
                if key in archive.files
            ),
            None,
        )
        if energy is not None:
            energy = energy.reshape(-1)[:: int(stride)]
        acceptance = (
            np.asarray(archive["sweep_acceptance"], dtype=float)
            if "sweep_acceptance" in archive.files
            else None
        )
        temperature_key = (
            "replica_temperature_kelvin"
            if "replica_temperature_kelvin" in archive.files
            else "temperature_kelvin"
        )
        configuration = (
            json.loads(str(archive["configuration_json"].item()))
            if "configuration_json" in archive.files
            else {}
        )
        if not isinstance(configuration, dict):
            raise ValueError("CYTHER configuration_json must contain an object")
        elements = (
            tuple(str(value) for value in archive["solute_elements"])
            if "solute_elements" in archive.files
            else ()
        )
        solute = (
            np.asarray(archive["solute_coordinates_angstrom"], dtype=float)
            if "solute_coordinates_angstrom" in archive.files
            else np.empty((0, 3))
        )
        return SamplingTrajectory(
            source=source,
            sampler=(
                str(configuration.get("sampler", "MIFUNE_RIGID_BAOAB"))
                if sampler == "UNKNOWN" and configuration
                else sampler
            ),
            ensemble=_scalar_string(
                archive,
                "ensemble",
                str(configuration.get("ensemble", "NVT_FIXED_ELLIPSOID")),
            ),
            frames_angstrom=frames,
            energy_kcal_per_mol=energy,
            acceptance=acceptance,
            axes_angstrom=(
                np.asarray(archive["axes_angstrom"], dtype=float)
                if "axes_angstrom" in archive.files
                else np.asarray(configuration["axes_angstrom"], dtype=float)
            ),
            temperature_kelvin=(
                float(archive[temperature_key])
                if temperature_key in archive.files
                else float(configuration["temperature_kelvin"])
            ),
            water_count=(
                int(archive["water_count"])
                if "water_count" in archive.files
                else int(configuration.get("water_count", frames.shape[1]))
            ),
            solute_elements=elements,
            solute_coordinates_angstrom=solute,
        )


def load_sampling_ensemble(
    paths: Sequence[str | Path],
    *,
    stride: int = 1,
) -> SamplingEnsemble:
    return SamplingEnsemble(
        tuple(load_sampling_trajectory(path, stride=stride) for path in paths)
    )


__all__ = [
    "SamplingEnsemble",
    "SamplingTrajectory",
    "load_sampling_ensemble",
    "load_sampling_trajectory",
]
