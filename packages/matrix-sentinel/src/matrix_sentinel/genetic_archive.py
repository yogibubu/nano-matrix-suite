"""Portable realized-population archives for SENTINEL GA exploration."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from matrix_core import atomic_output_path


def write_genetic_solvent_archive(
    path: str | Path,
    *,
    frames_angstrom: np.ndarray,
    generation_energy_kcal_per_mol: np.ndarray,
    axes_angstrom: Sequence[float],
    temperature_kelvin: float,
    solute_elements: Sequence[str] = (),
    solute_coordinates_angstrom: np.ndarray | None = None,
) -> Path:
    """Write realized GA populations in the sampler-neutral CYTHER format.

    ``temperature_kelvin`` records the physical model used to evaluate the
    population. It does not assign canonical statistical weights to GA
    individuals.
    """

    target = Path(path)
    frames = np.asarray(frames_angstrom, dtype=float)
    energies = np.asarray(generation_energy_kcal_per_mol, dtype=float)
    axes = np.asarray(axes_angstrom, dtype=float)
    elements = tuple(str(value) for value in solute_elements)
    solute = (
        np.empty((0, 3), dtype=float)
        if solute_coordinates_angstrom is None
        else np.asarray(solute_coordinates_angstrom, dtype=float)
    )
    if (
        frames.ndim != 5
        or frames.shape[3:] != (3, 3)
        or frames.shape[:2] != energies.shape
        or len(frames) == 0
        or frames.shape[1] < 2
        or frames.shape[2] < 1
        or np.any(~np.isfinite(frames))
        or np.any(~np.isfinite(energies))
        or axes.shape != (3,)
        or np.any(~np.isfinite(axes))
        or np.any(axes <= 0.0)
        or not np.isfinite(temperature_kelvin)
        or temperature_kelvin <= 0.0
        or solute.shape != (len(elements), 3)
        or np.any(~np.isfinite(solute))
    ):
        raise ValueError("invalid realized GA solvent population")

    generations, population_size, water_count = frames.shape[:3]
    with atomic_output_path(target) as temporary:
        with temporary.open("wb") as handle:
            np.savez_compressed(
                handle,
                schema="matrix.cyther.sampling_trajectory.v1",
                sampler="GENETIC_ALGORITHM",
                ensemble="FINITE_DOMAIN_EXPLORATION",
                statistical_interpretation="OPTIMIZATION_POPULATION_NOT_CANONICAL",
                frames_angstrom=frames,
                generation_energy_kcal_per_mol=energies,
                generation_index=np.repeat(np.arange(generations), population_size),
                individual_index=np.tile(np.arange(population_size), generations),
                axes_angstrom=axes,
                temperature_kelvin=float(temperature_kelvin),
                water_count=water_count,
                solute_elements=np.asarray(elements, dtype=str),
                solute_coordinates_angstrom=solute,
            )
    return target


__all__ = ["write_genetic_solvent_archive"]
