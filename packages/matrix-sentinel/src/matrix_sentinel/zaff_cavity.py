"""Parallel native SENTINEL adapter for variational ZAFF cavities."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import os
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class ZaffCavityPopulationEvaluation:
    """Energies and relaxed cavity states in the original population order."""

    energies_hartree: np.ndarray
    coordinate_gradients_hartree_per_bohr: tuple[np.ndarray, ...]
    shape_parameters: tuple[np.ndarray, ...]
    converged: tuple[bool, ...]
    components_hartree: tuple[dict[str, float], ...]


def evaluate_zaff_cavity_population(
    functional: Any,
    geometries_bohr: Sequence[np.ndarray] | np.ndarray,
    initial_shape_parameters: Sequence[np.ndarray] | np.ndarray,
    *,
    relax_cavity: bool = True,
    workers: int | None = None,
) -> ZaffCavityPopulationEvaluation:
    """Evaluate an MC/GA population through one ARCHITECT/ZAFF functional.

    The adapter deliberately relies on the small ``evaluate``/``optimize``
    protocol instead of a concrete class import, so SENTINEL remains usable
    without installing the optional ZAFF backend.  Every population member is
    independent and is therefore scheduled across threads without shared
    mutable state; output ordering is deterministic.
    """

    geometries = tuple(np.asarray(value, dtype=float) for value in geometries_bohr)
    if not geometries:
        raise ValueError("SENTINEL ZAFF cavity population cannot be empty")
    raw_shapes = np.asarray(initial_shape_parameters, dtype=float)
    if raw_shapes.shape == (9,):
        shapes = tuple(raw_shapes.copy() for _ in geometries)
    else:
        shapes = tuple(np.asarray(value, dtype=float).reshape(9) for value in raw_shapes)
    if len(shapes) != len(geometries):
        raise ValueError("SENTINEL geometries and cavity shapes differ in length")
    worker_count = (
        min(len(geometries), max(1, os.cpu_count() or 1))
        if workers is None
        else int(workers)
    )
    if worker_count <= 0:
        raise ValueError("SENTINEL ZAFF workers must be positive")

    def one(item: tuple[np.ndarray, np.ndarray]) -> tuple[Any, np.ndarray, bool]:
        geometry, shape = item
        if relax_cavity:
            optimized = functional.optimize(geometry, shape)
            return (
                optimized.evaluation,
                np.asarray(optimized.shape_parameters, dtype=float),
                bool(optimized.converged),
            )
        return functional.evaluate(geometry, shape), shape, True

    if worker_count == 1:
        results = tuple(one(item) for item in zip(geometries, shapes, strict=True))
    else:
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            results = tuple(
                executor.map(one, zip(geometries, shapes, strict=True))
            )
    return ZaffCavityPopulationEvaluation(
        energies_hartree=np.asarray(
            [result.energy_hartree for result, _shape, _ok in results],
            dtype=float,
        ),
        coordinate_gradients_hartree_per_bohr=tuple(
            np.asarray(result.coordinate_gradient_hartree_per_bohr, dtype=float)
            for result, _shape, _ok in results
        ),
        shape_parameters=tuple(shape for _result, shape, _ok in results),
        converged=tuple(ok for _result, _shape, ok in results),
        components_hartree=tuple(
            {str(key): float(value) for key, value in result.components_hartree.items()}
            for result, _shape, _ok in results
        ),
    )


__all__ = [
    "ZaffCavityPopulationEvaluation",
    "evaluate_zaff_cavity_population",
]
