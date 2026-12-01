"""Periodic torsional string refinement for RAMA reaction-path candidates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np


@dataclass(frozen=True)
class TorsionalStringResult:
    """Converged (or best available) string in the active torsional space."""

    images: np.ndarray
    energies: np.ndarray
    gradient_norm: float
    iterations: int
    converged: bool


def refine_torsional_string(
    images: Sequence[Sequence[float]] | np.ndarray,
    evaluate: Callable[[np.ndarray], tuple[float, Sequence[float]]],
    *,
    max_iterations: int = 80,
    step_size: float = 0.08,
    spring_constant: float = 0.0,
    tolerance: float = 1.0e-5,
    periodic: bool = True,
) -> TorsionalStringResult:
    """Refine a fixed-endpoint string using only active torsions.

    ``evaluate`` returns ``(energy, dE/dq)`` in radians.  Endpoints are never
    moved.  At every iteration the physical gradient is projected normal to
    the local string tangent, then images are reparameterized uniformly by
    periodic arc length.  The optional spring term stabilizes sparse strings
    without changing endpoint contracts.
    """

    path = np.asarray(images, dtype=float).copy()
    if path.ndim != 2 or path.shape[0] < 3 or path.shape[1] == 0:
        raise ValueError("a torsional string needs at least three nonempty images")
    if not np.all(np.isfinite(path)):
        raise ValueError("torsional string images must be finite")
    if max_iterations < 1 or step_size <= 0.0 or spring_constant < 0.0 or tolerance <= 0.0:
        raise ValueError("invalid string-method controls")

    def delta(left: np.ndarray, right: np.ndarray) -> np.ndarray:
        difference = right - left
        return np.arctan2(np.sin(difference), np.cos(difference)) if periodic else difference

    def wrap(values: np.ndarray) -> np.ndarray:
        return (values + np.pi) % (2.0 * np.pi) - np.pi if periodic else values

    energies = np.empty(path.shape[0], dtype=float)
    gradients = np.empty_like(path)
    for iteration in range(max_iterations + 1):
        for index, image in enumerate(path):
            energy, gradient = evaluate(image.copy())
            energies[index] = float(energy)
            gradient_array = np.asarray(gradient, dtype=float).reshape(-1)
            if gradient_array.shape != (path.shape[1],):
                raise ValueError(
                    "string evaluator gradient must have one entry per torsion"
                )
            gradients[index] = gradient_array
        if not np.all(np.isfinite(energies)) or not np.all(np.isfinite(gradients)):
            raise ValueError("string evaluator returned non-finite values")
        tangents = np.zeros_like(path)
        tangents[1:-1] = delta(path[:-2], path[2:])
        norms = np.linalg.norm(tangents[1:-1], axis=1)
        norms = np.maximum(norms, 1.0e-12)
        tangents[1:-1] /= norms[:, None]
        normal = gradients - np.sum(gradients * tangents, axis=1)[:, None] * tangents
        force = normal.copy()
        if spring_constant:
            left = np.linalg.norm(delta(path[:-2], path[1:-1]), axis=1)
            right = np.linalg.norm(delta(path[1:-1], path[2:]), axis=1)
            force[1:-1] += spring_constant * (right - left)[:, None] * tangents[1:-1]
        residual = float(np.max(np.linalg.norm(force[1:-1], axis=1)))
        if residual <= tolerance or iteration == max_iterations:
            return TorsionalStringResult(path.copy(), energies.copy(), residual, iteration, residual <= tolerance)

        path[1:-1] = wrap(path[1:-1] - step_size * force[1:-1])
        # Uniform arc-length reparameterization while keeping endpoints fixed.
        segments = np.linalg.norm(delta(path[:-1], path[1:]), axis=1)
        cumulative = np.concatenate(([0.0], np.cumsum(segments)))
        total = float(cumulative[-1])
        if total > 1.0e-12:
            targets = np.linspace(0.0, total, len(path))
            new_path = path.copy()
            for image_index in range(1, len(path) - 1):
                segment = int(np.searchsorted(cumulative, targets[image_index], side="right") - 1)
                segment = min(max(segment, 0), len(path) - 2)
                fraction = (targets[image_index] - cumulative[segment]) / max(
                    cumulative[segment + 1] - cumulative[segment], 1.0e-12
                )
                new_path[image_index] = wrap(
                    path[segment] + fraction * delta(path[segment], path[segment + 1])
                )
            path = new_path
    raise RuntimeError("unreachable string-method state")


__all__ = ["TorsionalStringResult", "refine_torsional_string"]
