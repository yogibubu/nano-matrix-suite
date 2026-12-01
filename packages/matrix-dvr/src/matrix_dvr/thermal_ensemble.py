"""Coordinate ensembles from quadrature-weighted vibrational eigenfunctions."""

import numpy as np


def thermal_coordinate_probabilities(weighted_wavefunctions, populations):
    """Return the probability at each quadrature point in the joint grid.

    Columns already contain the square roots of quadrature weights in the
    solver's measure. A truncated set of populations can preserve its mass.
    """
    waves = np.asarray(weighted_wavefunctions)
    weights = np.asarray(populations, float)
    if (waves.ndim != 2 or not waves.shape[0] or not waves.shape[1]
            or weights.shape != (waves.shape[1],)
            or not np.all(np.isfinite(waves)) or not np.all(np.isfinite(weights))
            or np.any(weights < 0)):
        raise ValueError("Finite weighted eigenfunctions and nonnegative populations required")
    return abs(waves)**2 @ weights


def sample_coordinate_ensemble(points, probabilities, count, rng):
    """Draw joint coordinates from a discrete quadrature distribution."""
    points = np.asarray(points)
    probabilities = np.asarray(probabilities, float)
    if (points.ndim != 2 or probabilities.shape != (len(points),)
            or not np.all(np.isfinite(points)) or not np.all(np.isfinite(probabilities))
            or np.any(probabilities < 0) or not 0 < probabilities.sum() < np.inf
            or not isinstance(count, (int, np.integer)) or count < 1):
        raise ValueError("Finite grid, positive probability mass and sample count required")
    indices = rng.choice(len(points), size=count, p=probabilities / probabilities.sum())
    return points[indices], indices
