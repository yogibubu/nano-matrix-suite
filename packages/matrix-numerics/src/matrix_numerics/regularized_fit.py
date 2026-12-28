"""Smooth linear expansions selected by grouped predictive error."""

from dataclasses import dataclass

import numpy as np


REGULARIZED_EXPANSION_ID = "grouped-roughness-regularization.v1"


@dataclass(frozen=True)
class RegularizedExpansion:
    coefficients: np.ndarray
    strength: float
    training_rms: float
    validation_rms: float
    effective_terms: float


def squared_wave_numbers(wavevectors):
    """Penalty weights for a squared-Laplacian objective in scaled coordinates."""
    waves = np.asarray(wavevectors, dtype=float)
    if waves.ndim != 2 or not np.all(np.isfinite(waves)):
        raise ValueError("finite term-by-coordinate wavevectors required")
    return np.sum(waves**2, axis=1)


def fit_regularized_expansion(design, values, penalty, *, groups=None, strengths=None):
    """Fit a real expansion with strictly positive, predictively selected smoothing.

    The objective is the mean squared residual plus strength times the
    squared norm of the weighted coefficients. A zero weight leaves the
    corresponding term unconstrained by smoothing. Group labels hold all
    observations derived from the same geometry out together.
    """
    design = np.asarray(design, dtype=float)
    values = np.asarray(values, dtype=float)
    penalty = np.asarray(penalty, dtype=float)
    if (design.ndim != 2 or len(design) < 3 or not design.shape[1]
            or values.shape != (len(design),) or penalty.shape != (design.shape[1],)
            or not all(np.all(np.isfinite(x)) for x in (design, values, penalty))
            or np.any(penalty < 0) or not np.any(penalty > 0)):
        raise ValueError("finite linear observations and nonnegative roughness weights required")
    if groups is None:
        groups = np.arange(len(design))
    groups = np.asarray(groups)
    if groups.shape != (len(design),):
        raise ValueError("provide one hold-out group label per observation")
    group_ids, membership = np.unique(groups, return_inverse=True)
    if len(group_ids) < 2:
        raise ValueError("at least two independent observation groups required")
    folds = tuple(np.flatnonzero(membership == i) for i in range(len(group_ids)))
    folds_by_size = {
        size: np.stack([fold for fold in folds if len(fold) == size])
        for size in {len(fold) for fold in folds}
    }
    strengths = np.logspace(-12, 1, 66) if strengths is None else np.asarray(strengths, dtype=float)
    if (strengths.ndim != 1 or not strengths.size
            or not np.all(np.isfinite(strengths)) or np.any(strengths <= 0)):
        raise ValueError("regularization strengths must be finite and strictly positive")

    gram = design.T @ design
    rhs = design.T @ values
    weights = np.diag(penalty**2)
    result = None
    for strength in strengths:
        # Keep the effective penalty fixed within each cross-validation fold
        # so the deleted residuals can be calculated from the smoother blocks.
        system = gram + len(design) * strength * weights
        influence = np.linalg.solve(system, design.T)
        coefficients = np.linalg.solve(system, rhs)
        residual = design @ coefficients - values
        error = 0.0
        for size, indices in folds_by_size.items():
            blocks = design[indices] @ influence.T[indices].swapaxes(-1, -2)
            deleted = np.linalg.solve(np.eye(size) - blocks, residual[indices][..., None])
            error += float(np.sum(deleted**2))
        validation = np.sqrt(error / len(design))
        if result is None or validation < result.validation_rms:
            result = RegularizedExpansion(
                coefficients, float(strength), float(np.sqrt(np.mean(residual**2))),
                float(validation), float(np.einsum("ij,ji->", design, influence)),
            )
    return result
