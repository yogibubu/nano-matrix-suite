"""Numerical trust-region and Levenberg--Marquardt solvers for MORPHEUS."""

from __future__ import annotations

import numpy as np

from matrix_morpheus.numerics import limit_step, objective

from .models import TrustRegionStep
from matrix_numerics.trust_region import (
    svd_trust_region_lm_step,
    _rank_revealing_lm_step,  # noqa: F401 - retain the legacy private import path
    _augmented_qr_lm_step,  # noqa: F401 - retain the legacy private import path
    _cauchy_step,
)


TRUST_REGION_MIN_RADIUS = 1.0e-10
DAMPING_MIN = 1.0e-14
DAMPING_MAX = 1.0e12


def _adaptive_lm_step(
    jac_weighted: np.ndarray,
    weighted_residual: np.ndarray,
    damping: float,
    trust_radius: float,
) -> TrustRegionStep:
    if jac_weighted.size == 0 or jac_weighted.shape[1] == 0:
        return TrustRegionStep(
            np.zeros((0,), dtype=float), max(float(damping), 0.0), False, "empty"
        )
    step_result = _svd_trust_region_lm_step(jac_weighted, weighted_residual, damping, trust_radius)
    step = step_result.step
    predicted = _predicted_reduction(
        weighted_residual,
        jac_weighted,
        step,
        scale=1.0,
        current_objective=objective(weighted_residual),
    )
    if predicted <= 0.0 or not np.all(np.isfinite(step)):
        step = limit_step(_cauchy_step(jac_weighted, weighted_residual), trust_radius)
        step_result = TrustRegionStep(
            step,
            max(float(damping), 0.0),
            trust_radius > 0.0 and float(np.linalg.norm(step)) >= 0.99 * trust_radius,
            "cauchy_fallback",
        )
    return step_result


def _svd_trust_region_lm_step(jac_weighted, weighted_residual, damping, trust_radius):
    # Preserve MORPHEUS's result type and residual-sign convention.
    step = svd_trust_region_lm_step(jac_weighted, weighted_residual, damping, trust_radius)
    return TrustRegionStep(step.step, step.shift, step.on_boundary, step.solver)


def _predicted_reduction(
    weighted_residual: np.ndarray,
    jac_weighted: np.ndarray,
    reduced_step: np.ndarray,
    *,
    scale: float,
    current_objective: float,
) -> float:
    if reduced_step.size == 0:
        return 0.0
    predicted_residual = weighted_residual - float(scale) * (jac_weighted @ reduced_step)
    predicted_objective = objective(predicted_residual)
    reduction = float(current_objective - predicted_objective)
    return reduction if np.isfinite(reduction) else 0.0


def _accepted_trust_update(
    damping: float,
    trust_radius: float,
    ratio: float,
    scale: float,
    step_norm: float,
    max_step: float,
) -> tuple[float, float]:
    ratio = float(ratio) if np.isfinite(ratio) else 0.0
    step_norm = float(step_norm) if np.isfinite(step_norm) else 0.0
    scale = float(scale) if np.isfinite(scale) else 0.0
    damping_floor = max(float(damping), DAMPING_MIN)
    if ratio < 0.25 or scale < 0.5:
        new_damping = min(max(damping_floor * 4.0, DAMPING_MIN), DAMPING_MAX)
        new_radius = _contracted_trust_radius(trust_radius, max_step, step_norm, 0.5)
    elif ratio > 0.75 and scale >= 0.9 and _step_near_trust_boundary(step_norm, trust_radius):
        new_damping = max(damping_floor / 3.0, DAMPING_MIN)
        new_radius = _expanded_trust_radius(trust_radius, max_step, step_norm)
    else:
        new_damping = max(damping_floor / 1.5, DAMPING_MIN)
        new_radius = trust_radius
    return new_damping, new_radius


def _rejected_trust_update(
    damping: float, trust_radius: float, max_step: float
) -> tuple[float, float]:
    damping_floor = max(float(damping), DAMPING_MIN)
    return min(damping_floor * 8.0, DAMPING_MAX), _scaled_trust_radius(trust_radius, max_step, 0.35)


def _scaled_trust_radius(trust_radius: float, max_step: float, scale: float) -> float:
    if max_step <= 0.0:
        return trust_radius
    current = trust_radius if trust_radius > 0.0 else max_step
    return max(float(current) * float(scale), _minimum_trust_radius(max_step))


def _contracted_trust_radius(
    trust_radius: float, max_step: float, step_norm: float, scale: float
) -> float:
    if max_step <= 0.0:
        return trust_radius
    current = trust_radius if trust_radius > 0.0 else max_step
    floor = _minimum_trust_radius(max_step)
    if step_norm > 0.0:
        proposed = min(float(current) * float(scale), max(2.0 * step_norm, floor))
    else:
        proposed = float(current) * float(scale)
    return max(float(proposed), floor)


def _expanded_trust_radius(trust_radius: float, max_step: float, step_norm: float) -> float:
    if max_step <= 0.0:
        return trust_radius
    current = trust_radius if trust_radius > 0.0 else max_step
    proposed = max(current * 1.8, step_norm * 2.0, _minimum_trust_radius(max_step))
    return min(float(max_step), float(proposed))


def _minimum_trust_radius(max_step: float) -> float:
    if max_step > 0.0 and np.isfinite(max_step):
        return max(TRUST_REGION_MIN_RADIUS, 1.0e-9 * float(max_step))
    return TRUST_REGION_MIN_RADIUS


def _step_near_trust_boundary(step_norm: float, trust_radius: float) -> bool:
    if trust_radius <= 0.0 or not np.isfinite(trust_radius):
        return False
    return float(step_norm) >= 0.80 * float(trust_radius)


def _trust_region_is_stalled(
    damping: float, trust_radius: float, stalled_rejections: int, max_step: float
) -> bool:
    if stalled_rejections < 5:
        return False
    if damping >= 0.999 * DAMPING_MAX:
        return True
    return trust_radius > 0.0 and trust_radius <= 10.0 * _minimum_trust_radius(max_step)


def _objective_has_stabilized(
    previous_objective: float | None, current_objective: float, tolerance_MHz: float
) -> bool:
    if previous_objective is None:
        return False
    if not np.isfinite(previous_objective) or not np.isfinite(current_objective):
        return False
    absolute = max(float(tolerance_MHz) * float(tolerance_MHz), 1.0e-14)
    relative = 1.0e-10 * max(1.0, abs(float(previous_objective)), abs(float(current_objective)))
    return abs(float(previous_objective) - float(current_objective)) <= max(absolute, relative)
