"""Versioned, group-validated optimization of transferable ZAFF parameters."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import lsqr


PARAMETER_OPTIMIZATION_SCHEMA = "matrix.architect.parameter_optimization.v1"
PARAMETER_OPTIMIZATION_RESULT_SCHEMA = (
    "matrix.architect.parameter_optimization_result.v1"
)


def _fold(group: str, count: int) -> int:
    digest = hashlib.sha256(group.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % count


@dataclass(frozen=True)
class ParameterObservation:
    group: str
    target: float
    features: Mapping[str, float]
    weight: float = 1.0

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ParameterObservation":
        return cls(
            group=str(payload["group"]),
            target=float(payload["target"]),
            features={
                str(key): float(value)
                for key, value in dict(payload["features"]).items()
            },
            weight=float(payload.get("weight", 1.0)),
        )


@dataclass(frozen=True)
class ParameterOptimizationProblem:
    observations: tuple[ParameterObservation, ...]
    initial_parameters: Mapping[str, float]
    ridge_grid: tuple[float, ...] = (1.0e-4, 1.0e-3, 1.0e-2, 1.0e-1, 1.0)
    validation_folds: int = 5
    lower_bounds: Mapping[str, float] | None = None
    upper_bounds: Mapping[str, float] | None = None

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ParameterOptimizationProblem":
        if payload.get("schema") != PARAMETER_OPTIMIZATION_SCHEMA:
            raise ValueError("unsupported ARCHITECT parameter-optimization schema")
        return cls(
            observations=tuple(
                ParameterObservation.from_dict(item)
                for item in payload["observations"]
            ),
            initial_parameters={
                str(key): float(value)
                for key, value in dict(payload.get("initial_parameters", {})).items()
            },
            ridge_grid=tuple(float(value) for value in payload.get(
                "ridge_grid", (1.0e-4, 1.0e-3, 1.0e-2, 1.0e-1, 1.0)
            )),
            validation_folds=int(payload.get("validation_folds", 5)),
            lower_bounds={
                str(key): float(value)
                for key, value in dict(payload.get("lower_bounds", {})).items()
            },
            upper_bounds={
                str(key): float(value)
                for key, value in dict(payload.get("upper_bounds", {})).items()
            },
        )


@dataclass(frozen=True)
class ParameterOptimizationResult:
    parameters: Mapping[str, float]
    increments: Mapping[str, float]
    selected_ridge: float
    cross_validation_rms: float
    training_rms_before: float
    training_rms_after: float
    parameter_order: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": PARAMETER_OPTIMIZATION_RESULT_SCHEMA,
            "parameters": dict(self.parameters),
            "increments": dict(self.increments),
            "selected_ridge": self.selected_ridge,
            "cross_validation_rms": self.cross_validation_rms,
            "training_rms_before": self.training_rms_before,
            "training_rms_after": self.training_rms_after,
            "parameter_order": list(self.parameter_order),
            "selection": "deterministic molecule-group cross-validation",
        }


def _matrix(
    observations: Sequence[ParameterObservation],
    parameter_order: tuple[str, ...],
) -> tuple[csr_matrix, np.ndarray]:
    index = {name: position for position, name in enumerate(parameter_order)}
    rows: list[int] = []
    columns: list[int] = []
    values: list[float] = []
    targets = np.empty(len(observations))
    for row, observation in enumerate(observations):
        if not math.isfinite(observation.target) or observation.weight <= 0.0:
            raise ValueError("parameter observations require finite targets and positive weights")
        scale = math.sqrt(observation.weight)
        targets[row] = scale * observation.target
        for name, value in observation.features.items():
            if name not in index or not math.isfinite(value):
                continue
            rows.append(row)
            columns.append(index[name])
            values.append(scale * value)
    return csr_matrix(
        (values, (rows, columns)),
        shape=(len(observations), len(parameter_order)),
    ), targets


def _solve(
    observations: Sequence[ParameterObservation],
    parameter_order: tuple[str, ...],
    ridge: float,
) -> np.ndarray:
    design, targets = _matrix(observations, parameter_order)
    return lsqr(
        design,
        targets,
        damp=math.sqrt(ridge),
        atol=1.0e-12,
        btol=1.0e-12,
        iter_lim=max(200, 4 * len(parameter_order)),
    )[0]


def _rms(
    observations: Sequence[ParameterObservation],
    parameter_order: tuple[str, ...],
    increments: np.ndarray,
) -> float:
    design, targets = _matrix(observations, parameter_order)
    residual = targets - design @ increments
    return float(np.sqrt(np.mean(residual * residual)))


def optimize_parameters(
    problem: ParameterOptimizationProblem,
) -> ParameterOptimizationResult:
    """Optimize one regularized parameter update without molecule leakage.

    Each observation group must identify a complete molecule or independent
    chemical system.  Folds are assigned by a stable hash of that group, so
    coordinates from one molecule can never appear in both fit and validation.
    """

    if problem.validation_folds < 2:
        raise ValueError("validation_folds must be at least two")
    if not problem.observations:
        raise ValueError("parameter optimization requires observations")
    if not problem.ridge_grid or any(value < 0.0 for value in problem.ridge_grid):
        raise ValueError("ridge_grid must contain nonnegative values")
    names = set(problem.initial_parameters)
    for observation in problem.observations:
        names.update(observation.features)
    parameter_order = tuple(sorted(names))
    scores = []
    for ridge in problem.ridge_grid:
        fold_scores = []
        for fold in range(problem.validation_folds):
            training = tuple(
                item for item in problem.observations
                if _fold(item.group, problem.validation_folds) != fold
            )
            validation = tuple(
                item for item in problem.observations
                if _fold(item.group, problem.validation_folds) == fold
            )
            if not training or not validation:
                continue
            increment = _solve(training, parameter_order, ridge)
            fold_scores.append(_rms(validation, parameter_order, increment))
        if not fold_scores:
            raise ValueError("group split produced an empty validation design")
        scores.append((float(np.mean(fold_scores)), ridge))
    cross_validation_rms, selected_ridge = min(scores)
    increments = _solve(problem.observations, parameter_order, selected_ridge)
    lower = dict(problem.lower_bounds or {})
    upper = dict(problem.upper_bounds or {})
    parameters: dict[str, float] = {}
    bounded_increments: dict[str, float] = {}
    for name, increment in zip(parameter_order, increments, strict=True):
        initial = float(problem.initial_parameters.get(name, 0.0))
        value = float(np.clip(initial + increment, lower.get(name, -np.inf), upper.get(name, np.inf)))
        parameters[name] = value
        bounded_increments[name] = value - initial
    final_increment = np.asarray([bounded_increments[name] for name in parameter_order])
    return ParameterOptimizationResult(
        parameters=parameters,
        increments=bounded_increments,
        selected_ridge=selected_ridge,
        cross_validation_rms=cross_validation_rms,
        training_rms_before=_rms(
            problem.observations, parameter_order, np.zeros(len(parameter_order))
        ),
        training_rms_after=_rms(
            problem.observations, parameter_order, final_increment
        ),
        parameter_order=parameter_order,
    )


__all__ = [
    "PARAMETER_OPTIMIZATION_RESULT_SCHEMA",
    "PARAMETER_OPTIMIZATION_SCHEMA",
    "ParameterObservation",
    "ParameterOptimizationProblem",
    "ParameterOptimizationResult",
    "optimize_parameters",
]
