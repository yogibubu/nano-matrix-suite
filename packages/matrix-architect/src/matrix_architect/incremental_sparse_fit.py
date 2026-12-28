"""Sparse incremental least-squares fitting for zoomable ZAFF fields."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Mapping, Sequence

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import lsmr, svds


ZAFF_INCREMENTAL_FIT_SCHEMA = "matrix.architect.zaff_incremental_sparse_fit.v1"


@dataclass(frozen=True)
class IncrementalZaffFitResult:
    coefficient_labels: tuple[str, ...]
    coefficients: tuple[float, ...]
    observations: int
    numerical_rank: int
    condition_number: float
    residual_norm: float
    batches: tuple[str, ...]
    state_sha256: str
    schema: str = ZAFF_INCREMENTAL_FIT_SCHEMA

    @property
    def coefficient_map(self) -> dict[str, float]:
        return dict(zip(self.coefficient_labels, self.coefficients, strict=True))

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "coefficient_labels": list(self.coefficient_labels),
            "coefficients": list(self.coefficients),
            "observations": self.observations,
            "numerical_rank": self.numerical_rank,
            "condition_number": self.condition_number,
            "residual_norm": self.residual_norm,
            "batches": list(self.batches),
            "state_sha256": self.state_sha256,
        }


class IncrementalSparseZaffFit:
    """Accumulate sparse derivative blocks and solve without dense design storage.

    Rows are mappings from stable term identifiers to derivatives.  Previously
    certified coefficients can be fixed, so a new acquisition updates only the
    remaining ZAFF correction.  Numerical rank is derived from singular values
    and is therefore invariant to an orthogonal rotation of the ESALC-I basis.
    """

    def __init__(
        self,
        coefficient_labels: Sequence[str],
        *,
        fixed_coefficients: Mapping[str, float] | None = None,
        rank_relative_tolerance: float = 1.0e-10,
    ) -> None:
        labels = tuple(str(label).strip() for label in coefficient_labels)
        if not labels or any(not label for label in labels) or len(set(labels)) != len(labels):
            raise ValueError("incremental ZAFF fit requires unique coefficient labels")
        fixed = {str(key): float(value) for key, value in (fixed_coefficients or {}).items()}
        if not set(fixed) <= set(labels) or any(not math.isfinite(value) for value in fixed.values()):
            raise ValueError("fixed ZAFF coefficients must be finite known terms")
        if not 0.0 < rank_relative_tolerance < 1.0:
            raise ValueError("rank_relative_tolerance must lie between zero and one")
        self.coefficient_labels = labels
        self.fixed_coefficients = fixed
        self.rank_relative_tolerance = float(rank_relative_tolerance)
        self._index = {label: index for index, label in enumerate(labels)}
        self._blocks: list[sparse.csr_matrix] = []
        self._targets: list[np.ndarray] = []
        self._batch_ids: list[str] = []

    def add_block(
        self,
        batch_id: str,
        rows: Sequence[Mapping[str, float]],
        observations: Sequence[float],
        *,
        weights: Sequence[float] | None = None,
    ) -> None:
        identifier = str(batch_id).strip()
        if not identifier or identifier in self._batch_ids:
            raise ValueError("incremental ZAFF batches require unique identifiers")
        targets = np.asarray(observations, dtype=float).reshape(-1)
        if len(rows) != targets.size or not targets.size or np.any(~np.isfinite(targets)):
            raise ValueError("incremental ZAFF rows and observations must be finite and aligned")
        scale = np.ones(targets.size) if weights is None else np.sqrt(np.asarray(weights, dtype=float))
        if scale.shape != targets.shape or np.any(~np.isfinite(scale)) or np.any(scale <= 0.0):
            raise ValueError("incremental ZAFF weights must be finite and positive")
        data: list[float] = []
        row_indices: list[int] = []
        column_indices: list[int] = []
        adjusted = targets.copy()
        for row_index, row in enumerate(rows):
            if not row:
                raise ValueError("incremental ZAFF design rows cannot be empty")
            for label, raw_value in row.items():
                if label not in self._index:
                    raise ValueError(f"unknown ZAFF coefficient in sparse row: {label}")
                value = float(raw_value)
                if not math.isfinite(value):
                    raise ValueError("incremental ZAFF design values must be finite")
                if label in self.fixed_coefficients:
                    adjusted[row_index] -= value * self.fixed_coefficients[label]
                else:
                    row_indices.append(row_index)
                    column_indices.append(self._index[label])
                    data.append(value * scale[row_index])
        matrix = sparse.csr_matrix(
            (data, (row_indices, column_indices)),
            shape=(targets.size, len(self.coefficient_labels)),
            dtype=float,
        )
        matrix.eliminate_zeros()
        if np.any(np.diff(matrix.indptr) == 0):
            raise ValueError("a sparse ZAFF row has no variable coefficient after fixed subtraction")
        self._blocks.append(matrix)
        self._targets.append(adjusted * scale)
        self._batch_ids.append(identifier)

    def solve(self) -> IncrementalZaffFitResult:
        if not self._blocks:
            raise ValueError("incremental ZAFF fit has no observations")
        design = sparse.vstack(self._blocks, format="csr")
        targets = np.concatenate(self._targets)
        active = np.asarray(
            [index for index, label in enumerate(self.coefficient_labels) if label not in self.fixed_coefficients],
            dtype=int,
        )
        if not active.size:
            values = np.asarray([self.fixed_coefficients[label] for label in self.coefficient_labels])
            residual = design @ np.zeros(len(self.coefficient_labels)) - targets
            return self._result(values, design.shape[0], 0, 1.0, residual)
        reduced = design[:, active]
        rank, condition = _orientation_invariant_rank(
            reduced, self.rank_relative_tolerance
        )
        solved = lsmr(
            reduced,
            targets,
            atol=self.rank_relative_tolerance,
            btol=self.rank_relative_tolerance,
        )
        solution = solved[0]
        condition = max(condition, float(solved[6]))
        values = np.zeros(len(self.coefficient_labels))
        values[active] = solution
        for label, value in self.fixed_coefficients.items():
            values[self._index[label]] = value
        residual = reduced @ solution - targets
        return self._result(values, design.shape[0], rank, condition, residual)

    def _result(self, values, observations, rank, condition, residual):
        state = {
            "schema": ZAFF_INCREMENTAL_FIT_SCHEMA,
            "coefficient_labels": self.coefficient_labels,
            "fixed_coefficients": self.fixed_coefficients,
            "batches": self._batch_ids,
            "observations": int(observations),
            "coefficients": [float(value) for value in values],
        }
        digest = hashlib.sha256(
            json.dumps(state, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        return IncrementalZaffFitResult(
            self.coefficient_labels,
            tuple(float(value) for value in values),
            int(observations),
            int(rank),
            float(condition),
            float(np.linalg.norm(residual)),
            tuple(self._batch_ids),
            digest,
        )


def _orientation_invariant_rank(matrix, relative_tolerance: float) -> tuple[int, float]:
    smaller = min(matrix.shape)
    if smaller <= 512:
        singular = np.linalg.svd(matrix.toarray(), compute_uv=False)
        tolerance = relative_tolerance * singular[0]
        rank = int(np.count_nonzero(singular > tolerance))
        condition = math.inf if rank < matrix.shape[1] else float(singular[0] / singular[-1])
        return rank, condition
    largest = float(svds(matrix, k=1, which="LM", return_singular_vectors=False)[0])
    smallest = float(svds(matrix, k=1, which="SM", return_singular_vectors=False)[0])
    if smallest <= relative_tolerance * largest:
        raise ValueError("large sparse ZAFF design is numerically rank deficient")
    return matrix.shape[1], largest / smallest


__all__ = [
    "ZAFF_INCREMENTAL_FIT_SCHEMA",
    "IncrementalSparseZaffFit",
    "IncrementalZaffFitResult",
]
