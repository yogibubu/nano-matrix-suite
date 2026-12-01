"""Dependency-light inspection and projection primitives for MATRIX artifacts."""

from __future__ import annotations

import hashlib
import platform
from pathlib import Path
from typing import Sequence

import numpy as np
from matrix_core import atomic_json_write


def _validated_matrix(values: np.ndarray) -> np.ndarray:
    matrix = np.asarray(values, dtype=float)
    if matrix.ndim != 2 or len(matrix) == 0 or matrix.shape[1] == 0:
        raise ValueError("NIOBE expects a nonempty two-dimensional matrix")
    if np.any(~np.isfinite(matrix)):
        raise ValueError("NIOBE matrices must contain only finite values")
    return matrix


def inspect_array(values: np.ndarray) -> dict[str, object]:
    """Return deterministic shape, range and missingness diagnostics."""

    matrix = np.asarray(values)
    finite = np.isfinite(matrix) if np.issubdtype(matrix.dtype, np.number) else None
    result: dict[str, object] = {
    "schema": "matrix.niobe.array_inspection.v1",
        "ndim": int(matrix.ndim),
        "shape": [int(value) for value in matrix.shape],
        "dtype": str(matrix.dtype),
    }
    if finite is not None and matrix.size:
        result.update(
            {
                "finite_fraction": float(np.mean(finite)),
                "finite_count": int(np.count_nonzero(finite)),
                "nonfinite_count": int(np.size(finite) - np.count_nonzero(finite)),
                "row_count": int(matrix.shape[0]) if matrix.ndim >= 1 else 0,
                "column_count": int(matrix.shape[1]) if matrix.ndim >= 2 else 0,
                "minimum": None if not np.any(finite) else float(np.nanmin(matrix)),
                "maximum": None if not np.any(finite) else float(np.nanmax(matrix)),
                "mean": None if not np.any(finite) else float(np.nanmean(matrix)),
            }
        )
    return result


def pca_report(
    values: np.ndarray,
    *,
    components: int = 3,
    standardize: bool = False,
    feature_labels: Sequence[str] | None = None,
    random_seed: int | None = None,
    input_sha256: str | None = None,
    source: str | None = None,
) -> dict[str, object]:
    """Return an SVD-based PCA projection and loadings report."""

    matrix = _validated_matrix(values)
    if input_sha256 is None:
        input_sha256 = hashlib.sha256(np.ascontiguousarray(matrix).tobytes()).hexdigest()
    component_count = int(components)
    if component_count < 1 or component_count > min(matrix.shape):
        raise ValueError("PCA components must fit the input matrix")
    if feature_labels is None:
        names = tuple(f"feature_{index}" for index in range(matrix.shape[1]))
    else:
        names = tuple(str(label) for label in feature_labels)
        if len(names) != matrix.shape[1]:
            raise ValueError("PCA feature labels must match matrix columns")
    mean = np.mean(matrix, axis=0)
    centered = matrix - mean
    scale = np.std(centered, axis=0, ddof=1) if standardize and len(matrix) > 1 else np.ones(matrix.shape[1])
    if standardize:
        scale = np.where(scale > 0.0, scale, 1.0)
        centered = centered / scale
    left, singular_values, right_transpose = np.linalg.svd(centered, full_matrices=False)
    # SVD signs are mathematically arbitrary and may differ across BLAS
    # implementations.  Canonicalize each component by its largest loading.
    for index in range(right_transpose.shape[0]):
        pivot = int(np.argmax(np.abs(right_transpose[index])))
        if right_transpose[index, pivot] < 0.0:
            left[:, index] *= -1.0
            right_transpose[index] *= -1.0
    variance = singular_values**2
    variance_fraction = variance / float(np.sum(variance)) if np.sum(variance) else np.zeros_like(variance)
    loadings = right_transpose[:component_count] * singular_values[:component_count, None]
    return {
        "schema": "matrix.niobe.pca.v1",
        "frame_count": int(len(matrix)),
        "feature_count": int(matrix.shape[1]),
        "rank": int(np.linalg.matrix_rank(centered)),
        "components": component_count,
        "standardize": bool(standardize),
        "feature_labels": list(names),
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "singular_values": singular_values[:component_count].tolist(),
        "explained_variance_fraction": variance_fraction[:component_count].tolist(),
        "explained_variance_cumulative": np.cumsum(variance_fraction[:component_count]).tolist(),
        "loadings": loadings.tolist(),
        "coordinates": (left[:, :component_count] * singular_values[:component_count]).tolist(),
        "provenance": {
            "algorithm": "svd",
            "numpy_version": np.__version__,
            "platform": platform.platform(),
            "random_seed": random_seed,
            "input_sha256": input_sha256,
            "source": source,
            "sign_convention": "largest_absolute_loading_positive",
        },
    }


def write_json_report(report: dict[str, object], path: str | Path) -> Path:
    """Write one NIOBE report atomically as UTF-8 JSON."""

    target = Path(path)
    atomic_json_write(target, report)
    return target
