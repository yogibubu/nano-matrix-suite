"""Descriptor diagnostics owned by CYPHER."""
from __future__ import annotations
import numpy as np
from typing import Sequence

def descriptor_outliers(values: np.ndarray, *, threshold: float = 3.5, labels: Sequence[str] | None = None) -> dict[str, object]:
    x = np.asarray(values, dtype=float)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all(): raise ValueError("CYPHER outlier input must be a finite nonempty matrix")
    median = np.median(x, axis=0); mad = np.median(np.abs(x - median), axis=0); scale = np.where(mad > 0, 1.4826 * mad, 1.0)
    scores = np.max(np.abs((x - median) / scale), axis=1); names = list(labels) if labels is not None else [str(i) for i in range(len(x))]
    if len(names) != len(x): raise ValueError("outlier labels must match descriptor rows")
    return {"schema": "matrix.cypher.descriptor_outliers.v1", "threshold": float(threshold), "scores": scores.tolist(), "outlier_indices": np.flatnonzero(scores > threshold).astype(int).tolist(), "outlier_labels": [names[i] for i in np.flatnonzero(scores > threshold)], "median": median.tolist(), "mad_scale": scale.tolist()}

def descriptor_correlations(values: np.ndarray, *, feature_labels: Sequence[str] | None = None) -> dict[str, object]:
    x = np.asarray(values, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2 or not np.isfinite(x).all(): raise ValueError("CYPHER correlation input must have at least two finite rows")
    labels = list(feature_labels) if feature_labels is not None else [f"feature_{i}" for i in range(x.shape[1])]
    if len(labels) != x.shape[1]: raise ValueError("correlation labels must match descriptor columns")
    matrix = np.corrcoef(x, rowvar=False); pairs = [{"left": labels[i], "right": labels[j], "correlation": float(matrix[i, j])} for i in range(len(labels)) for j in range(i + 1, len(labels))]
    return {"schema": "matrix.cypher.descriptor_correlations.v1", "feature_labels": labels, "correlation_matrix": matrix.tolist(), "ranked_pairs": sorted(pairs, key=lambda item: (-abs(item["correlation"]), item["left"], item["right"]))}

def cluster_threshold_sensitivity(values: np.ndarray, thresholds: Sequence[float], cluster_function) -> dict[str, object]:
    """Evaluate cluster-count/population drift over explicit cutoff values."""
    x = np.asarray(values, dtype=float)
    if not thresholds: raise ValueError("threshold grid must not be empty")
    rows = []
    for threshold in thresholds:
        result = cluster_function(x, geometric_rms_threshold=float(threshold))
        labels_value = getattr(result, "labels", None)
        if labels_value is None and isinstance(result, dict): labels_value = result.get("labels")
        labels = np.asarray(labels_value, dtype=int)
        _, counts = np.unique(labels, return_counts=True)
        rows.append({"threshold": float(threshold), "cluster_count": int(len(counts)), "populations": sorted(counts.astype(int).tolist(), reverse=True)})
    return {"schema": "matrix.cypher.cluster_threshold_sensitivity.v1", "thresholds": rows, "cluster_count_range": [min(row["cluster_count"] for row in rows), max(row["cluster_count"] for row in rows)]}

def cluster_population_bootstrap(labels: Sequence[int], *, repeats: int = 200, random_seed: int = 0) -> dict[str, object]:
    labels = np.asarray(labels, dtype=int)
    if labels.ndim != 1 or not len(labels) or repeats < 1: raise ValueError("labels and repeats must be positive")
    rng = np.random.default_rng(random_seed); unique = np.unique(labels); samples = np.empty((repeats, len(unique)), dtype=float)
    for index in range(repeats): samples[index] = [np.mean(labels[rng.integers(0, len(labels), len(labels))] == value) for value in unique]
    return {"schema": "matrix.cypher.cluster_population_bootstrap.v1", "labels": unique.tolist(), "repeats": repeats, "random_seed": random_seed, "mean": samples.mean(axis=0).tolist(), "lower_95": np.quantile(samples, .025, axis=0).tolist(), "upper_95": np.quantile(samples, .975, axis=0).tolist()}
