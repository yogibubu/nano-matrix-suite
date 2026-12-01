"""Frozen pre-extraction clustering reference for differential tests only.

Source: saccharin_beyond_pmm_certification.py, 8 November 2026.
The electronic projector is replaced by a deterministic test callback.
"""

from __future__ import annotations

import numpy as np
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from matrix_gfn2 import ElectronicClusteringPolicy


def _project_cluster(*_args):
    """The frozen reference requires the deterministic test projector."""
    raise RuntimeError("install the test projector before evaluating the frozen reference")


def _initial_geometric_labels(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reproduce the deterministic two-basin KEYMAKER geometric partition."""

    rng = np.random.default_rng(61455)
    centers = features[rng.choice(len(features), 2, replace=False)].copy()
    for _ in range(100):
        distances = np.sum((features[:, None] - centers[None]) ** 2, axis=2)
        labels = np.argmin(distances, axis=1)
        updated = np.asarray(
            [
                np.mean(features[labels == cluster], axis=0)
                if np.any(labels == cluster)
                else centers[cluster]
                for cluster in range(2)
            ]
        )
        if np.max(np.abs(updated - centers)) < 1.0e-8:
            break
        centers = updated
    medoids = np.asarray(
        [
            members[
                np.argmin(
                    np.linalg.norm(features[members] - centers[cluster], axis=1)
                )
            ]
            for cluster in range(2)
            for members in (np.flatnonzero(labels == cluster),)
        ],
        dtype=np.int64,
    )
    return labels, medoids
def _balanced_electronic_bisection(
    members: np.ndarray, descriptors: np.ndarray, minimum_size: int
) -> tuple[np.ndarray, np.ndarray]:
    local = descriptors[members]
    squared = np.sum((local[:, None] - local[None]) ** 2, axis=2)
    first, second = np.unravel_index(int(np.argmax(squared)), squared.shape)
    direction = local[second] - local[first]
    if float(direction @ direction) <= np.finfo(float).eps:
        order = np.argsort(members, kind="stable")
    else:
        projection = local @ direction
        order = np.lexsort((members, projection))
    midpoint = len(order) // 2
    midpoint = min(max(midpoint, minimum_size), len(order) - minimum_size)
    return members[order[:midpoint]], members[order[midpoint:]]
def _adaptive_projected_clustering(
    initial_labels: np.ndarray,
    active_indices: np.ndarray,
    features: np.ndarray,
    descriptors: np.ndarray,
    reference_values: np.ndarray,
    frames: np.ndarray,
    elements: tuple[str, ...],
    charges: np.ndarray,
    policy: ElectronicClusteringPolicy,
) -> tuple[
    np.ndarray,
    list[dict[str, object]],
    np.ndarray,
    np.ndarray,
    int,
    float,
    float,
    float,
]:
    """Split clusters and rebuild the projected operator at every child medoid."""

    pending = [
        (active_indices[initial_labels[active_indices] == cluster], 0)
        for cluster in sorted(set(initial_labels.tolist()))
    ]
    finished: list[dict[str, object]] = []
    projected = np.empty_like(reference_values)
    overlap = np.empty(len(frames), dtype=float)
    split_count = 0
    projected_seconds = 0.0
    production_projected_seconds = 0.0
    production_reference_seconds = 0.0
    while pending:
        members, depth = pending.pop(0)
        center = np.mean(features[members], axis=0)
        representative = int(
            members[np.argmin(np.linalg.norm(features[members] - center, axis=1))]
        )
        approximation, local_overlap, elapsed, evaluation_seconds = _project_cluster(
            members, representative, frames, elements, charges
        )
        projected_seconds += elapsed
        residual_matrix = (
            reference_values[members]
            - reference_values[representative]
            - approximation
            + approximation[np.flatnonzero(members == representative)[0]]
        )
        member_residual = np.max(np.abs(residual_matrix), axis=1)
        maximum = float(np.max(member_residual, initial=0.0))
        rms = float(np.sqrt(np.mean(residual_matrix * residual_matrix)))
        qualified = bool(
            maximum <= policy.maximum_residual_hartree
            and rms <= policy.maximum_rms_residual_hartree
        )
        can_split = bool(
            not qualified
            and depth < policy.maximum_split_depth
            and len(members) >= 2 * policy.minimum_cluster_size
        )
        if can_split:
            left, right = _balanced_electronic_bisection(
                members, descriptors, policy.minimum_cluster_size
            )
            pending.extend(((left, depth + 1), (right, depth + 1)))
            split_count += 1
            continue
        projected[members] = approximation
        overlap[members] = local_overlap
        production_projected_seconds += evaluation_seconds
        production_reference_seconds += elapsed - evaluation_seconds
        finished.append(
            {
                "members": members,
                "representative": representative,
                "maximum": maximum,
                "rms": rms,
                "depth": depth,
                "qualified": qualified,
            }
        )
    finished.sort(key=lambda record: int(np.min(record["members"])))
    labels = np.full(len(frames), -1, dtype=np.int64)
    for cluster, record in enumerate(finished):
        labels[np.asarray(record["members"], dtype=np.int64)] = cluster
    return (
        labels,
        finished,
        projected,
        overlap,
        split_count,
        projected_seconds,
        production_projected_seconds,
        production_reference_seconds,
    )
def _assign_and_project_controls(
    controls: np.ndarray,
    labels: np.ndarray,
    records: list[dict[str, object]],
    geometric_labels: np.ndarray,
    descriptors: np.ndarray,
    frames: np.ndarray,
    elements: tuple[str, ...],
    charges: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    representatives = np.asarray(
        [int(record["representative"]) for record in records], dtype=np.int64
    )
    assigned = np.empty(len(controls), dtype=np.int64)
    for local, frame in enumerate(controls):
        eligible = np.flatnonzero(
            geometric_labels[representatives] == geometric_labels[frame]
        )
        distance = np.linalg.norm(
            descriptors[representatives[eligible]] - descriptors[frame], axis=1
        )
        assigned[local] = int(eligible[np.argmin(distance)])
    projected = np.empty((len(controls), 6), dtype=float)
    overlap = np.empty(len(controls), dtype=float)
    elapsed = 0.0
    evaluation_elapsed = 0.0
    for cluster in sorted(set(assigned.tolist())):
        local = np.flatnonzero(assigned == cluster)
        representative = int(representatives[cluster])
        members = np.concatenate(([representative], controls[local]))
        values, margins, seconds, evaluation_seconds = _project_cluster(
            members, representative, frames, elements, charges
        )
        elapsed += seconds
        evaluation_elapsed += evaluation_seconds
        projected[local] = values[1:]
        overlap[local] = margins[1:]
        labels[controls[local]] = cluster
    return assigned, projected, overlap, elapsed, evaluation_elapsed
