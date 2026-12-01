"""Sampler-neutral clustering of MC, MD, and genetic exploration ensembles."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .solvent import EnsembleClusterAnalysis, FastClusteringConfig, cluster_phase_space


@dataclass(frozen=True)
class ExplorationClusterAnalysis:
    """CYPHER reduction shared by Monte Carlo, dynamics, and genetic searches."""

    sampler: str
    clustering: EnsembleClusterAnalysis
    descriptor_matrix: np.ndarray
    pareto_sample_indices: np.ndarray
    selected_sample_indices: np.ndarray
    objective_extreme_indices: np.ndarray


def mixed_coordinate_embedding(
    values: np.ndarray,
    bounds: Sequence[Sequence[float]],
    *,
    periodic_indices: Sequence[int] = (),
    rotation_blocks: Sequence[Sequence[int]] = (),
    exchangeable_pose_groups: Sequence[Sequence[Sequence[int]]] = (),
) -> np.ndarray:
    """Embed bounded, circular, and SO(3) variables in one smooth feature space.

    Periodic coordinates use sine/cosine pairs. Complete three-component
    rotation-vector blocks use the sign-invariant outer product of their unit
    quaternions, avoiding the antipodal quaternion discontinuity.
    """

    points = np.asarray(values, dtype=float)
    limits = np.asarray(bounds, dtype=float)
    if (
        points.ndim != 2
        or points.shape[1] == 0
        or limits.shape != (points.shape[1], 2)
        or np.any(~np.isfinite(points))
        or np.any(~np.isfinite(limits))
        or np.any(limits[:, 1] <= limits[:, 0])
    ):
        raise ValueError("invalid exploration coordinates or bounds")
    periodic = tuple(int(index) for index in periodic_indices)
    rotations = tuple(tuple(int(index) for index in block) for block in rotation_blocks)
    if (
        len(set(periodic)) != len(periodic)
        or any(index < 0 or index >= points.shape[1] for index in periodic)
        or any(len(block) != 3 or len(set(block)) != 3 for block in rotations)
        or any(index < 0 or index >= points.shape[1] for block in rotations for index in block)
    ):
        raise ValueError("invalid periodic indices or SO(3) blocks")
    rotation_indices = {index for block in rotations for index in block}
    if rotation_indices.intersection(periodic):
        raise ValueError("an exploration variable cannot be both periodic and in an SO(3) block")
    if len(rotation_indices) != 3 * len(rotations):
        raise ValueError("SO(3) rotation blocks must be disjoint")
    exchangeable = tuple(
        tuple(tuple(int(index) for index in block) for block in group)
        for group in exchangeable_pose_groups
    )
    exchangeable_indices = {
        index for group in exchangeable for block in group for index in block
    }
    exchangeable_rotations = {
        tuple(block[3:]) for group in exchangeable for block in group
    }
    if (
        any(len(group) < 2 for group in exchangeable)
        or any(len(block) != 6 or len(set(block)) != 6 for group in exchangeable for block in group)
        or any(
            index < 0 or index >= points.shape[1]
            for index in exchangeable_indices
        )
        or len(exchangeable_indices)
        != sum(len(block) for group in exchangeable for block in group)
        or any(tuple(block[3:]) not in rotations for group in exchangeable for block in group)
        or exchangeable_indices.intersection(periodic)
    ):
        raise ValueError("invalid exchangeable rigid-pose groups")

    span = limits[:, 1] - limits[:, 0]
    columns: list[np.ndarray] = []
    for index in range(points.shape[1]):
        if index in rotation_indices or index in exchangeable_indices:
            continue
        normalized = (points[:, index] - limits[index, 0]) / span[index]
        if index in periodic:
            phase = 2.0 * np.pi * normalized
            columns.extend((np.cos(phase), np.sin(phase)))
        else:
            columns.append(normalized)
    for block in rotations:
        if block in exchangeable_rotations:
            continue
        quaternion = _quaternion_from_rotation_vectors(points[:, block])
        outer = np.einsum("ni,nj->nij", quaternion, quaternion).reshape(len(points), 16)
        columns.extend(outer[:, index] for index in range(16))
    for group in exchangeable:
        block_embeddings = []
        for block in group:
            translation = (
                points[:, block[:3]] - limits[np.asarray(block[:3]), 0]
            ) / span[np.asarray(block[:3])]
            quaternion = _quaternion_from_rotation_vectors(points[:, block[3:]])
            outer = np.einsum("ni,nj->nij", quaternion, quaternion).reshape(
                len(points), 16
            )
            block_embeddings.append(np.column_stack((translation, outer)))
        assembled = np.stack(block_embeddings, axis=1)
        canonical = np.empty_like(assembled)
        for sample in range(len(points)):
            order = sorted(
                range(len(group)),
                key=lambda index: tuple(assembled[sample, index]),
            )
            canonical[sample] = assembled[sample, order]
        flattened = canonical.reshape(len(points), -1)
        columns.extend(flattened[:, index] for index in range(flattened.shape[1]))
    return np.column_stack(columns)


def cluster_exploration_samples(
    values: np.ndarray,
    bounds: Sequence[Sequence[float]],
    energies: Sequence[float],
    *,
    sampler: str,
    objectives: np.ndarray | None = None,
    partition_signatures: np.ndarray | None = None,
    periodic_indices: Sequence[int] = (),
    rotation_blocks: Sequence[Sequence[int]] = (),
    exchangeable_pose_groups: Sequence[Sequence[Sequence[int]]] = (),
    geometric_rms_threshold: float | None = None,
    maximum_representatives: int = 32,
    config: FastClusteringConfig | None = None,
) -> ExplorationClusterAnalysis:
    """Cluster any exploration and retain medoids, Pareto points, and extrema."""

    points = np.asarray(values, dtype=float)
    energy = np.asarray(energies, dtype=float).reshape(-1)
    if len(points) != len(energy) or np.any(~np.isfinite(energy)):
        raise ValueError("exploration energies must match the sample matrix")
    fitness = energy[:, None] if objectives is None else np.asarray(objectives, dtype=float)
    if (
        fitness.ndim != 2
        or fitness.shape[0] != len(points)
        or fitness.shape[1] == 0
        or np.any(~np.isfinite(fitness))
    ):
        raise ValueError("exploration objectives must be a finite sample-by-objective matrix")
    if int(maximum_representatives) < 1:
        raise ValueError("maximum_representatives must be positive")
    descriptor = mixed_coordinate_embedding(
        points,
        bounds,
        periodic_indices=periodic_indices,
        rotation_blocks=rotation_blocks,
        exchangeable_pose_groups=exchangeable_pose_groups,
    )
    clustering = cluster_phase_space(
        descriptor,
        partition_signatures=partition_signatures,
        geometric_rms_threshold=geometric_rms_threshold,
        config=config,
    )
    pareto = _pareto_indices(fitness)
    extremes = np.unique(np.argmin(fitness, axis=0))
    mandatory = list(dict.fromkeys(extremes.tolist()))
    selected = mandatory[: int(maximum_representatives)]
    # The final pose-hybrid pool is selected from the complete admissible
    # energy-window archive.  Pareto members and cluster representatives seed
    # the pool, but restricting all later choices to those two subsets can
    # leave fewer representatives than requested and discard useful
    # low-energy poses that lie inside a populated basin.
    representatives = {
        int(index) for index in clustering.representative_frame_indices
    }
    candidates = np.arange(len(points), dtype=int)
    selected_mask = np.zeros(len(points), dtype=bool)
    selected_mask[selected] = True
    nearest_all = np.full(len(points), np.inf, dtype=float)
    for index in selected:
        nearest_all = np.minimum(
            nearest_all,
            np.linalg.norm(descriptor - descriptor[index], axis=1),
        )
    representative_mask = np.zeros(len(points), dtype=bool)
    representative_mask[list(representatives)] = True
    while len(selected) < int(maximum_representatives):
        remaining = candidates[~selected_mask]
        if not len(remaining):
            break
        if not selected:
            chosen = int(remaining[np.argmin(energy[remaining])])
        else:
            nearest = nearest_all[remaining]
            energy_scale = np.ptp(energy[candidates])
            energy_quality = (
                np.ones(len(remaining))
                if energy_scale <= 1.0e-15
                else 1.0 - (energy[remaining] - np.min(energy[candidates])) / energy_scale
            )
            medoid_bonus = 0.05 * representative_mask[remaining]
            score = (
                0.75 * nearest / max(float(np.max(nearest)), 1.0e-15)
                + 0.20 * energy_quality
                + medoid_bonus
            )
            chosen = int(remaining[np.argmax(score)])
        selected.append(chosen)
        selected_mask[chosen] = True
        nearest_all = np.minimum(
            nearest_all,
            np.linalg.norm(descriptor - descriptor[chosen], axis=1),
        )
    return ExplorationClusterAnalysis(
        sampler=str(sampler).strip().upper(),
        clustering=clustering,
        descriptor_matrix=descriptor,
        pareto_sample_indices=pareto,
        selected_sample_indices=np.asarray(selected, dtype=int),
        objective_extreme_indices=extremes,
    )


def _quaternion_from_rotation_vectors(vectors: np.ndarray) -> np.ndarray:
    angle = np.linalg.norm(vectors, axis=1)
    half = 0.5 * angle
    scale = np.empty_like(angle)
    small = angle <= 1.0e-10
    scale[small] = 0.5 - angle[small] ** 2 / 48.0
    scale[~small] = np.sin(half[~small]) / angle[~small]
    return np.column_stack((np.cos(half), vectors * scale[:, None]))


def _pareto_indices(objectives: np.ndarray) -> np.ndarray:
    """Return deterministic nondominated indices for minimized objectives."""

    values = np.asarray(objectives, dtype=float)
    if values.ndim != 2 or not values.shape[1] or np.any(~np.isfinite(values)):
        raise ValueError("Pareto objectives must be one finite two-dimensional array")
    count, dimensions = values.shape
    if dimensions == 1:
        minimum = np.min(values[:, 0])
        return np.flatnonzero(values[:, 0] == minimum)
    if dimensions == 2:
        order = np.argsort(values[:, 0], kind="stable")
        retained = np.zeros(count, dtype=bool)
        best_previous = np.inf
        start = 0
        while start < count:
            stop = start + 1
            first_value = values[order[start], 0]
            while stop < count and values[order[stop], 0] == first_value:
                stop += 1
            group = order[start:stop]
            group_minimum = np.min(values[group, 1])
            if best_previous > group_minimum:
                retained[group[values[group, 1] == group_minimum]] = True
            best_previous = min(best_previous, float(group_minimum))
            start = stop
        return np.flatnonzero(retained)

    # Higher-dimensional fronts retain the exact dominance definition while
    # bounding temporary memory independently of archive size squared.
    dominated = np.zeros(count, dtype=bool)
    block = max(1, min(count, 2_000_000 // max(1, count * dimensions)))
    for start in range(0, count, block):
        stop = min(count, start + block)
        targets = values[start:stop]
        no_worse = np.all(values[:, None, :] <= targets[None, :, :], axis=2)
        strictly_better = np.any(values[:, None, :] < targets[None, :, :], axis=2)
        dominated[start:stop] = np.any(no_worse & strictly_better, axis=0)
    return np.flatnonzero(~dominated)
