"""Fast structural analysis and clustering for molecular trajectories."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import hashlib
import json
import math
import os
from typing import Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class RigidSolventAnalysisConfig:
    """Site conventions and geometric definitions for trajectory analysis."""

    central_site: int = 0
    donor_hydrogen_sites: tuple[int, ...] = (1, 2)
    target_number_density_angstrom3: float = 0.03326082112628835
    rdf_maximum_angstrom: float = 8.0
    rdf_bin_count: int = 160
    hydrogen_bond_distance_angstrom: float = 2.50
    hydrogen_bond_angle_degree: float = 135.0
    density_shell_count: int = 20
    workers: int = 1

    def __post_init__(self) -> None:
        hydrogens = tuple(int(index) for index in self.donor_hydrogen_sites)
        if (
            int(self.central_site) < 0
            or not hydrogens
            or len(set(hydrogens)) != len(hydrogens)
            or int(self.central_site) in hydrogens
            or any(index < 0 for index in hydrogens)
        ):
            raise ValueError("rigid-solvent site indices are inconsistent")
        positive = (
            self.target_number_density_angstrom3,
            self.rdf_maximum_angstrom,
            self.hydrogen_bond_distance_angstrom,
            self.hydrogen_bond_angle_degree,
        )
        if any(not np.isfinite(value) or value <= 0.0 for value in positive):
            raise ValueError("solvent-analysis distances, density and angle must be positive")
        if int(self.rdf_bin_count) < 10 or int(self.density_shell_count) < 4:
            raise ValueError("solvent-analysis histograms need sufficient bins")
        if int(self.workers) < 1:
            raise ValueError("solvent-analysis workers must be positive")
        object.__setattr__(self, "donor_hydrogen_sites", hydrogens)


@dataclass(frozen=True)
class RigidSolventTrajectoryAnalysis:
    """Numerical observables from a fixed-molecule solvent trajectory."""

    radius_angstrom: np.ndarray
    rdf_central_central: np.ndarray
    rdf_central_hydrogen: np.ndarray
    rdf_hydrogen_hydrogen: np.ndarray
    homothetic_rho: np.ndarray
    central_site_density_angstrom3: np.ndarray
    hydrogen_bonds_per_frame: np.ndarray
    donated_hydrogen_bonds_per_molecule: np.ndarray
    tetrahedral_order: np.ndarray
    total_dipole_debye: np.ndarray
    sample_shape_axis_ratio: np.ndarray
    central_central_first_peak_angstrom: float
    central_central_first_minimum_angstrom: float
    central_central_coordination_number: float
    interior_reference_counts: tuple[int, int, int]


@dataclass(frozen=True)
class SoluteSolventHydrogenBondFingerprints:
    """Per-frame, site-resolved solute--solvent hydrogen-bond counts."""

    feature_labels: tuple[str, ...]
    counts: np.ndarray


@dataclass(frozen=True)
class SoluteSolventHydrogenBondMembership:
    """Identity-resolved solvent participation in solute hydrogen bonds."""

    feature_labels: tuple[str, ...]
    feature_membership: np.ndarray
    molecule_membership: np.ndarray


@dataclass(frozen=True)
class LocalSolventEnvironmentAnalysis:
    """Geometric and H-bond neighborhoods for a molecular solvent."""

    frame_geometric_neighbor_mean: np.ndarray
    frame_hydrogen_bonded_neighbor_mean: np.ndarray
    geometric_neighbor_counts: np.ndarray
    hydrogen_bonded_neighbor_counts: np.ndarray
    reference_molecule_indices: np.ndarray
    reference_shell_indices: tuple[np.ndarray, ...]
    reference_hydrogen_bonded_indices: tuple[np.ndarray, ...]
    reference_signatures: np.ndarray
    reference_descriptors: np.ndarray


def solute_solvent_radial_shell_membership(
    solute_coordinates_angstrom: np.ndarray,
    solvent_frames_angstrom: np.ndarray,
    *,
    maximum_distance_angstrom: float,
    solute_sites: Sequence[int] | None = None,
    solvent_sites: Sequence[int] | None = None,
) -> np.ndarray:
    """Return waters with any selected site inside a solute radial shell.

    This is a purely geometric shell definition, independent of donor,
    acceptor, bond, or angle assignments.  A solvent molecule is selected when
    at least one of its selected sites lies within ``maximum_distance_angstrom``
    of at least one selected solute site.
    """

    from scipy.spatial import cKDTree

    solvent = np.asarray(solvent_frames_angstrom, dtype=float)
    solute = np.asarray(solute_coordinates_angstrom, dtype=float)
    if solvent.ndim != 4 or solvent.shape[-1] != 3 or len(solvent) == 0:
        raise ValueError("solvent trajectory must have shape (nframe,nmolecule,nsite,3)")
    if solute.ndim == 2:
        solute = np.broadcast_to(solute, (len(solvent), *solute.shape))
    selected_solute = (
        tuple(range(solute.shape[1]))
        if solute_sites is None
        else tuple(int(index) for index in solute_sites)
    )
    selected_solvent = (
        tuple(range(solvent.shape[2]))
        if solvent_sites is None
        else tuple(int(index) for index in solvent_sites)
    )
    cutoff = float(maximum_distance_angstrom)
    if (
        solute.ndim != 3
        or solute.shape[0] != len(solvent)
        or not selected_solute
        or not selected_solvent
        or min(selected_solute) < 0
        or max(selected_solute) >= solute.shape[1]
        or min(selected_solvent) < 0
        or max(selected_solvent) >= solvent.shape[2]
        or np.any(~np.isfinite(solute))
        or np.any(~np.isfinite(solvent))
        or not math.isfinite(cutoff)
        or cutoff <= 0.0
    ):
        raise ValueError("solute/solvent shell coordinates, sites or cutoff are invalid")
    membership = np.zeros((len(solvent), solvent.shape[1]), dtype=bool)
    for frame_index, (solute_frame, solvent_frame) in enumerate(zip(solute, solvent)):
        points = solvent_frame[:, selected_solvent, :].reshape(-1, 3)
        distance = cKDTree(solute_frame[list(selected_solute)]).query(
            points,
            k=1,
            workers=1,
        )[0]
        membership[frame_index] = np.any(
            distance.reshape(solvent.shape[1], len(selected_solvent)) <= cutoff,
            axis=1,
        )
    return membership


def analyze_local_solvent_environments(
    frames_angstrom: np.ndarray,
    semiaxes_angstrom: Sequence[float],
    *,
    shell_cutoff_angstrom: float,
    central_site: int = 0,
    hydrogen_sites: Sequence[int] = (1, 2),
    hydrogen_bond_distance_angstrom: float = 2.50,
    hydrogen_bond_angle_degree: float = 135.0,
    descriptor_neighbors: int = 6,
    workers: int = 1,
) -> LocalSolventEnvironmentAnalysis:
    """Analyze complete local shells and direct H-bond partners.

    All molecules whose complete geometric shell fits inside the ellipsoid
    contribute to ensemble means.  One molecule nearest the ellipsoid center
    is retained per frame for clustering.  Its descriptor is invariant to
    translation, rotation, and permutation of equivalent solvent molecules.
    """

    from scipy.spatial import cKDTree

    frames = np.asarray(frames_angstrom, dtype=float)
    axes = np.asarray(semiaxes_angstrom, dtype=float).reshape(3)
    shell_cutoff = float(shell_cutoff_angstrom)
    neighbor_count = int(descriptor_neighbors)
    policy = RigidSolventAnalysisConfig(
        central_site=int(central_site),
        donor_hydrogen_sites=tuple(int(site) for site in hydrogen_sites),
        hydrogen_bond_distance_angstrom=float(hydrogen_bond_distance_angstrom),
        hydrogen_bond_angle_degree=float(hydrogen_bond_angle_degree),
        workers=int(workers),
    )
    frames, axes = _validated_trajectory(frames, axes, policy)
    if (
        not math.isfinite(shell_cutoff)
        or shell_cutoff <= 0.0
        or shell_cutoff >= float(np.min(axes))
        or neighbor_count < 2
    ):
        raise ValueError(
            "local-environment shell must fit inside the ellipsoid and "
            "descriptor size must be at least two"
        )

    pair_descriptor_count = neighbor_count * (neighbor_count - 1) // 2

    def frame_observables(
        frame: np.ndarray,
    ) -> tuple[
        float,
        float,
        np.ndarray,
        np.ndarray,
        int,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        centers = frame[:, policy.central_site, :]
        tree = cKDTree(centers)
        rho = np.linalg.norm(centers / axes, axis=1)
        interior = np.flatnonzero(
            (1.0 - rho) * float(np.min(axes)) >= shell_cutoff
        )
        if not len(interior):
            raise ValueError(
                "no solvent molecule has a complete local shell in this frame"
            )
        neighborhoods = tree.query_ball_point(
            centers[interior],
            shell_cutoff,
            workers=1,
        )
        geometric_counts = np.asarray(
            [len(neighbors) - 1 for neighbors in neighborhoods],
            dtype=int,
        )
        donors, acceptors = hydrogen_bond_pairs(
            frame,
            central_site=policy.central_site,
            hydrogen_sites=policy.donor_hydrogen_sites,
            maximum_hydrogen_acceptor_distance_angstrom=(
                policy.hydrogen_bond_distance_angstrom
            ),
            minimum_donor_angle_degree=policy.hydrogen_bond_angle_degree,
        )
        if len(donors):
            unordered = np.unique(
                np.sort(np.column_stack((donors, acceptors)), axis=1),
                axis=0,
            )
            hydrogen_bonded_counts = np.bincount(
                unordered.ravel(),
                minlength=len(frame),
            )
        else:
            hydrogen_bonded_counts = np.zeros(len(frame), dtype=int)
        reference = int(np.argmin(rho))
        shell = np.asarray(
            [
                index
                for index in tree.query_ball_point(
                    centers[reference],
                    shell_cutoff,
                    workers=1,
                )
                if index != reference
            ],
            dtype=int,
        )
        shell_distance = np.linalg.norm(
            centers[shell] - centers[reference],
            axis=1,
        )
        order = np.argsort(shell_distance)
        shell = shell[order]
        shell_distance = shell_distance[order]
        nearest = shell[:neighbor_count]
        radial = np.full(neighbor_count, shell_cutoff, dtype=float)
        radial[: min(len(shell_distance), neighbor_count)] = shell_distance[
            :neighbor_count
        ]
        pairwise = np.full(pair_descriptor_count, 2.0 * shell_cutoff, dtype=float)
        if len(nearest) > 1:
            local = centers[nearest] - centers[reference]
            values = [
                float(np.linalg.norm(local[left] - local[right]))
                for left in range(len(local))
                for right in range(left + 1, len(local))
            ]
            pairwise[: len(values)] = np.sort(values)
        signature = np.asarray(
            [
                len(shell),
                int(hydrogen_bonded_counts[reference]),
                int(np.sum(donors == reference)),
                int(np.sum(acceptors == reference)),
            ],
            dtype=int,
        )
        hydrogen_bonded = np.unique(
            np.concatenate(
                (
                    acceptors[donors == reference],
                    donors[acceptors == reference],
                )
            )
        )
        return (
            float(np.mean(geometric_counts)),
            float(np.mean(hydrogen_bonded_counts[interior])),
            geometric_counts,
            hydrogen_bonded_counts[interior],
            reference,
            shell,
            hydrogen_bonded,
            np.concatenate((signature.astype(float), radial, pairwise)),
        )

    if policy.workers == 1:
        observed = tuple(map(frame_observables, frames))
    else:
        with ThreadPoolExecutor(max_workers=policy.workers) as executor:
            observed = tuple(executor.map(frame_observables, frames))
    local = np.asarray([value[7] for value in observed])
    return LocalSolventEnvironmentAnalysis(
        frame_geometric_neighbor_mean=np.asarray([value[0] for value in observed]),
        frame_hydrogen_bonded_neighbor_mean=np.asarray(
            [value[1] for value in observed]
        ),
        geometric_neighbor_counts=np.concatenate([value[2] for value in observed]),
        hydrogen_bonded_neighbor_counts=np.concatenate(
            [value[3] for value in observed]
        ),
        reference_molecule_indices=np.asarray(
            [value[4] for value in observed],
            dtype=int,
        ),
        reference_shell_indices=tuple(value[5] for value in observed),
        reference_hydrogen_bonded_indices=tuple(value[6] for value in observed),
        reference_signatures=local[:, :4].astype(int),
        reference_descriptors=local[:, 4:],
    )


@dataclass(frozen=True)
class HydrogenBondClusterAnalysis:
    """Clusters led by H-bond topology and optionally refined by geometry."""

    frame_labels: np.ndarray
    populations: np.ndarray
    population_fractions: np.ndarray
    representative_frame_indices: np.ndarray
    hydrogen_bond_signatures: np.ndarray
    feature_labels: tuple[str, ...]


@dataclass(frozen=True)
class EnsembleClusterAnalysis:
    """Generic phase-space partition returned by CYPHER."""

    frame_labels: np.ndarray
    populations: np.ndarray
    population_fractions: np.ndarray
    representative_frame_indices: np.ndarray
    partition_signatures: np.ndarray
    geometric_rms_threshold: float | None = None


def cluster_quality_diagnostics(
    analysis: EnsembleClusterAnalysis,
    geometric_descriptors: np.ndarray,
) -> dict[str, object]:
    """Return additive, sampler-neutral quality diagnostics for one partition."""

    descriptors = np.asarray(geometric_descriptors, dtype=float)
    labels = np.asarray(analysis.frame_labels, dtype=int).reshape(-1)
    populations = np.asarray(analysis.populations, dtype=int).reshape(-1)
    representatives = np.asarray(
        analysis.representative_frame_indices,
        dtype=int,
    ).reshape(-1)
    if (
        descriptors.ndim != 2
        or not len(descriptors)
        or np.any(~np.isfinite(descriptors))
        or labels.shape != (len(descriptors),)
        or populations.ndim != 1
        or representatives.shape != populations.shape
        or np.any(populations <= 0)
        or np.any(representatives < 0)
        or np.any(representatives >= len(descriptors))
    ):
        raise ValueError("cluster diagnostics inputs are inconsistent")
    cluster_count = len(populations)
    distances: list[float] = []
    partition_pure = True
    signatures = np.asarray(analysis.partition_signatures)
    for cluster_index, representative in enumerate(representatives):
        members = np.flatnonzero(labels == cluster_index)
        if len(members) != populations[cluster_index]:
            raise ValueError("cluster populations do not match frame labels")
        distances.extend(
            np.linalg.norm(descriptors[members] - descriptors[representative], axis=1)
            .astype(float)
            .tolist()
        )
        if signatures.ndim == 2 and len(signatures) == len(labels) and len(members):
            partition_pure &= np.unique(signatures[members], axis=0).shape[0] == 1
    distance_array = np.asarray(distances, dtype=float)
    threshold = analysis.geometric_rms_threshold
    return {
        "schema": "matrix.cypher.cluster_quality.v1",
        "frame_count": int(len(labels)),
        "cluster_count": int(cluster_count),
        "coverage_complete": bool(
            np.array_equal(np.unique(labels), np.arange(cluster_count))
        ),
        "population_min": int(np.min(populations)),
        "population_max": int(np.max(populations)),
        "medoid_distance_mean": float(np.mean(distance_array)),
        "medoid_distance_max": float(np.max(distance_array)),
        "medoid_distance_quantiles": {
            "p50": float(np.quantile(distance_array, 0.50)),
            "p90": float(np.quantile(distance_array, 0.90)),
            "p95": float(np.quantile(distance_array, 0.95)),
        },
        "cutoff_exceedance_fraction": (
            None
            if threshold is None
            else float(np.mean(distance_array > float(threshold) * math.sqrt(descriptors.shape[1])))
        ),
        "partition_pure": bool(partition_pure),
    }


def cluster_bootstrap_diagnostics(
    analysis: EnsembleClusterAnalysis,
    geometric_descriptors: np.ndarray,
    *,
    repeats: int = 200,
    random_seed: int = 871233,
    confidence: float = 0.95,
    weights: np.ndarray | None = None,
) -> dict[str, object]:
    """Estimate uncertainty of populations and medoid distances by frame bootstrap."""

    descriptors = np.asarray(geometric_descriptors, dtype=float)
    labels = np.asarray(analysis.frame_labels, dtype=int).reshape(-1)
    if (
        descriptors.ndim != 2
        or len(descriptors) == 0
        or labels.shape != (len(descriptors),)
        or np.any(~np.isfinite(descriptors))
        or np.any(labels < 0)
    ):
        raise ValueError("bootstrap inputs are inconsistent")
    count = int(repeats)
    if count < 2 or not 0.5 < float(confidence) < 1.0:
        raise ValueError("bootstrap needs at least two repeats and confidence in (0.5,1)")
    if weights is None:
        sampling_probabilities = None
        weight_sum = None
    else:
        values = np.asarray(weights, dtype=float).reshape(-1)
        if (
            values.shape != labels.shape
            or np.any(~np.isfinite(values))
            or np.any(values < 0.0)
            or float(np.sum(values)) <= 0.0
        ):
            raise ValueError("bootstrap weights must be finite, nonnegative and nonempty")
        sampling_probabilities = values / float(np.sum(values))
        weight_sum = float(np.sum(values))
    cluster_count = int(np.max(labels)) + 1
    rng = np.random.default_rng(int(random_seed))
    population_samples = np.empty((count, cluster_count), dtype=float)
    distance_samples = np.empty((count, cluster_count), dtype=float)
    for repeat in range(count):
        sample = rng.choice(
            len(labels), size=len(labels), replace=True, p=sampling_probabilities
        )
        sample_labels = labels[sample]
        population_samples[repeat] = np.bincount(
            sample_labels, minlength=cluster_count
        ) / float(len(labels))
        for cluster in range(cluster_count):
            members = sample[sample_labels == cluster]
            if len(members):
                representative = int(analysis.representative_frame_indices[cluster])
                distance_samples[repeat, cluster] = np.mean(
                    np.linalg.norm(
                        descriptors[members] - descriptors[representative], axis=1
                    )
                )
            else:
                distance_samples[repeat, cluster] = np.nan
    alpha = (1.0 - float(confidence)) / 2.0
    population_interval = np.quantile(
        population_samples, (alpha, 1.0 - alpha), axis=0
    )
    distance_interval = np.nanquantile(
        distance_samples, (alpha, 1.0 - alpha), axis=0
    )
    return {
        "schema": "matrix.cypher.cluster_bootstrap.v1",
        "repeats": count,
        "random_seed": int(random_seed),
        "confidence": float(confidence),
        "weighted": weights is not None,
        "weight_sum": weight_sum,
        "population_mean": np.mean(population_samples, axis=0).tolist(),
        "population_interval": population_interval.tolist(),
        "medoid_distance_mean": np.nanmean(distance_samples, axis=0).tolist(),
        "medoid_distance_interval": distance_interval.tolist(),
    }


def cluster_weighted_populations(
    analysis: EnsembleClusterAnalysis,
    weights: np.ndarray,
) -> dict[str, object]:
    """Return weighted cluster populations alongside raw counts."""

    labels = np.asarray(analysis.frame_labels, dtype=int).reshape(-1)
    values = np.asarray(weights, dtype=float).reshape(-1)
    if (
        len(labels) == 0
        or values.shape != labels.shape
        or np.any(~np.isfinite(values))
        or np.any(values < 0.0)
        or float(np.sum(values)) <= 0.0
    ):
        raise ValueError("cluster weights must be finite, nonnegative and nonempty")
    cluster_count = int(np.max(labels)) + 1
    weighted = np.bincount(labels, weights=values, minlength=cluster_count)
    fractions = weighted / float(np.sum(weighted))
    normalized = values / float(np.sum(values))
    effective_sample_size = 1.0 / float(np.sum(normalized**2))
    return {
        "schema": "matrix.cypher.cluster_weighted_populations.v1",
        "raw_populations": np.bincount(labels, minlength=cluster_count).astype(int).tolist(),
        "weighted_populations": weighted.tolist(),
        "weighted_fractions": fractions.tolist(),
        "weight_sum": float(np.sum(values)),
        "effective_sample_size": effective_sample_size,
    }


def cluster_audit_report(
    analysis: EnsembleClusterAnalysis,
    *,
    labels_before: np.ndarray | None = None,
    labels_after: np.ndarray | None = None,
    provenance: Mapping[str, object] | None = None,
    operations: Sequence[str] = (),
) -> dict[str, object]:
    """Create a reproducible audit record for clustering/post-processing."""

    labels = np.asarray(analysis.frame_labels, dtype=int).reshape(-1)
    before = labels if labels_before is None else np.asarray(labels_before, dtype=int).reshape(-1)
    after = labels if labels_after is None else np.asarray(labels_after, dtype=int).reshape(-1)
    if before.shape != labels.shape or after.shape != labels.shape:
        raise ValueError("audit label vectors must have the analysis frame count")
    before_bytes = np.ascontiguousarray(before).tobytes()
    after_bytes = np.ascontiguousarray(after).tobytes()
    changed = np.flatnonzero(before != after)
    return {
        "schema": "matrix.cypher.cluster_audit.v1",
        "frame_count": int(len(labels)),
        "cluster_count": int(len(analysis.populations)),
        "operations": [str(operation) for operation in operations],
        "labels_before_sha256": hashlib.sha256(before_bytes).hexdigest(),
        "labels_after_sha256": hashlib.sha256(after_bytes).hexdigest(),
        "changed_frame_indices": changed.astype(int).tolist(),
        "changed_frame_count": int(len(changed)),
        "provenance": dict(provenance or {}),
    }


def cluster_boundary_scores(
    analysis: EnsembleClusterAnalysis,
    geometric_descriptors: np.ndarray,
    *,
    neighbors: int = 8,
) -> dict[str, object]:
    """Score boundary and low-density frames without changing cluster labels."""

    from scipy.spatial import cKDTree

    descriptors = np.asarray(geometric_descriptors, dtype=float)
    labels = np.asarray(analysis.frame_labels, dtype=int).reshape(-1)
    representatives = np.asarray(analysis.representative_frame_indices, dtype=int)
    if (
        descriptors.ndim != 2
        or len(descriptors) == 0
        or labels.shape != (len(descriptors),)
        or np.any(~np.isfinite(descriptors))
        or representatives.ndim != 1
        or len(representatives) == 0
        or np.any(representatives < 0)
        or np.any(representatives >= len(descriptors))
    ):
        raise ValueError("boundary diagnostics inputs are inconsistent")
    if int(neighbors) < 1:
        raise ValueError("boundary diagnostics need at least one neighbor")
    centroid_tree = cKDTree(descriptors[representatives])
    query_count = min(2, len(representatives))
    centroid_distances, centroid_indices = centroid_tree.query(
        descriptors, k=query_count
    )
    if query_count == 1:
        centroid_distances = centroid_distances[:, None]
        centroid_indices = centroid_indices[:, None]
    nearest = centroid_distances[:, 0]
    second = centroid_distances[:, 1] if query_count > 1 else np.full(len(labels), np.inf)
    margin = np.divide(
        nearest,
        second,
        out=np.zeros(len(labels), dtype=float),
        where=np.isfinite(second) & (second > 0.0),
    )
    local_count = min(int(neighbors) + 1, len(descriptors))
    local_distances = cKDTree(descriptors).query(descriptors, k=local_count)[0]
    local_radius = local_distances[:, -1] if local_count > 1 else np.zeros(len(labels))
    scale = float(np.quantile(local_radius, 0.95)) if np.any(local_radius > 0.0) else 1.0
    density_outlier = np.clip(local_radius / max(scale, 1.0e-12), 0.0, 1.0)
    boundary = np.clip(margin, 0.0, 1.0)
    combined = np.clip(0.5 * boundary + 0.5 * density_outlier, 0.0, 1.0)
    return {
        "schema": "matrix.cypher.cluster_boundary.v1",
        "boundary_score": combined.tolist(),
        "centroid_margin_score": boundary.tolist(),
        "local_density_outlier_score": density_outlier.tolist(),
        "nearest_centroid_distance": nearest.tolist(),
        "second_centroid_distance": second.tolist(),
        "nearest_cluster": centroid_indices[:, 0].astype(int).tolist(),
        "neighbors": int(neighbors),
    }


def cluster_stability_diagnostics(
    geometric_descriptors: np.ndarray,
    *,
    partition_signatures: np.ndarray | None = None,
    geometric_rms_threshold: float | None = None,
    config: FastClusteringConfig | None = None,
    repeats: int = 4,
    pair_sample_size: int = 4096,
) -> dict[str, object]:
    """Measure seed sensitivity without changing the clustering contract."""

    descriptor = np.asarray(geometric_descriptors, dtype=float)
    if repeats < 2 or pair_sample_size < 1:
        raise ValueError("stability diagnostics need at least two repeats and one pair")
    policy = config or FastClusteringConfig()
    rng = np.random.default_rng(int(policy.random_seed) ^ 0x5EED)
    frame_count = len(descriptor)
    if frame_count < 2:
        pairs = np.empty((0, 2), dtype=int)
    else:
        all_pairs = frame_count * (frame_count - 1) // 2
        count = min(int(pair_sample_size), all_pairs)
        pair_set: set[tuple[int, int]] = set()
        while len(pair_set) < count:
            left, right = rng.integers(0, frame_count, size=2)
            if left != right:
                pair_set.add((min(int(left), int(right)), max(int(left), int(right))))
        pairs = np.asarray(sorted(pair_set), dtype=int)
    analyses = []
    for repeat in range(int(repeats)):
        repeat_policy = replace(policy, random_seed=int(policy.random_seed) + repeat)
        analyses.append(
            cluster_phase_space(
                descriptor,
                partition_signatures=partition_signatures,
                geometric_rms_threshold=geometric_rms_threshold,
                config=repeat_policy,
            )
        )
    reference_labels = analyses[0].frame_labels
    agreements = []
    for analysis in analyses[1:]:
        if len(pairs):
            reference_co = reference_labels[pairs[:, 0]] == reference_labels[pairs[:, 1]]
            current_co = analysis.frame_labels[pairs[:, 0]] == analysis.frame_labels[pairs[:, 1]]
            agreements.append(float(np.mean(reference_co == current_co)))
        else:
            agreements.append(1.0)
    cluster_counts = np.asarray([len(analysis.populations) for analysis in analyses], dtype=int)
    return {
        "schema": "matrix.cypher.cluster_stability.v1",
        "repeats": int(repeats),
        "pair_sample_size": int(len(pairs)),
        "cluster_count_mean": float(np.mean(cluster_counts)),
        "cluster_count_std": float(np.std(cluster_counts)),
        "co_membership_agreement_mean": float(np.mean(agreements)),
        "co_membership_agreement_min": float(np.min(agreements)),
        "random_seeds": [int(policy.random_seed) + repeat for repeat in range(int(repeats))],
    }


def cluster_transition_diagnostics(
    analysis_or_labels: EnsembleClusterAnalysis | np.ndarray,
    *,
    lag: int = 1,
    pseudocount: float = 0.0,
    reversible: bool = False,
    time_step: float = 1.0,
) -> dict[str, object]:
    """Return Markov-style transition diagnostics for an existing partition."""

    if isinstance(analysis_or_labels, EnsembleClusterAnalysis):
        labels = np.asarray(analysis_or_labels.frame_labels, dtype=int).reshape(-1)
    else:
        labels = np.asarray(analysis_or_labels, dtype=int).reshape(-1)
    if len(labels) == 0 or np.any(labels < 0):
        raise ValueError("cluster labels must be a nonempty nonnegative vector")
    lag_value = int(lag)
    if lag_value < 1 or lag_value >= len(labels):
        raise ValueError("transition lag must be smaller than the label count")
    if not math.isfinite(float(pseudocount)) or float(pseudocount) < 0.0:
        raise ValueError("transition pseudocount must be finite and nonnegative")
    if not math.isfinite(float(time_step)) or float(time_step) <= 0.0:
        raise ValueError("transition time step must be finite and positive")
    cluster_count = int(np.max(labels)) + 1
    counts = np.zeros((cluster_count, cluster_count), dtype=float)
    np.add.at(counts, (labels[:-lag_value], labels[lag_value:]), 1.0)
    if pseudocount:
        counts += float(pseudocount)
    raw_counts = counts.copy()
    if reversible:
        counts = 0.5 * (counts + counts.T)
    row_totals = counts.sum(axis=1)
    probabilities = np.divide(
        counts,
        row_totals[:, None],
        out=np.zeros_like(counts),
        where=row_totals[:, None] > 0.0,
    )
    missing_rows = np.flatnonzero(row_totals == 0.0)
    probabilities[missing_rows, missing_rows] = 1.0
    occupancy = np.bincount(labels, minlength=cluster_count).astype(float)
    occupancy /= float(len(labels))
    self_transition = np.diag(probabilities).copy()
    dwell = np.divide(
        1.0,
        1.0 - self_transition,
        out=np.full(cluster_count, np.inf),
        where=self_transition < 1.0,
    )
    stationary = occupancy.copy()
    stationary_converged = False
    for _ in range(256):
        updated = stationary @ probabilities
        if np.max(np.abs(updated - stationary)) < 1.0e-12:
            stationary = updated
            stationary_converged = True
            break
        stationary = updated
    adjacency = [
        [int(target) for target in np.flatnonzero(raw_counts[source] > 0.0)]
        for source in range(cluster_count)
    ]
    reverse = [[] for _ in range(cluster_count)]
    for source, targets in enumerate(adjacency):
        for target in targets:
            reverse[target].append(source)
    visited: set[int] = set()
    finish_order: list[int] = []

    def visit_forward(node: int) -> None:
        visited.add(node)
        for target in adjacency[node]:
            if target not in visited:
                visit_forward(target)
        finish_order.append(node)

    for node in range(cluster_count):
        if node not in visited:
            visit_forward(node)
    visited.clear()
    components: list[list[int]] = []

    def visit_reverse(node: int, component: list[int]) -> None:
        visited.add(node)
        component.append(node)
        for source in reverse[node]:
            if source not in visited:
                visit_reverse(source, component)

    for node in reversed(finish_order):
        if node not in visited:
            component: list[int] = []
            visit_reverse(node, component)
            components.append(sorted(component))
    components.sort(key=lambda component: component[0])
    eigenvalues = np.linalg.eigvals(probabilities).real
    nontrivial = np.sort(np.abs(eigenvalues))[::-1][1:]
    implied_times = [
        float(-float(lag_value) * float(time_step) / math.log(value))
        for value in nontrivial
        if 0.0 < value < 1.0
    ]
    return {
        "schema": "matrix.cypher.cluster_transitions.v1",
        "lag": lag_value,
        "cluster_count": cluster_count,
        "transition_counts": raw_counts.astype(int).tolist(),
        "effective_transition_counts": counts.tolist(),
        "transition_probabilities": probabilities.tolist(),
        "occupancy": occupancy.tolist(),
        "stationary_distribution": stationary.tolist(),
        "self_transition_probability": self_transition.tolist(),
        "mean_dwell_steps": dwell.tolist(),
        "observed_transition_count": int(len(labels) - lag_value),
        "reversible": bool(reversible),
        "time_step": float(time_step),
        "implied_times": implied_times,
        "communicating_classes": components,
        "ergodic": len(components) == 1,
        "stationary_converged": stationary_converged,
    }


def cluster_replica_convergence(
    analysis: EnsembleClusterAnalysis,
    source_indices: Sequence[object],
) -> dict[str, object]:
    """Compare cluster populations across independent trajectories or blocks."""

    labels = np.asarray(analysis.frame_labels, dtype=int).reshape(-1)
    sources = np.asarray(source_indices, dtype=object).reshape(-1)
    if len(labels) == 0 or len(sources) != len(labels):
        raise ValueError("source indices must have one entry per clustered frame")
    if np.any(labels < 0):
        raise ValueError("cluster labels must be nonnegative")
    cluster_count = int(np.max(labels)) + 1
    source_values = list(dict.fromkeys(sources.tolist()))
    populations = np.zeros((len(source_values), cluster_count), dtype=float)
    for source_index, source in enumerate(source_values):
        members = np.flatnonzero(sources == source)
        if len(members):
            populations[source_index] = np.bincount(
                labels[members], minlength=cluster_count
            ) / float(len(members))
    divergences: list[float] = []
    for left in range(len(source_values)):
        for right in range(left + 1, len(source_values)):
            midpoint = 0.5 * (populations[left] + populations[right])
            left_nonzero = populations[left] > 0.0
            right_nonzero = populations[right] > 0.0
            left_term = np.sum(
                populations[left, left_nonzero]
                * np.log2(populations[left, left_nonzero] / midpoint[left_nonzero])
            )
            right_term = np.sum(
                populations[right, right_nonzero]
                * np.log2(populations[right, right_nonzero] / midpoint[right_nonzero])
            )
            divergences.append(float(0.5 * (left_term + right_term)))
    return {
        "schema": "matrix.cypher.cluster_replica_convergence.v1",
        "source_labels": source_values,
        "cluster_count": cluster_count,
        "frame_counts": [int(np.count_nonzero(sources == source)) for source in source_values],
        "population_fractions": populations.tolist(),
        "missing_clusters": [
            [int(cluster) for cluster in np.flatnonzero(row == 0.0)]
            for row in populations
        ],
        "pairwise_js_divergence_mean": (
            None if not divergences else float(np.mean(divergences))
        ),
        "pairwise_js_divergence_max": (
            None if not divergences else float(np.max(divergences))
        ),
    }


def smooth_cluster_labels(
    labels: np.ndarray,
    *,
    minimum_run_length: int = 3,
    passes: int = 1,
) -> np.ndarray:
    """Remove isolated temporal label flicker with a bounded run-length pass."""

    result = np.asarray(labels, dtype=int).reshape(-1).copy()
    minimum = int(minimum_run_length)
    pass_count = int(passes)
    if len(result) == 0 or np.any(result < 0):
        raise ValueError("temporal labels must be a nonempty nonnegative vector")
    if minimum < 2 or pass_count < 1:
        raise ValueError("temporal smoothing needs a run length >= 2 and one pass")
    for _ in range(pass_count):
        starts = np.r_[0, 1 + np.flatnonzero(result[1:] != result[:-1])]
        ends = np.r_[starts[1:], len(result)]
        for start, end in zip(starts, ends, strict=True):
            if end - start >= minimum:
                continue
            previous = result[start - 1] if start > 0 else None
            following = result[end] if end < len(result) else None
            if previous is None and following is None:
                continue
            if previous is None:
                replacement = following
            elif following is None:
                replacement = previous
            else:
                previous_run = 0
                index = start - 1
                while index >= 0 and result[index] == previous:
                    previous_run += 1
                    index -= 1
                following_run = 0
                index = end
                while index < len(result) and result[index] == following:
                    following_run += 1
                    index += 1
                replacement = previous if previous_run >= following_run else following
            result[start:end] = int(replacement)
    return result


def smooth_cluster_labels_audited(
    labels: np.ndarray,
    *,
    minimum_run_length: int = 3,
    passes: int = 1,
) -> dict[str, object]:
    """Apply temporal smoothing and return an explicit frame-level audit."""

    original = np.asarray(labels, dtype=int).reshape(-1)
    smoothed = smooth_cluster_labels(
        original,
        minimum_run_length=minimum_run_length,
        passes=passes,
    )
    changed = np.flatnonzero(original != smoothed)
    return {
        "schema": "matrix.cypher.temporal_smoothing_audit.v1",
        "labels": smoothed.tolist(),
        "changed_frame_indices": changed.astype(int).tolist(),
        "changed_frame_count": int(len(changed)),
        "minimum_run_length": int(minimum_run_length),
        "passes": int(passes),
    }


def cluster_feature_importance(
    geometric_descriptors: np.ndarray,
    labels: np.ndarray,
    *,
    feature_labels: Sequence[str] | None = None,
) -> dict[str, object]:
    """Rank descriptors by between-cluster variance (eta-squared)."""

    descriptors = np.asarray(geometric_descriptors, dtype=float)
    cluster_labels = np.asarray(labels, dtype=int).reshape(-1)
    if (
        descriptors.ndim != 2
        or len(descriptors) == 0
        or descriptors.shape[1] == 0
        or cluster_labels.shape != (len(descriptors),)
        or np.any(~np.isfinite(descriptors))
        or np.any(cluster_labels < 0)
    ):
        raise ValueError("feature importance inputs are inconsistent")
    names = (
        tuple(f"feature_{index}" for index in range(descriptors.shape[1]))
        if feature_labels is None
        else tuple(str(label) for label in feature_labels)
    )
    if len(names) != descriptors.shape[1]:
        raise ValueError("feature labels must match descriptor columns")
    cluster_count = int(np.max(cluster_labels)) + 1
    grand_mean = np.mean(descriptors, axis=0)
    total_ss = np.sum((descriptors - grand_mean) ** 2, axis=0)
    between_ss = np.zeros(descriptors.shape[1], dtype=float)
    populations = np.bincount(cluster_labels, minlength=cluster_count)
    for cluster, population in enumerate(populations):
        if population:
            mean = np.mean(descriptors[cluster_labels == cluster], axis=0)
            between_ss += float(population) * (mean - grand_mean) ** 2
    eta_squared = np.divide(
        between_ss,
        total_ss,
        out=np.zeros_like(between_ss),
        where=total_ss > 0.0,
    )
    ranking = np.argsort(-eta_squared, kind="stable")
    return {
        "schema": "matrix.cypher.cluster_feature_importance.v1",
        "feature_labels": list(names),
        "eta_squared": eta_squared.tolist(),
        "between_sum_squares": between_ss.tolist(),
        "within_sum_squares": np.maximum(total_ss - between_ss, 0.0).tolist(),
        "total_sum_squares": total_ss.tolist(),
        "ranking": [int(index) for index in ranking],
        "ranked_feature_labels": [names[index] for index in ranking],
        "cluster_count": cluster_count,
    }


def cluster_feature_importance_bootstrap(
    geometric_descriptors: np.ndarray,
    labels: np.ndarray,
    *,
    feature_labels: Sequence[str] | None = None,
    repeats: int = 200,
    random_seed: int = 871233,
    confidence: float = 0.95,
) -> dict[str, object]:
    """Bootstrap eta-squared feature importance and ranking stability."""

    descriptors = np.asarray(geometric_descriptors, dtype=float)
    cluster_labels = np.asarray(labels, dtype=int).reshape(-1)
    if descriptors.ndim != 2 or len(descriptors) == 0 or cluster_labels.shape != (len(descriptors),):
        raise ValueError("feature bootstrap inputs are inconsistent")
    count = int(repeats)
    if count < 2 or not 0.5 < float(confidence) < 1.0:
        raise ValueError("feature bootstrap needs valid repeats and confidence")
    names = (
        tuple(f"feature_{index}" for index in range(descriptors.shape[1]))
        if feature_labels is None
        else tuple(str(label) for label in feature_labels)
    )
    if len(names) != descriptors.shape[1] or np.any(~np.isfinite(descriptors)) or np.any(cluster_labels < 0):
        raise ValueError("feature bootstrap descriptors or labels are invalid")
    rng = np.random.default_rng(int(random_seed))
    eta_samples = np.empty((count, descriptors.shape[1]), dtype=float)
    rank_samples = np.empty((count, descriptors.shape[1]), dtype=int)
    for repeat in range(count):
        sample = rng.integers(0, len(cluster_labels), size=len(cluster_labels))
        result = cluster_feature_importance(
            descriptors[sample], cluster_labels[sample], feature_labels=names
        )
        eta = np.asarray(result["eta_squared"], dtype=float)
        eta_samples[repeat] = eta
        rank_samples[repeat] = np.argsort(-eta, kind="stable")
    alpha = (1.0 - float(confidence)) / 2.0
    interval = np.quantile(eta_samples, (alpha, 1.0 - alpha), axis=0)
    reference_order = np.argsort(-np.mean(eta_samples, axis=0), kind="stable")
    rank_position = np.empty_like(rank_samples)
    for repeat in range(count):
        rank_position[repeat, rank_samples[repeat]] = np.arange(descriptors.shape[1])
    reference_position = np.empty_like(reference_order)
    reference_position[reference_order] = np.arange(descriptors.shape[1])
    rank_stability = np.mean(
        rank_position == reference_position[None, :], axis=0
    )
    return {
        "schema": "matrix.cypher.cluster_feature_importance_bootstrap.v1",
        "feature_labels": list(names),
        "repeats": count,
        "random_seed": int(random_seed),
        "confidence": float(confidence),
        "eta_squared_mean": np.mean(eta_samples, axis=0).tolist(),
        "eta_squared_interval": interval.tolist(),
        "ranked_feature_labels": [names[index] for index in reference_order],
        "rank_stability": rank_stability.tolist(),
    }


def estimate_phase_space_threshold(
    geometric_descriptors: np.ndarray,
    *,
    config: FastClusteringConfig | None = None,
) -> dict[str, object]:
    """Describe the deterministic adaptive threshold used by phase-space clustering."""

    from scipy.spatial import cKDTree

    policy = config or FastClusteringConfig()
    descriptor = np.asarray(geometric_descriptors, dtype=float)
    if (
        descriptor.ndim != 2
        or len(descriptor) == 0
        or descriptor.shape[1] == 0
        or np.any(~np.isfinite(descriptor))
    ):
        raise ValueError("phase-space descriptors must be a finite nonempty matrix")
    rng = np.random.default_rng(int(policy.random_seed))
    sample_size = min(len(descriptor), max(8, int(policy.subset_size)))
    sample = descriptor[
        np.sort(rng.choice(len(descriptor), size=sample_size, replace=False))
    ]
    if len(sample) == 1:
        median = 0.0
        mad = 0.0
        threshold = 1.0e-8
    else:
        nearest = cKDTree(sample).query(
            sample,
            k=2,
            workers=int(policy.workers),
        )[0][:, 1]
        median = float(np.median(nearest))
        mad = float(np.median(np.abs(nearest - median)))
        threshold = max(
            (median + 2.5 * 1.4826 * mad) / math.sqrt(descriptor.shape[1]),
            1.0e-8,
        )
    return {
        "schema": "matrix.cypher.phase_space_threshold.v1",
        "method": "sampled-nearest-neighbor-median-mad",
        "seed": int(policy.random_seed),
        "sample_size": int(sample_size),
        "descriptor_dimension": int(descriptor.shape[1]),
        "nearest_median": median,
        "nearest_mad": mad,
        "threshold": float(threshold),
    }


def cluster_provenance(
    geometric_descriptors: np.ndarray,
    *,
    partition_signatures: np.ndarray | None = None,
    geometric_rms_threshold: float | None = None,
    config: FastClusteringConfig | None = None,
) -> dict[str, object]:
    """Return a deterministic input/configuration fingerprint for clustering."""

    descriptor = np.ascontiguousarray(np.asarray(geometric_descriptors, dtype=float))
    partitions = (
        np.empty((len(descriptor), 0), dtype=np.int8)
        if partition_signatures is None
        else np.ascontiguousarray(np.asarray(partition_signatures))
    )
    policy = config or FastClusteringConfig()
    digest = hashlib.sha256()
    digest.update(descriptor.dtype.str.encode())
    digest.update(str(descriptor.shape).encode())
    digest.update(descriptor.tobytes())
    digest.update(partitions.dtype.str.encode())
    digest.update(str(partitions.shape).encode())
    digest.update(partitions.tobytes())
    digest.update(
        json.dumps(
            {
                "geometric_rms_threshold": geometric_rms_threshold,
                "subset_size": int(policy.subset_size),
                "maximum_iterations": int(policy.maximum_iterations),
                "random_seed": int(policy.random_seed),
                "merge_rms_threshold": policy.merge_rms_threshold,
                "use_intra_cluster_rms_cutoff": bool(policy.use_intra_cluster_rms_cutoff),
                "intra_cluster_rms_quantile": float(policy.intra_cluster_rms_quantile),
                "intra_cluster_rms_scale": float(policy.intra_cluster_rms_scale),
                "recheck_seed_members": bool(policy.recheck_seed_members),
                "merge_by_average_rmsd": bool(policy.merge_by_average_rmsd),
                "final_unassigned_pass": bool(policy.final_unassigned_pass),
                "workers": int(policy.workers),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    )
    return {
        "schema": "matrix.cypher.cluster_provenance.v1",
        "algorithm": "subset-expand-merge",
        "input_sha256": digest.hexdigest(),
        "random_seed": int(policy.random_seed),
        "workers": int(policy.workers),
        "geometric_rms_threshold": geometric_rms_threshold,
    }


@dataclass(frozen=True)
class FastClusteringConfig:
    """Subset/expand/merge controls for ACW-inspired trajectory clustering."""

    subset_size: int = 512
    maximum_iterations: int = 12
    random_seed: int = 871233
    merge_rms_threshold: float | None = None
    workers: int = 1
    use_intra_cluster_rms_cutoff: bool = False
    intra_cluster_rms_quantile: float = 0.90
    intra_cluster_rms_scale: float = 1.0
    recheck_seed_members: bool = False
    merge_by_average_rmsd: bool = False
    final_unassigned_pass: bool = False

    def __post_init__(self) -> None:
        if int(self.subset_size) < 8 or int(self.maximum_iterations) < 1:
            raise ValueError("fast clustering needs a useful subset and iteration count")
        if int(self.workers) < 1:
            raise ValueError("fast clustering workers must be positive")
        if self.merge_rms_threshold is not None and (
            not math.isfinite(float(self.merge_rms_threshold))
            or float(self.merge_rms_threshold) <= 0.0
        ):
            raise ValueError("cluster-merge RMS threshold must be finite and positive")
        if not 0.5 <= float(self.intra_cluster_rms_quantile) < 1.0:
            raise ValueError("intra-cluster RMS quantile must be in [0.5, 1)")
        if not math.isfinite(float(self.intra_cluster_rms_scale)) or float(self.intra_cluster_rms_scale) <= 0.0:
            raise ValueError("intra-cluster RMS scale must be finite and positive")


@dataclass
class StreamingClusterAccumulator:
    """Incremental phase-space clustering for chunked trajectory ingestion."""

    geometric_rms_threshold: float

    def __post_init__(self) -> None:
        threshold = float(self.geometric_rms_threshold)
        if not math.isfinite(threshold) or threshold <= 0.0:
            raise ValueError("streaming RMS threshold must be finite and positive")
        self.geometric_rms_threshold = threshold
        self._dimension: int | None = None
        self._centers: list[np.ndarray] = []
        self._counts: list[int] = []
        self._representatives: list[int] = []
        self._representative_points: list[np.ndarray] = []
        self._representative_distances: list[float] = []
        self._signatures: list[tuple[object, ...]] = []
        self._labels: list[int] = []
        self._frame_count = 0

    def update(
        self,
        geometric_descriptors: np.ndarray,
        *,
        partition_signatures: np.ndarray | None = None,
    ) -> None:
        """Consume one descriptor chunk and update the online partition."""

        descriptors = np.asarray(geometric_descriptors, dtype=float)
        if descriptors.ndim != 2 or len(descriptors) == 0 or np.any(~np.isfinite(descriptors)):
            raise ValueError("streaming descriptors must be a finite nonempty matrix")
        if self._dimension is None:
            self._dimension = descriptors.shape[1]
        if descriptors.shape[1] != self._dimension:
            raise ValueError("streaming descriptor dimensions must remain constant")
        if partition_signatures is None:
            signatures = np.zeros((len(descriptors), 0), dtype=int)
        else:
            signatures = np.asarray(partition_signatures)
            if signatures.ndim == 1:
                signatures = signatures[:, None]
            if signatures.ndim != 2 or len(signatures) != len(descriptors):
                raise ValueError("streaming signatures must match the chunk length")
        cutoff = self.geometric_rms_threshold * math.sqrt(self._dimension)
        for row, descriptor in enumerate(descriptors):
            signature = tuple(signatures[row].tolist())
            candidates = [
                index for index, value in enumerate(self._signatures) if value == signature
            ]
            if candidates:
                distances = np.asarray(
                    [np.linalg.norm(descriptor - self._centers[index]) for index in candidates]
                )
                local = int(np.argmin(distances))
                cluster = candidates[local] if distances[local] <= cutoff else None
            else:
                cluster = None
            if cluster is None:
                cluster = len(self._centers)
                self._centers.append(descriptor.copy())
                self._counts.append(0)
                self._representatives.append(self._frame_count + row)
                self._representative_points.append(descriptor.copy())
                self._representative_distances.append(float("inf"))
                self._signatures.append(signature)
            count = self._counts[cluster]
            self._centers[cluster] = (
                self._centers[cluster] * count + descriptor
            ) / float(count + 1)
            self._counts[cluster] = count + 1
            distance = float(np.linalg.norm(descriptor - self._centers[cluster]))
            if distance < self._representative_distances[cluster]:
                self._representatives[cluster] = self._frame_count + row
                self._representative_points[cluster] = descriptor.copy()
                self._representative_distances[cluster] = distance
            self._labels.append(cluster)
        self._frame_count += len(descriptors)

    def _coalesce(self) -> None:
        """Merge compatible microclusters in a canonical center order."""

        if not self._centers:
            return
        cutoff = self.geometric_rms_threshold * math.sqrt(float(self._dimension))
        order = sorted(
            range(len(self._centers)),
            key=lambda index: (
                tuple(repr(value) for value in self._signatures[index]),
                tuple(self._centers[index].tolist()),
            ),
        )
        parent = list(range(len(self._centers)))

        def root(index: int) -> int:
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        for position, left in enumerate(order):
            for right in order[position + 1 :]:
                if self._signatures[left] != self._signatures[right]:
                    continue
                if np.linalg.norm(self._centers[left] - self._centers[right]) <= cutoff:
                    left_root, right_root = root(left), root(right)
                    if left_root != right_root:
                        parent[right_root] = left_root
        groups: dict[int, list[int]] = {}
        for index in range(len(self._centers)):
            groups.setdefault(root(index), []).append(index)
        if len(groups) == len(self._centers):
            return
        old_to_new: dict[int, int] = {}
        new_centers: list[np.ndarray] = []
        new_counts: list[int] = []
        new_representatives: list[int] = []
        new_points: list[np.ndarray] = []
        new_signatures: list[tuple[object, ...]] = []
        for new_index, members in enumerate(sorted(groups.values(), key=lambda values: min(values))):
            total = sum(self._counts[index] for index in members)
            center = sum(
                (self._centers[index] * self._counts[index] for index in members),
                start=np.zeros_like(self._centers[members[0]]),
            ) / float(total)
            representative_member = min(
                members,
                key=lambda index: np.linalg.norm(self._representative_points[index] - center),
            )
            new_centers.append(center)
            new_counts.append(total)
            new_representatives.append(self._representatives[representative_member])
            new_points.append(self._representative_points[representative_member].copy())
            new_signatures.append(self._signatures[members[0]])
            for member in members:
                old_to_new[member] = new_index
        self._labels = [old_to_new[label] for label in self._labels]
        self._centers = new_centers
        self._counts = new_counts
        self._representatives = new_representatives
        self._representative_points = new_points
        self._representative_distances = [
            float(np.linalg.norm(point - center))
            for point, center in zip(new_points, new_centers, strict=True)
        ]
        self._signatures = new_signatures

    def merge(self, other: "StreamingClusterAccumulator") -> None:
        """Merge another accumulator before finalization."""

        if not isinstance(other, StreamingClusterAccumulator):
            raise TypeError("streaming merge expects another accumulator")
        if other._dimension is None:
            return
        if self._dimension is None:
            self._dimension = other._dimension
        if self._dimension != other._dimension or not np.isclose(
            self.geometric_rms_threshold, other.geometric_rms_threshold
        ):
            raise ValueError("streaming accumulators have incompatible contracts")
        frame_offset = self._frame_count
        cluster_offset = len(self._centers)
        self._centers.extend(center.copy() for center in other._centers)
        self._counts.extend(other._counts)
        self._representatives.extend(index + frame_offset for index in other._representatives)
        self._representative_points.extend(point.copy() for point in other._representative_points)
        self._representative_distances.extend(other._representative_distances)
        self._signatures.extend(other._signatures)
        self._labels.extend(label + cluster_offset for label in other._labels)
        self._frame_count += other._frame_count
        self._coalesce()

    def finalize(self) -> EnsembleClusterAnalysis:
        """Return a stable CYPHER partition for all consumed chunks."""

        if self._frame_count == 0 or not self._centers:
            raise ValueError("cannot finalize an empty streaming accumulator")
        order = sorted(range(len(self._centers)), key=lambda index: (-self._counts[index], index))
        remap = {old: new for new, old in enumerate(order)}
        labels = np.asarray([remap[label] for label in self._labels], dtype=int)
        populations = np.asarray([self._counts[index] for index in order], dtype=int)
        representatives = np.asarray([self._representatives[index] for index in order], dtype=int)
        signatures = np.asarray([self._signatures[index] for index in order])
        return EnsembleClusterAnalysis(
            frame_labels=labels,
            populations=populations,
            population_fractions=populations / float(self._frame_count),
            representative_frame_indices=representatives,
            partition_signatures=signatures,
            geometric_rms_threshold=self.geometric_rms_threshold,
        )


def _weighted_intra_cluster_cutoff(
    descriptor: np.ndarray,
    groups: Sequence[Sequence[int]],
    base_cutoff: float,
    *,
    quantile: float,
    scale: float,
) -> float:
    """Return a robust, population-weighted intra-cluster distance cutoff."""

    observations: list[float] = []
    weights: list[int] = []
    for group in groups:
        members = np.asarray(group, dtype=int)
        if len(members) < 2:
            continue
        center = np.mean(descriptor[members], axis=0)
        distances = np.linalg.norm(descriptor[members] - center, axis=1)
        observations.extend(distances.astype(float).tolist())
        weights.extend([len(members)] * len(distances))
    if not observations:
        return float(base_cutoff)
    values = np.asarray(observations)
    weighted_order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(np.asarray(weights)[weighted_order])
    target = float(quantile) * float(cumulative[-1])
    selected = int(weighted_order[np.searchsorted(cumulative, target, side="left")])
    return max(float(base_cutoff), float(values[selected]) * float(scale))


def _recheck_seed_groups(
    descriptor: np.ndarray,
    groups: Sequence[Sequence[int]],
    cutoff: float,
) -> list[list[int]]:
    """Keep only seed members that satisfy their own provisional centroid."""

    checked: list[list[int]] = []
    for group in groups:
        members = np.asarray(group, dtype=int)
        center = np.mean(descriptor[members], axis=0)
        distances = np.linalg.norm(descriptor[members] - center, axis=1)
        accepted = members[distances <= float(cutoff)]
        if len(accepted) == 0:
            accepted = members[np.asarray([int(np.argmin(distances))])]
        checked.append(accepted.astype(int).tolist())
    return checked


def _average_intercluster_rmsd(
    descriptor: np.ndarray,
    left: Sequence[int],
    right: Sequence[int],
) -> float:
    """Return the mean pairwise descriptor distance between two groups."""

    left_points = descriptor[np.asarray(left, dtype=int)]
    right_points = descriptor[np.asarray(right, dtype=int)]
    return float(
        np.linalg.norm(left_points[:, None, :] - right_points[None, :, :], axis=2).mean()
    )


def estimate_intra_cluster_rms_cutoff(
    geometric_descriptors: np.ndarray,
    groups: Sequence[Sequence[int]],
    *,
    base_cutoff: float,
    quantile: float = 0.90,
    scale: float = 1.0,
) -> dict[str, object]:
    """Estimate a weighted RMSD cutoff from provisional cluster interiors."""

    descriptor = np.asarray(geometric_descriptors, dtype=float)
    if descriptor.ndim != 2 or len(descriptor) == 0 or np.any(~np.isfinite(descriptor)):
        raise ValueError("phase-space descriptors must be a finite nonempty matrix")
    if not math.isfinite(float(base_cutoff)) or float(base_cutoff) <= 0.0:
        raise ValueError("base cutoff must be finite and positive")
    cutoff = _weighted_intra_cluster_cutoff(
        descriptor, groups, base_cutoff, quantile=quantile, scale=scale
    )
    return {
        "schema": "matrix.cypher.intra_cluster_cutoff.v1",
        "method": "population-weighted-centroid-rms-quantile",
        "base_cutoff": float(base_cutoff),
        "quantile": float(quantile),
        "scale": float(scale),
        "cutoff": float(cutoff),
        "cluster_count": int(len(groups)),
    }


def _seed_groups_from_subset(
    descriptor: np.ndarray,
    subset: np.ndarray,
    cutoff: float,
) -> tuple[list[int], list[list[int]]]:
    """Build leader groups using one bounded, vectorized subset distance pass."""

    points = descriptor[subset]
    pairwise = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
    leaders: list[int] = []
    groups: list[list[int]] = []
    for local_index, frame_index in enumerate(subset):
        if not leaders:
            leaders.append(int(frame_index))
            groups.append([int(frame_index)])
            continue
        leader_positions = [int(np.flatnonzero(subset == leader)[0]) for leader in leaders]
        distance = pairwise[local_index, leader_positions]
        nearest = int(np.argmin(distance))
        if distance[nearest] <= cutoff:
            groups[nearest].append(int(frame_index))
        else:
            leaders.append(int(frame_index))
            groups.append([int(frame_index)])
    return leaders, groups


def _validated_trajectory(
    frames_angstrom: np.ndarray,
    semiaxes_angstrom: Sequence[float],
    config: RigidSolventAnalysisConfig,
) -> tuple[np.ndarray, np.ndarray]:
    frames = np.asarray(frames_angstrom, dtype=float)
    axes = np.asarray(semiaxes_angstrom, dtype=float).reshape(3)
    maximum_site = max(config.central_site, *config.donor_hydrogen_sites)
    if (
        frames.ndim != 4
        or frames.shape[-1] != 3
        or frames.shape[2] <= maximum_site
        or frames.shape[0] == 0
        or frames.shape[1] < 5
        or np.any(~np.isfinite(frames))
        or np.any(~np.isfinite(axes))
        or np.any(axes <= 0.0)
    ):
        raise ValueError(
            "trajectory must have shape (nframe, nmolecule, nsite, 3) "
            "inside finite positive semiaxes"
        )
    return frames, axes


def _interior_indices(points: np.ndarray, axes: np.ndarray, radius: float) -> np.ndarray:
    rho = np.linalg.norm(points / axes, axis=1)
    clearance = (1.0 - rho) * float(np.min(axes))
    return np.flatnonzero(clearance >= radius)


def _site_cloud(
    frame: np.ndarray, site_indices: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray]:
    molecule_count = frame.shape[0] if frame.ndim else 0
    points = np.concatenate(tuple(frame[:, index, :] for index in site_indices), axis=0)
    molecule = np.tile(np.arange(molecule_count), len(site_indices))
    return points, molecule


def radial_distribution(
    frames_angstrom: np.ndarray,
    semiaxes_angstrom: Sequence[float],
    source_sites: Sequence[int],
    target_sites: Sequence[int],
    *,
    target_site_number_density_angstrom3: float,
    maximum_radius_angstrom: float = 8.0,
    bin_count: int = 160,
    workers: int = 1,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return an edge-free RDF using only references with a full radial ball."""

    frames = np.asarray(frames_angstrom, dtype=float)
    axes = np.asarray(semiaxes_angstrom, dtype=float).reshape(3)
    source_tuple = tuple(int(index) for index in source_sites)
    target_tuple = tuple(int(index) for index in target_sites)
    bins = np.linspace(0.0, float(maximum_radius_angstrom), int(bin_count) + 1)
    from scipy.spatial import cKDTree

    all_sites = (*source_tuple, *target_tuple)
    if (
        frames.ndim != 4
        or frames.shape[-1] != 3
        or len(frames) == 0
        or frames.shape[1] == 0
        or not all_sites
        or min(all_sites) < 0
        or max(all_sites) >= frames.shape[2]
        or np.any(~np.isfinite(frames))
        or np.any(~np.isfinite(axes))
        or np.any(axes <= 0.0)
        or not math.isfinite(float(target_site_number_density_angstrom3))
        or float(target_site_number_density_angstrom3) <= 0.0
        or not math.isfinite(float(maximum_radius_angstrom))
        or float(maximum_radius_angstrom) <= 0.0
        or int(bin_count) < 1
        or int(workers) < 1
    ):
        raise ValueError("RDF coordinates, sites, density, bins or workers are invalid")

    def frame_histogram(frame: np.ndarray) -> tuple[np.ndarray, int]:
        sources, source_molecules = _site_cloud(frame, source_tuple)
        targets, target_molecules = _site_cloud(frame, target_tuple)
        selected = _interior_indices(sources, axes, float(maximum_radius_angstrom))
        if not len(selected):
            return np.zeros(int(bin_count), dtype=np.int64), 0
        selected_sources = sources[selected]
        neighborhoods = cKDTree(targets).query_ball_point(
            selected_sources,
            float(maximum_radius_angstrom),
            workers=1,
        )
        lengths = np.fromiter(
            (len(neighbors) for neighbors in neighborhoods),
            dtype=np.int64,
            count=len(neighborhoods),
        )
        if np.sum(lengths):
            source_index = np.repeat(np.arange(len(selected_sources)), lengths)
            target_index = np.concatenate(neighborhoods).astype(int, copy=False)
            intermolecular = (
                target_molecules[target_index]
                != source_molecules[selected[source_index]]
            )
            displacement = (
                targets[target_index[intermolecular]]
                - selected_sources[source_index[intermolecular]]
            )
            distances = np.linalg.norm(displacement, axis=1)
            return np.histogram(distances, bins=bins)[0], len(selected)
        return np.zeros(int(bin_count), dtype=np.int64), len(selected)

    if int(workers) == 1:
        frame_histograms = tuple(map(frame_histogram, frames))
    else:
        with ThreadPoolExecutor(max_workers=int(workers)) as executor:
            frame_histograms = tuple(executor.map(frame_histogram, frames))
    histogram = np.sum(
        np.asarray([item[0] for item in frame_histograms], dtype=np.int64),
        axis=0,
    )
    source_total = sum(item[1] for item in frame_histograms)
    shell_volume = 4.0 * math.pi / 3.0 * (bins[1:] ** 3 - bins[:-1] ** 3)
    denominator = (
        source_total * float(target_site_number_density_angstrom3) * shell_volume
    )
    rdf = histogram / np.maximum(denominator, 1.0e-30)
    return 0.5 * (bins[1:] + bins[:-1]), rdf, source_total


def hydrogen_bond_pairs(
    frame_angstrom: np.ndarray,
    *,
    central_site: int = 0,
    hydrogen_sites: Sequence[int] = (1, 2),
    maximum_hydrogen_acceptor_distance_angstrom: float = 2.50,
    minimum_donor_angle_degree: float = 135.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return donor and acceptor molecule indices for solvent hydrogen bonds."""

    frame = np.asarray(frame_angstrom, dtype=float)
    from scipy.spatial import cKDTree

    molecule_count = frame.shape[0] if frame.ndim else 0
    hydrogen_tuple = tuple(int(site) for site in hydrogen_sites)
    all_sites = (int(central_site), *hydrogen_tuple)
    cutoff = float(maximum_hydrogen_acceptor_distance_angstrom)
    angle = float(minimum_donor_angle_degree)
    if (
        frame.ndim != 3
        or frame.shape[-1] != 3
        or molecule_count == 0
        or not hydrogen_tuple
        or len(set(hydrogen_tuple)) != len(hydrogen_tuple)
        or int(central_site) in hydrogen_tuple
        or min(all_sites) < 0
        or max(all_sites) >= frame.shape[1]
        or np.any(~np.isfinite(frame))
        or not math.isfinite(cutoff)
        or cutoff <= 0.0
        or not math.isfinite(angle)
        or not 0.0 <= angle <= 180.0
    ):
        raise ValueError("H-bond coordinates, sites, distance or angle are invalid")
    acceptors = frame[:, int(central_site), :]
    hydrogens = np.concatenate(
        tuple(frame[:, site, :] for site in hydrogen_tuple),
        axis=0,
    )
    donor_molecules = np.tile(np.arange(molecule_count), len(hydrogen_tuple))
    cosine_limit = math.cos(math.radians(angle))
    neighborhoods = cKDTree(acceptors).query_ball_point(
        hydrogens,
        cutoff,
        workers=1,
    )
    lengths = np.fromiter(
        (len(neighbors) for neighbors in neighborhoods),
        dtype=np.int64,
        count=len(neighborhoods),
    )
    if not np.sum(lengths):
        empty = np.empty(0, dtype=int)
        return empty, empty
    if np.sum(lengths):
        hydrogen_index = np.repeat(np.arange(len(hydrogens)), lengths)
        acceptor_index = np.concatenate(neighborhoods).astype(int, copy=False)
        donor_index = donor_molecules[hydrogen_index]
        intermolecular = acceptor_index != donor_index
        hydrogen_index = hydrogen_index[intermolecular]
        acceptor_index = acceptor_index[intermolecular]
        donor_index = donor_index[intermolecular]
        displacement = acceptors[acceptor_index] - hydrogens[hydrogen_index]
        distance = np.linalg.norm(displacement, axis=1)
        donor_vector = acceptors[donor_index] - hydrogens[hydrogen_index]
        cosine = np.einsum("ij,ij->i", displacement, donor_vector) / (
            np.maximum(distance, 1.0e-12)
            * np.maximum(np.linalg.norm(donor_vector, axis=1), 1.0e-12)
        )
        selected = cosine <= cosine_limit
        return donor_index[selected], acceptor_index[selected]
    empty = np.empty(0, dtype=int)
    return empty, empty


def hydrogen_bonds(
    frame_angstrom: np.ndarray,
    *,
    central_site: int = 0,
    hydrogen_sites: Sequence[int] = (1, 2),
    maximum_hydrogen_acceptor_distance_angstrom: float = 2.50,
    minimum_donor_angle_degree: float = 135.0,
) -> tuple[int, np.ndarray]:
    """Count intermolecular D-H...A contacts and donated bonds per molecule."""

    frame = np.asarray(frame_angstrom, dtype=float)
    donor_index, _acceptor_index = hydrogen_bond_pairs(
        frame,
        central_site=central_site,
        hydrogen_sites=hydrogen_sites,
        maximum_hydrogen_acceptor_distance_angstrom=(
            maximum_hydrogen_acceptor_distance_angstrom
        ),
        minimum_donor_angle_degree=minimum_donor_angle_degree,
    )
    donated = np.bincount(donor_index, minlength=frame.shape[0])
    return int(np.sum(donated)), donated


def hydrogen_bond_geometry_mask(
    donor_coordinates_angstrom: np.ndarray,
    hydrogen_coordinates_angstrom: np.ndarray,
    acceptor_coordinates_angstrom: np.ndarray,
    *,
    maximum_hydrogen_acceptor_distance_angstrom: float,
    maximum_donor_acceptor_distance_angstrom: float | None = None,
    minimum_hydrogen_centered_angle_degree: float | None = None,
    maximum_donor_centered_angle_degree: float | None = None,
    strict_cutoffs: bool = False,
) -> np.ndarray:
    """Apply explicit D--H...A geometry criteria to broadcastable coordinates.

    The H-centered angle is D--H--A; the donor-centered angle is H--D--A.
    These angles have different vertices and are not supplementary. Distinct
    hydrogen contacts are returned separately: callers counting solvent
    molecules must combine their hydrogen masks with ``any``. No periodic
    image transformation is applied; coordinates must already be whole.
    """

    donor, hydrogen, acceptor = np.broadcast_arrays(
        np.asarray(donor_coordinates_angstrom, dtype=float),
        np.asarray(hydrogen_coordinates_angstrom, dtype=float),
        np.asarray(acceptor_coordinates_angstrom, dtype=float),
    )
    if donor.ndim < 1 or donor.shape[-1] != 3 or not all(
        np.all(np.isfinite(value)) for value in (donor, hydrogen, acceptor)
    ):
        raise ValueError("hydrogen-bond coordinates must be finite Cartesian vectors")
    for value in (maximum_hydrogen_acceptor_distance_angstrom,
                  maximum_donor_acceptor_distance_angstrom):
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError("hydrogen-bond distance limits must be positive")
    for value in (minimum_hydrogen_centered_angle_degree,
                  maximum_donor_centered_angle_degree):
        if value is not None and (not math.isfinite(value) or not 0 <= value <= 180):
            raise ValueError("hydrogen-bond angle limits must be in [0,180]")
    ha = acceptor - hydrogen
    dh = hydrogen - donor
    da = acceptor - donor
    rha, rdh, rda = (np.linalg.norm(vector, axis=-1) for vector in (ha, dh, da))
    less = np.less if strict_cutoffs else np.less_equal
    greater = np.greater if strict_cutoffs else np.greater_equal
    selected = less(rha, maximum_hydrogen_acceptor_distance_angstrom)
    if maximum_donor_acceptor_distance_angstrom is not None:
        selected &= less(rda, maximum_donor_acceptor_distance_angstrom)
    if minimum_hydrogen_centered_angle_degree is not None:
        cosine = np.sum(-dh * ha, axis=-1) / np.maximum(rdh * rha, 1.e-30)
        selected &= less(cosine, math.cos(math.radians(minimum_hydrogen_centered_angle_degree)))
        selected &= (rdh > 0) & (rha > 0)
    if maximum_donor_centered_angle_degree is not None:
        cosine = np.sum(dh * da, axis=-1) / np.maximum(rdh * rda, 1.e-30)
        selected &= greater(cosine, math.cos(math.radians(maximum_donor_centered_angle_degree)))
        selected &= (rdh > 0) & (rda > 0)
    return selected


def solute_solvent_hydrogen_bond_fingerprints(
    solute_coordinates_angstrom: np.ndarray,
    solvent_frames_angstrom: np.ndarray,
    *,
    solute_acceptor_sites: Sequence[int],
    solute_donor_pairs: Sequence[tuple[int, int]],
    solute_site_labels: Sequence[str] | None = None,
    solvent_acceptor_site: int = 0,
    solvent_hydrogen_sites: Sequence[int] = (1, 2),
    maximum_hydrogen_acceptor_distance_angstrom: float = 2.50,
    minimum_donor_angle_degree: float | None = 135.0,
    frame_chunk_size: int = 256,
) -> SoluteSolventHydrogenBondFingerprints:
    """Resolve solute--solvent H bonds by chemically distinct solute site.

    The first features count solvent-donated bonds to each solute acceptor;
    the remaining features count bonds donated by each solute D--H pair to
    solvent acceptors. A frozen solute or one geometry per frame is accepted.
    """

    membership = solute_solvent_hydrogen_bond_membership(
        solute_coordinates_angstrom,
        solvent_frames_angstrom,
        solute_acceptor_sites=solute_acceptor_sites,
        solute_donor_pairs=solute_donor_pairs,
        solute_site_labels=solute_site_labels,
        solvent_acceptor_site=solvent_acceptor_site,
        solvent_hydrogen_sites=solvent_hydrogen_sites,
        maximum_hydrogen_acceptor_distance_angstrom=(
            maximum_hydrogen_acceptor_distance_angstrom
        ),
        minimum_donor_angle_degree=minimum_donor_angle_degree,
        frame_chunk_size=frame_chunk_size,
    )
    # Fingerprints count distinct solvent molecules per solute site.  A water
    # whose two hydrogens both satisfy a distance-only criterion is one
    # hydration contact, not two independent solvent molecules.
    counts = np.sum(membership.feature_membership, axis=1, dtype=int)
    return SoluteSolventHydrogenBondFingerprints(
        membership.feature_labels,
        counts,
    )


def solute_solvent_hydrogen_bond_membership(
    solute_coordinates_angstrom: np.ndarray,
    solvent_frames_angstrom: np.ndarray,
    *,
    solute_acceptor_sites: Sequence[int],
    solute_donor_pairs: Sequence[tuple[int, int]],
    solute_site_labels: Sequence[str] | None = None,
    solvent_acceptor_site: int = 0,
    solvent_hydrogen_sites: Sequence[int] = (1, 2),
    maximum_hydrogen_acceptor_distance_angstrom: float = 2.50,
    minimum_donor_angle_degree: float | None = 135.0,
    frame_chunk_size: int = 256,
) -> SoluteSolventHydrogenBondMembership:
    """Return solvent molecules in site-resolved direct hydration contacts.

    A finite ``minimum_donor_angle_degree`` applies the conventional
    distance-and-angle definition.  ``None`` selects a distance-only first
    hydration shell, as required when the cutoff is obtained from the first
    minimum of a solute--solvent radial distribution.
    """

    solvent = np.asarray(solvent_frames_angstrom, dtype=float)
    solute = np.asarray(solute_coordinates_angstrom, dtype=float)
    if solvent.ndim != 4 or solvent.shape[-1] != 3 or len(solvent) == 0:
        raise ValueError("solvent trajectory must have shape (nframe,nmolecule,nsite,3)")
    if solute.ndim == 2:
        solute = np.broadcast_to(solute, (len(solvent), *solute.shape))
    acceptors = tuple(int(index) for index in solute_acceptor_sites)
    donors = tuple((int(heavy), int(hydrogen)) for heavy, hydrogen in solute_donor_pairs)
    solvent_sites = (
        int(solvent_acceptor_site),
        *(int(index) for index in solvent_hydrogen_sites),
    )
    labels = (
        tuple(str(label) for label in solute_site_labels)
        if solute_site_labels is not None
        else tuple(str(index) for index in range(solute.shape[1]))
    )
    if (
        solute.ndim != 3
        or solute.shape[0] != len(solvent)
        or len(labels) != solute.shape[1]
        or not (acceptors or donors)
        or np.any(~np.isfinite(solute))
        or np.any(~np.isfinite(solvent))
        or any(index < 0 or index >= solute.shape[1] for index in acceptors)
        or any(
            min(heavy, hydrogen) < 0
            or max(heavy, hydrogen) >= solute.shape[1]
            for heavy, hydrogen in donors
        )
        or min(solvent_sites) < 0
        or max(solvent_sites) >= solvent.shape[2]
        or not math.isfinite(float(maximum_hydrogen_acceptor_distance_angstrom))
        or float(maximum_hydrogen_acceptor_distance_angstrom) <= 0.0
        or int(frame_chunk_size) <= 0
        or (
            minimum_donor_angle_degree is not None
            and (
                not math.isfinite(float(minimum_donor_angle_degree))
                or not 0.0 <= float(minimum_donor_angle_degree) <= 180.0
            )
        )
    ):
        raise ValueError("solute coordinates or hydrogen-bond sites are inconsistent")
    feature_labels = tuple(f"solvent->solute:{labels[index]}" for index in acceptors)
    feature_labels += tuple(
        f"solute->{labels[heavy]}-{labels[hydrogen]}" for heavy, hydrogen in donors
    )
    membership = np.zeros(
        (len(solvent), solvent.shape[1], len(feature_labels)),
        dtype=bool,
    )
    cosine_limit = (
        None
        if minimum_donor_angle_degree is None
        else math.cos(math.radians(float(minimum_donor_angle_degree)))
    )
    cutoff = float(maximum_hydrogen_acceptor_distance_angstrom)
    chunk_size = int(frame_chunk_size)
    for start in range(0, len(solvent), chunk_size):
        stop = min(start + chunk_size, len(solvent))
        solute_chunk = solute[start:stop]
        solvent_chunk = solvent[start:stop]
        water_oxygen = solvent_chunk[:, :, int(solvent_acceptor_site), :]
        for feature, acceptor_index in enumerate(acceptors):
            acceptor = solute_chunk[:, None, acceptor_index, :]
            for hydrogen_site in solvent_hydrogen_sites:
                hydrogen = solvent_chunk[:, :, int(hydrogen_site), :]
                displacement = acceptor - hydrogen
                distance = np.linalg.norm(displacement, axis=2)
                selected = distance <= cutoff
                if cosine_limit is not None:
                    donor_vector = water_oxygen - hydrogen
                    cosine = np.einsum(
                        "fmd,fmd->fm", displacement, donor_vector
                    ) / (
                        np.maximum(distance, 1.0e-12)
                        * np.maximum(
                            np.linalg.norm(donor_vector, axis=2),
                            1.0e-12,
                        )
                    )
                    selected &= cosine <= cosine_limit
                membership[start:stop, :, feature] |= selected
        offset = len(acceptors)
        for local_feature, (heavy_index, hydrogen_index) in enumerate(donors):
            hydrogen = solute_chunk[:, None, hydrogen_index, :]
            displacement = water_oxygen - hydrogen
            distance = np.linalg.norm(displacement, axis=2)
            selected = distance <= cutoff
            if cosine_limit is not None:
                donor_vector = (
                    solute_chunk[:, heavy_index, :]
                    - solute_chunk[:, hydrogen_index, :]
                )
                cosine = np.einsum(
                    "fmd,fd->fm",
                    displacement,
                    donor_vector,
                ) / (
                    np.maximum(distance, 1.0e-12)
                    * np.maximum(
                        np.linalg.norm(donor_vector, axis=1)[:, None],
                        1.0e-12,
                    )
                )
                selected &= cosine <= cosine_limit
            membership[start:stop, :, offset + local_feature] = selected
    return SoluteSolventHydrogenBondMembership(
        feature_labels=feature_labels,
        feature_membership=membership,
        molecule_membership=np.any(membership, axis=2),
    )


def cluster_solute_solvent_hydrogen_bonds(
    fingerprints: SoluteSolventHydrogenBondFingerprints,
    *,
    geometric_descriptors: np.ndarray | None = None,
    geometric_rms_threshold: float = 0.35,
) -> HydrogenBondClusterAnalysis:
    """Cluster first by exact H-bond signature and then, optionally, geometry."""

    counts = _validated_hbond_counts(fingerprints)
    descriptor = None
    if geometric_descriptors is not None:
        descriptor = np.asarray(geometric_descriptors, dtype=float)
        if (
            descriptor.ndim != 2
            or descriptor.shape[0] != len(counts)
            or descriptor.shape[1] == 0
            or np.any(~np.isfinite(descriptor))
            or not np.isfinite(geometric_rms_threshold)
            or geometric_rms_threshold <= 0.0
        ):
            raise ValueError("geometric descriptors or RMS threshold are invalid")
    provisional: list[list[int]] = []
    for signature in sorted({tuple(row) for row in counts}):
        members = np.flatnonzero(np.all(counts == signature, axis=1))
        if descriptor is None:
            provisional.append(members.tolist())
            continue
        leaders: list[int] = []
        groups: list[list[int]] = []
        for frame_index in members:
            if not leaders:
                leaders.append(int(frame_index))
                groups.append([int(frame_index)])
                continue
            rms = np.sqrt(
                np.mean(
                    (descriptor[leaders] - descriptor[frame_index][None, :]) ** 2,
                    axis=1,
                )
            )
            nearest = int(np.argmin(rms))
            if rms[nearest] <= geometric_rms_threshold:
                groups[nearest].append(int(frame_index))
            else:
                leaders.append(int(frame_index))
                groups.append([int(frame_index)])
        provisional.extend(groups)
    clusters = sorted(provisional, key=lambda group: (-len(group), group[0]))
    frame_labels = np.empty(len(counts), dtype=int)
    representatives = []
    signatures = []
    for cluster_index, members in enumerate(clusters):
        frame_labels[members] = cluster_index
        signatures.append(counts[members[0]])
        if descriptor is None:
            representatives.append(members[0])
        else:
            center = np.mean(descriptor[members], axis=0)
            distance = np.mean((descriptor[members] - center) ** 2, axis=1)
            representatives.append(members[int(np.argmin(distance))])
    populations = np.asarray([len(group) for group in clusters], dtype=int)
    return HydrogenBondClusterAnalysis(
        frame_labels=frame_labels,
        populations=populations,
        population_fractions=populations / len(counts),
        representative_frame_indices=np.asarray(representatives, dtype=int),
        hydrogen_bond_signatures=np.asarray(signatures, dtype=int),
        feature_labels=fingerprints.feature_labels,
    )


def cluster_phase_space(
    geometric_descriptors: np.ndarray,
    *,
    partition_signatures: np.ndarray | None = None,
    geometric_rms_threshold: float | None = None,
    config: FastClusteringConfig | None = None,
) -> EnsembleClusterAnalysis:
    """Reduce a large ensemble by seeded subset discovery and k-d-tree expansion.

    Optional discrete signatures define hard partitions before geometric
    clustering. The threshold is an RMS distance in descriptor space; when it
    is omitted, CYPHER estimates it robustly from sampled nearest-neighbor
    distances. The method never constructs the full trajectory distance matrix.
    """

    from scipy.spatial import cKDTree

    policy = config or FastClusteringConfig()
    descriptor = np.asarray(geometric_descriptors, dtype=float)
    if (
        descriptor.ndim != 2
        or len(descriptor) == 0
        or descriptor.shape[1] == 0
        or np.any(~np.isfinite(descriptor))
    ):
        raise ValueError("phase-space descriptors must be a finite nonempty matrix")
    if partition_signatures is None:
        signatures = np.zeros((len(descriptor), 0), dtype=int)
    else:
        signatures = np.asarray(partition_signatures)
        if signatures.ndim == 1:
            signatures = signatures[:, None]
        if (
            signatures.ndim != 2
            or len(signatures) != len(descriptor)
            or (
                np.issubdtype(signatures.dtype, np.number)
                and np.any(~np.isfinite(signatures))
            )
        ):
            raise ValueError("partition signatures must have one finite row per frame")
    rng = np.random.default_rng(int(policy.random_seed))
    if geometric_rms_threshold is None:
        estimate = estimate_phase_space_threshold(descriptor, config=policy)
        threshold = float(estimate["threshold"])
        # Preserve the legacy RNG state: the adaptive estimate consumed one
        # subset draw before the subsequent expansion draws.
        sample_size = min(len(descriptor), max(8, int(policy.subset_size)))
        rng.choice(len(descriptor), size=sample_size, replace=False)
    else:
        threshold = float(geometric_rms_threshold)
        if not math.isfinite(threshold) or threshold <= 0.0:
            raise ValueError("geometric RMS threshold must be finite and positive")
    euclidean_cutoff = threshold * math.sqrt(descriptor.shape[1])
    provisional: list[list[int]] = []
    signature_values = sorted({tuple(row) for row in signatures})
    for signature in signature_values:
        signature_members = np.flatnonzero(np.all(signatures == signature, axis=1))
        remaining = signature_members.copy()
        groups: list[list[int]] = []
        iteration = 0
        while len(remaining):
            iteration += 1
            if iteration > policy.maximum_iterations and groups:
                centroids = np.asarray(
                    [np.mean(descriptor[group], axis=0) for group in groups]
                )
                _distance, assignment = cKDTree(centroids).query(
                    descriptor[remaining],
                    k=1,
                    workers=int(policy.workers),
                )
                for cluster_index in range(len(groups)):
                    groups[cluster_index].extend(
                        remaining[assignment == cluster_index].tolist()
                    )
                remaining = np.empty(0, dtype=int)
                break
            if len(remaining) <= policy.subset_size:
                subset = remaining
            else:
                subset = np.sort(
                    rng.choice(
                        remaining,
                        size=policy.subset_size,
                        replace=False,
                    )
                )
            _leaders, seed_groups = _seed_groups_from_subset(
                descriptor,
                subset,
                euclidean_cutoff,
            )
            iteration_cutoff = euclidean_cutoff
            if policy.use_intra_cluster_rms_cutoff:
                iteration_cutoff = _weighted_intra_cluster_cutoff(
                    descriptor,
                    seed_groups,
                    euclidean_cutoff,
                    quantile=float(policy.intra_cluster_rms_quantile),
                    scale=float(policy.intra_cluster_rms_scale),
                )
            if policy.recheck_seed_members:
                seed_groups = _recheck_seed_groups(
                    descriptor, seed_groups, iteration_cutoff
                )
            centroids = np.asarray(
                [np.mean(descriptor[group], axis=0) for group in seed_groups]
            )
            distance, assignment = cKDTree(centroids).query(
                descriptor[remaining],
                k=1,
                workers=int(policy.workers),
            )
            accepted = distance <= iteration_cutoff
            if not np.any(accepted):
                accepted[np.flatnonzero(remaining == subset[0])[0]] = True
            accepted_members = remaining[accepted]
            accepted_assignment = assignment[accepted]
            for cluster_index in range(len(seed_groups)):
                expanded = accepted_members[
                    accepted_assignment == cluster_index
                ].tolist()
                if expanded:
                    groups.append(expanded)
            remaining = remaining[~accepted]

        if policy.final_unassigned_pass and len(remaining) and groups:
            # Explicit ACW-style final assignment audit.  The normal loop
            # usually drains ``remaining`` already; this handles any future
            # acceptance policy that deliberately leaves a residue.
            centroids = np.asarray(
                [np.mean(descriptor[group], axis=0) for group in groups]
            )
            _distance, assignment = cKDTree(centroids).query(
                descriptor[remaining],
                k=1,
                workers=int(policy.workers),
            )
            for cluster_index in range(len(groups)):
                groups[cluster_index].extend(
                    remaining[assignment == cluster_index].tolist()
                )
            remaining = np.empty(0, dtype=int)

        if policy.merge_rms_threshold is not None and len(groups) > 1:
            centroids = np.asarray(
                [np.mean(descriptor[group], axis=0) for group in groups]
            )
            merge_cutoff = float(policy.merge_rms_threshold) * math.sqrt(
                descriptor.shape[1]
            )
            pairs = cKDTree(centroids).query_pairs(merge_cutoff, output_type="ndarray")
            parent = np.arange(len(groups))

            def root(index: int) -> int:
                while parent[index] != index:
                    parent[index] = parent[parent[index]]
                    index = int(parent[index])
                return index

            for left, right in pairs:
                if policy.merge_by_average_rmsd and _average_intercluster_rmsd(
                    descriptor, groups[int(left)], groups[int(right)]
                ) > merge_cutoff:
                    continue
                left_root = root(int(left))
                right_root = root(int(right))
                if left_root != right_root:
                    parent[right_root] = left_root
            merged: dict[int, list[int]] = {}
            for group_index, group in enumerate(groups):
                merged.setdefault(root(group_index), []).extend(group)
            groups = list(merged.values())
        provisional.extend(groups)

    clusters = sorted(provisional, key=lambda group: (-len(group), min(group)))
    frame_labels = np.empty(len(descriptor), dtype=int)
    representatives = []
    cluster_signatures = []
    for cluster_index, members in enumerate(clusters):
        frame_labels[members] = cluster_index
        cluster_signatures.append(signatures[members[0]])
        center = np.mean(descriptor[members], axis=0)
        distance = np.mean((descriptor[members] - center) ** 2, axis=1)
        representatives.append(members[int(np.argmin(distance))])
    populations = np.asarray([len(group) for group in clusters], dtype=int)
    return EnsembleClusterAnalysis(
        frame_labels=frame_labels,
        populations=populations,
        population_fractions=populations / len(descriptor),
        representative_frame_indices=np.asarray(representatives, dtype=int),
        partition_signatures=np.asarray(cluster_signatures),
        geometric_rms_threshold=threshold,
    )


def cluster_solute_solvent_hydrogen_bonds_fast(
    fingerprints: SoluteSolventHydrogenBondFingerprints,
    geometric_descriptors: np.ndarray,
    *,
    geometric_rms_threshold: float | None = 0.35,
    config: FastClusteringConfig | None = None,
) -> HydrogenBondClusterAnalysis:
    """Cluster by exact H-bond signature and scalable geometric reduction."""

    counts = _validated_hbond_counts(fingerprints)
    result = cluster_phase_space(
        geometric_descriptors,
        partition_signatures=counts,
        geometric_rms_threshold=geometric_rms_threshold,
        config=config,
    )
    return HydrogenBondClusterAnalysis(
        frame_labels=result.frame_labels,
        populations=result.populations,
        population_fractions=result.population_fractions,
        representative_frame_indices=result.representative_frame_indices,
        hydrogen_bond_signatures=np.asarray(result.partition_signatures, dtype=int),
        feature_labels=fingerprints.feature_labels,
    )


def solvent_permutation_rmsd(
    first_frame: np.ndarray,
    second_frame: np.ndarray,
    *,
    site_indices: Sequence[int] | None = None,
    candidate_cutoff: float | None = None,
    periodic_box: Sequence[float] | None = None,
) -> float:
    """Return Kabsch RMSD after optimal matching of identical solvent molecules."""

    from scipy.optimize import linear_sum_assignment

    first = np.asarray(first_frame, dtype=float)
    second = np.asarray(second_frame, dtype=float)
    if (
        first.ndim != 3
        or second.shape != first.shape
        or first.shape[-1] != 3
        or len(first) == 0
        or np.any(~np.isfinite(first))
        or np.any(~np.isfinite(second))
    ):
        raise ValueError("solvent frames must have shape (nmolecule,nsite,3)")
    selected = (
        tuple(range(first.shape[1]))
        if site_indices is None
        else tuple(int(index) for index in site_indices)
    )
    if not selected or any(index < 0 or index >= first.shape[1] for index in selected):
        raise ValueError("solvent RMSD site indices are invalid")
    cutoff = None if candidate_cutoff is None else float(candidate_cutoff)
    box = None if periodic_box is None else np.asarray(periodic_box, dtype=float).reshape(3)
    if cutoff is not None and (not math.isfinite(cutoff) or cutoff <= 0.0):
        raise ValueError("solvent candidate cutoff must be finite and positive")
    if box is not None and (np.any(~np.isfinite(box)) or np.any(box <= 0.0)):
        raise ValueError("periodic box lengths must be finite and positive")

    def centered(points: np.ndarray) -> np.ndarray:
        return points - np.mean(points, axis=0, keepdims=True)

    def kabsch_rmsd(reference: np.ndarray, moving: np.ndarray) -> float:
        ref = centered(reference)
        mov = centered(moving)
        left, _singular, right_transpose = np.linalg.svd(mov.T @ ref)
        correction = np.eye(3)
        correction[-1, -1] = np.sign(np.linalg.det(left @ right_transpose)) or 1.0
        rotation = left @ correction @ right_transpose
        return float(np.sqrt(np.mean((ref - mov @ rotation) ** 2)))

    first_selected = first[:, selected, :]
    second_selected = second[:, selected, :]
    first_centroids = np.mean(first_selected, axis=1)
    second_centroids = np.mean(second_selected, axis=1)
    centroid_delta = first_centroids[:, None, :] - second_centroids[None, :, :]
    if box is not None:
        centroid_delta -= box * np.rint(centroid_delta / box)
    centroid_distance = np.linalg.norm(centroid_delta, axis=2)
    costs = np.empty((len(first_selected), len(second_selected)), dtype=float)
    for left in range(len(first_selected)):
        for right in range(len(second_selected)):
            costs[left, right] = (
                kabsch_rmsd(first_selected[left], second_selected[right])
                if cutoff is None or centroid_distance[left, right] <= cutoff
                else np.inf
            )
    if not np.isfinite(costs).any(axis=1).all() or not np.isfinite(costs).any(axis=0).all():
        costs = np.empty((len(first_selected), len(second_selected)), dtype=float)
        for left in range(len(first_selected)):
            for right in range(len(second_selected)):
                costs[left, right] = kabsch_rmsd(
                    first_selected[left], second_selected[right]
                )
    rows, columns = linear_sum_assignment(costs)
    return float(np.sqrt(np.mean(costs[rows, columns] ** 2)))


def _validated_hbond_counts(
    fingerprints: SoluteSolventHydrogenBondFingerprints,
) -> np.ndarray:
    """Normalize the shared H-bond partition input for both cluster paths."""

    counts = np.asarray(fingerprints.counts, dtype=int)
    if counts.ndim != 2 or len(counts) == 0 or np.any(counts < 0):
        raise ValueError("H-bond fingerprints must be a nonempty nonnegative matrix")
    return counts


def solute_solvent_distance_descriptors(
    solute_coordinates_angstrom: np.ndarray,
    solvent_frames_angstrom: np.ndarray,
    *,
    solute_sites: Sequence[int],
    solvent_site: int = 0,
    neighbors_per_site: int = 6,
    frame_chunk_size: int = 256,
) -> np.ndarray:
    """Return permutation-invariant nearest-solvent distances around solute sites."""

    solvent = np.asarray(solvent_frames_angstrom, dtype=float)
    solute = np.asarray(solute_coordinates_angstrom, dtype=float)
    if solvent.ndim != 4 or solvent.shape[-1] != 3 or len(solvent) == 0:
        raise ValueError("solvent trajectory must have shape (nframe,nmolecule,nsite,3)")
    if solute.ndim == 2:
        solute = np.broadcast_to(solute, (len(solvent), *solute.shape))
    sites = tuple(int(index) for index in solute_sites)
    neighbors = int(neighbors_per_site)
    if (
        solute.ndim != 3
        or solute.shape[0] != len(solvent)
        or not sites
        or min(sites) < 0
        or max(sites) >= solute.shape[1]
        or not 0 <= int(solvent_site) < solvent.shape[2]
        or not 1 <= neighbors <= solvent.shape[1]
        or int(frame_chunk_size) <= 0
    ):
        raise ValueError("solute-solvent descriptor dimensions or site indices are invalid")
    result = np.empty((len(solvent), len(sites) * neighbors))
    chunk_size = int(frame_chunk_size)
    for start in range(0, len(solvent), chunk_size):
        stop = min(start + chunk_size, len(solvent))
        central = solvent[start:stop, :, int(solvent_site), :]
        for site_offset, site in enumerate(sites):
            distance = np.linalg.norm(
                central - solute[start:stop, None, site, :],
                axis=2,
            )
            nearest = np.partition(
                distance,
                neighbors - 1,
                axis=1,
            )[:, :neighbors]
            result[
                start:stop,
                site_offset * neighbors : (site_offset + 1) * neighbors,
            ] = np.sort(nearest, axis=1)
    return result


def iter_solute_solvent_distance_descriptors(
    solute_coordinates_angstrom: np.ndarray,
    solvent_frames_angstrom: np.ndarray,
    *,
    solute_sites: Sequence[int],
    solvent_site: int = 0,
    neighbors_per_site: int = 6,
    frame_chunk_size: int = 256,
):
    """Yield permutation-invariant distance descriptors without full materialization."""

    solvent = np.asarray(solvent_frames_angstrom, dtype=float)
    solute = np.asarray(solute_coordinates_angstrom, dtype=float)
    if solvent.ndim != 4 or solvent.shape[-1] != 3 or len(solvent) == 0:
        raise ValueError("solvent trajectory must have shape (nframe,nmolecule,nsite,3)")
    if solute.ndim == 2:
        solute = np.broadcast_to(solute, (len(solvent), *solute.shape))
    sites = tuple(int(index) for index in solute_sites)
    neighbors = int(neighbors_per_site)
    chunk_size = int(frame_chunk_size)
    if (
        solute.ndim != 3
        or solute.shape[0] != len(solvent)
        or not sites
        or min(sites) < 0
        or max(sites) >= solute.shape[1]
        or not 0 <= int(solvent_site) < solvent.shape[2]
        or not 1 <= neighbors <= solvent.shape[1]
        or chunk_size <= 0
        or np.any(~np.isfinite(solute))
        or np.any(~np.isfinite(solvent))
    ):
        raise ValueError("solute-solvent descriptor dimensions or site indices are invalid")
    for start in range(0, len(solvent), chunk_size):
        stop = min(start + chunk_size, len(solvent))
        central = solvent[start:stop, :, int(solvent_site), :]
        result = np.empty((stop - start, len(sites) * neighbors))
        for site_offset, site in enumerate(sites):
            distance = np.linalg.norm(
                central - solute[start:stop, None, site, :],
                axis=2,
            )
            nearest = np.partition(distance, neighbors - 1, axis=1)[:, :neighbors]
            result[:, site_offset * neighbors : (site_offset + 1) * neighbors] = np.sort(
                nearest,
                axis=1,
            )
        yield result


def tetrahedral_order(central_coordinates_angstrom: np.ndarray) -> np.ndarray:
    """Return the standard nearest-four-neighbor tetrahedral order parameter."""

    coordinates = np.asarray(central_coordinates_angstrom, dtype=float)
    if (
        coordinates.ndim != 2
        or coordinates.shape[1] != 3
        or len(coordinates) < 5
        or np.any(~np.isfinite(coordinates))
    ):
        raise ValueError("tetrahedral order needs at least five three-dimensional sites")
    from scipy.spatial import cKDTree

    distance, nearest = cKDTree(coordinates).query(coordinates, k=5, workers=1)
    if np.any(distance[:, 1:] <= 1.0e-14):
        raise ValueError("tetrahedral order is undefined for coincident sites")
    nearest = nearest[:, 1:]
    vectors = coordinates[nearest] - coordinates[:, None, :]
    vectors /= np.linalg.norm(vectors, axis=2, keepdims=True)
    left = np.asarray((0, 0, 0, 1, 1, 2))
    right = np.asarray((1, 2, 3, 2, 3, 3))
    cosine = np.einsum(
        "nkd,nkd->nk",
        vectors[:, left, :],
        vectors[:, right, :],
    )
    return 1.0 - 3.0 / 8.0 * np.sum((cosine + 1.0 / 3.0) ** 2, axis=1)


def homothetic_density_profile(
    central_coordinates_angstrom: np.ndarray,
    semiaxes_angstrom: Sequence[float],
    *,
    shell_count: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Return number density in equal-homothetic-coordinate ellipsoid shells."""

    coordinates = np.asarray(central_coordinates_angstrom, dtype=float)
    axes = np.asarray(semiaxes_angstrom, dtype=float).reshape(3)
    if (
        coordinates.ndim != 3
        or coordinates.shape[-1] != 3
        or len(coordinates) == 0
        or np.any(~np.isfinite(coordinates))
        or np.any(~np.isfinite(axes))
        or np.any(axes <= 0.0)
        or int(shell_count) < 1
    ):
        raise ValueError("density profile needs (nframe, nsite, 3) coordinates")
    edges = np.linspace(0.0, 1.0, int(shell_count) + 1)
    counts = np.zeros(int(shell_count))
    for frame in coordinates:
        counts += np.histogram(np.linalg.norm(frame / axes, axis=1), bins=edges)[0]
    volume = 4.0 * math.pi / 3.0 * float(np.prod(axes))
    shell_volume = volume * (edges[1:] ** 3 - edges[:-1] ** 3)
    density = counts / (len(coordinates) * shell_volume)
    return 0.5 * (edges[1:] + edges[:-1]), density


def _first_peak_and_minimum(
    radius: np.ndarray, rdf: np.ndarray
) -> tuple[float, float]:
    peak_region = (radius >= 2.3) & (radius <= 3.3)
    if not np.any(peak_region):
        raise ValueError("RDF range does not contain the water first-shell peak")
    peak_index = np.flatnonzero(peak_region)[np.argmax(rdf[peak_region])]
    minimum_region = (radius > radius[peak_index]) & (radius <= 4.2)
    minimum_index = np.flatnonzero(minimum_region)[np.argmin(rdf[minimum_region])]
    return float(radius[peak_index]), float(radius[minimum_index])


def analyze_rigid_solvent_trajectory(
    frames_angstrom: np.ndarray,
    semiaxes_angstrom: Sequence[float],
    site_charges_e: Sequence[float],
    *,
    config: RigidSolventAnalysisConfig | None = None,
) -> RigidSolventTrajectoryAnalysis:
    """Compute RDF, H-bond, density, order, dipole and shape observables."""

    policy = config or RigidSolventAnalysisConfig()
    frames, axes = _validated_trajectory(frames_angstrom, semiaxes_angstrom, policy)
    charges = np.asarray(site_charges_e, dtype=float).reshape(-1)
    if len(charges) != frames.shape[2] or not np.isclose(np.sum(charges), 0.0, atol=1.0e-10):
        raise ValueError("site charges must match the neutral rigid molecule")
    hydrogen_sites = policy.donor_hydrogen_sites
    hydrogen_density = (
        len(hydrogen_sites) * policy.target_number_density_angstrom3
    )
    effective_workers = min(
        int(policy.workers),
        len(frames),
        max(1, int(os.cpu_count() or 1)),
    )
    common = {
        "maximum_radius_angstrom": policy.rdf_maximum_angstrom,
        "bin_count": policy.rdf_bin_count,
        "workers": effective_workers,
    }
    radius, rdf_cc, references_cc = radial_distribution(
        frames,
        axes,
        (policy.central_site,),
        (policy.central_site,),
        target_site_number_density_angstrom3=policy.target_number_density_angstrom3,
        **common,
    )
    _radius, rdf_ch, references_ch = radial_distribution(
        frames,
        axes,
        (policy.central_site,),
        hydrogen_sites,
        target_site_number_density_angstrom3=hydrogen_density,
        **common,
    )
    _radius, rdf_hh, references_hh = radial_distribution(
        frames,
        axes,
        hydrogen_sites,
        hydrogen_sites,
        target_site_number_density_angstrom3=hydrogen_density,
        **common,
    )
    peak, minimum = _first_peak_and_minimum(radius, rdf_cc)
    spacing = radius[1] - radius[0]
    first_shell = radius <= minimum
    coordination = float(
        np.sum(
            rdf_cc[first_shell]
            * policy.target_number_density_angstrom3
            * 4.0
            * math.pi
            * radius[first_shell] ** 2
            * spacing
        )
    )
    def analyze_frame(
        frame: np.ndarray,
    ) -> tuple[int, np.ndarray, np.ndarray, float, float]:
        total, local = hydrogen_bonds(
            frame,
            central_site=policy.central_site,
            hydrogen_sites=hydrogen_sites,
            maximum_hydrogen_acceptor_distance_angstrom=(
                policy.hydrogen_bond_distance_angstrom
            ),
            minimum_donor_angle_degree=policy.hydrogen_bond_angle_degree,
        )
        central = frame[:, policy.central_site, :]
        molecular_dipoles = np.einsum("msd,s->md", frame, charges)
        dipole = float(
            np.linalg.norm(np.sum(molecular_dipoles, axis=0)) * 4.80320471257
        )
        eigenvalues = np.linalg.eigvalsh(np.cov((central - np.mean(central, axis=0)).T))
        return (
            total,
            local,
            tetrahedral_order(central),
            dipole,
            float(np.sqrt(eigenvalues[-1] / eigenvalues[0])),
        )

    if effective_workers == 1:
        frame_results = tuple(map(analyze_frame, frames))
    else:
        with ThreadPoolExecutor(max_workers=effective_workers) as executor:
            frame_results = tuple(executor.map(analyze_frame, frames))
    hbond_total = np.asarray([item[0] for item in frame_results])
    hbond_local = np.concatenate([item[1] for item in frame_results])
    tetrahedral = np.concatenate([item[2] for item in frame_results])
    dipole = np.asarray([item[3] for item in frame_results])
    shape_ratio = np.asarray([item[4] for item in frame_results])
    rho, density = homothetic_density_profile(
        frames[:, :, policy.central_site, :],
        axes,
        shell_count=policy.density_shell_count,
    )
    return RigidSolventTrajectoryAnalysis(
        radius_angstrom=radius,
        rdf_central_central=rdf_cc,
        rdf_central_hydrogen=rdf_ch,
        rdf_hydrogen_hydrogen=rdf_hh,
        homothetic_rho=rho,
        central_site_density_angstrom3=density,
        hydrogen_bonds_per_frame=hbond_total,
        donated_hydrogen_bonds_per_molecule=hbond_local,
        tetrahedral_order=tetrahedral,
        total_dipole_debye=dipole,
        sample_shape_axis_ratio=shape_ratio,
        central_central_first_peak_angstrom=peak,
        central_central_first_minimum_angstrom=minimum,
        central_central_coordination_number=coordination,
        interior_reference_counts=(references_cc, references_ch, references_hh),
    )


__all__ = [
    "EnsembleClusterAnalysis",
    "FastClusteringConfig",
    "StreamingClusterAccumulator",
    "HydrogenBondClusterAnalysis",
    "RigidSolventAnalysisConfig",
    "RigidSolventTrajectoryAnalysis",
    "SoluteSolventHydrogenBondFingerprints",
    "SoluteSolventHydrogenBondMembership",
    "analyze_rigid_solvent_trajectory",
    "cluster_solute_solvent_hydrogen_bonds",
    "cluster_solute_solvent_hydrogen_bonds_fast",
    "cluster_phase_space",
    "cluster_boundary_scores",
    "cluster_audit_report",
    "cluster_bootstrap_diagnostics",
    "cluster_feature_importance_bootstrap",
    "cluster_feature_importance",
    "cluster_quality_diagnostics",
    "cluster_provenance",
    "cluster_replica_convergence",
    "cluster_stability_diagnostics",
    "cluster_transition_diagnostics",
    "cluster_weighted_populations",
    "estimate_intra_cluster_rms_cutoff",
    "homothetic_density_profile",
    "hydrogen_bonds",
    "radial_distribution",
    "solute_solvent_hydrogen_bond_fingerprints",
    "solute_solvent_hydrogen_bond_membership",
    "solute_solvent_distance_descriptors",
    "solvent_permutation_rmsd",
    "smooth_cluster_labels",
    "smooth_cluster_labels_audited",
    "tetrahedral_order",
]
