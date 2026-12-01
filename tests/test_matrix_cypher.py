from __future__ import annotations

import json
import math

import numpy as np
import pytest

from matrix_cypher import (
    FastClusteringConfig,
    cluster_phase_space,
    estimate_structural_rmsd_threshold,
    hydrogen_bonds,
    load_enhanced_sampling_trajectory,
    load_sampling_ensemble,
    load_sampling_trajectory,
    radial_distribution,
    static_bias_reweighting,
    tetrahedral_order,
    umbrella_wham,
    well_tempered_asymptotic_free_energy,
)


def test_adaptive_structural_rmsd_threshold_is_bounded_and_reproducible(tmp_path):
    solute = tmp_path / "solute.xyz"
    solvent = tmp_path / "solvent.xyz"
    solute.write_text("2\nsolute\nC 0 0 0\nC 1.3 0 0\n", encoding="utf-8")
    solvent.write_text("2\nsolvent\nO 0 0 0\nH 0.95 0 0\n", encoding="utf-8")
    base = np.asarray(
        [[0.0, 0.0, 0.0], [1.3, 0.0, 0.0], [0.0, 0.0, 2.8], [0.95, 0.0, 2.8]]
    )
    records = [
        {"atoms": ("C", "C", "O", "H"), "coordinates_angstrom": base + shift}
        for shift in (
            np.zeros((4, 3)),
            np.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 0.01], [0.0, 0.0, 0.02], [0.0, 0.0, 0.02]]),
            np.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 0.02], [0.0, 0.0, 0.04], [0.0, 0.0, 0.04]]),
        )
    ]
    molecules = [
        {"xyz_path": str(solute), "count": 1},
        {"xyz_path": str(solvent), "count": 1},
    ]
    first = estimate_structural_rmsd_threshold(records, molecules)
    second = estimate_structural_rmsd_threshold(records, molecules)
    assert 0.35 <= first <= 2.0
    assert first == second
from matrix_cypher.cli import main


def test_cyther_loads_mc_md_and_future_ga_archives(tmp_path):
    frames = np.zeros((2, 3, 3, 3))
    common = {
        "frames_angstrom": frames,
        "axes_angstrom": np.asarray((8.0, 7.0, 6.0)),
        "temperature_kelvin": 298.15,
        "water_count": 3,
        "solute_elements": np.asarray((), dtype=str),
        "solute_coordinates_angstrom": np.empty((0, 3)),
    }
    mc_path = tmp_path / "mc.npz"
    np.savez(
        mc_path,
        **common,
        sweep_energy_kcal_per_mol=np.asarray((-3.0, -2.0)),
        sweep_acceptance=np.asarray((0.3, 0.4)),
    )
    mc = load_sampling_trajectory(mc_path)
    assert mc.sampler == "MONTE_CARLO"
    assert mc.acceptance is not None

    md_paths = []
    for index in range(2):
        path = tmp_path / f"md-{index}.npz"
        np.savez(
            path,
            **common,
            sampler="MIFUNE_RIGID_BAOAB",
            ensemble="NVT_FIXED_ELLIPSOID",
            sample_energy_kcal_per_mol=np.asarray((-3.0, -2.0)),
        )
        md_paths.append(path)
    ensemble = load_sampling_ensemble(md_paths)
    assert ensemble.frame_counts == (2, 2)
    assert ensemble.frames_angstrom.shape == (4, 3, 3, 3)

    ga_path = tmp_path / "ga.npz"
    np.savez(
        ga_path,
        **{**common, "frames_angstrom": np.zeros((2, 4, 3, 3, 3))},
        sampler="GENETIC_ALGORITHM",
        generation_energy_kcal_per_mol=np.arange(8, dtype=float).reshape(2, 4),
    )
    ga = load_sampling_trajectory(ga_path)
    assert ga.sampler == "GENETIC_ALGORITHM"
    assert ga.frames_angstrom.shape == (8, 3, 3, 3)
    blocks = list(ensemble.iter_frames(chunk_size=1))
    assert len(blocks) == 4
    assert all(block.shape[0] == 1 for block in blocks)


def test_cypher_loads_restartable_mifune_partial_checkpoint(tmp_path):
    path = tmp_path / "replica-01.npz.partial"
    frames = np.zeros((4, 3, 3, 3))
    with path.open("wb") as stream:
        np.savez_compressed(
            stream,
            schema=np.asarray("matrix.mifune.tip3p_fb_md.checkpoint.v1"),
            configuration_json=np.asarray(
                json.dumps(
                    {
                        "axes_angstrom": [8.0, 7.0, 6.0],
                        "temperature_kelvin": 298.15,
                        "water_count": 3,
                        "ensemble": "NVT_FIXED_ELLIPSOID",
                    }
                )
            ),
            frames_angstrom=frames,
            sample_energy_kcal_per_mol=np.arange(4, dtype=float),
            sample_temperature_kelvin=np.full(4, 298.15),
        )
    trajectory = load_sampling_trajectory(path)
    assert trajectory.sampler == "MIFUNE_RIGID_BAOAB"
    assert trajectory.ensemble == "NVT_FIXED_ELLIPSOID"
    assert trajectory.temperature_kelvin == 298.15
    assert trajectory.water_count == 3
    np.testing.assert_allclose(trajectory.axes_angstrom, (8.0, 7.0, 6.0))


def _rigid_water_frames() -> np.ndarray:
    rng = np.random.default_rng(9127)
    oxygen = rng.uniform(-5.0, 5.0, size=(3, 32, 3))
    frame = np.empty((3, 32, 3, 3))
    frame[:, :, 0] = oxygen
    frame[:, :, 1] = oxygen + np.asarray((0.9572, 0.0, 0.0))
    frame[:, :, 2] = oxygen + np.asarray((-0.2399872, 0.927297, 0.0))
    return frame


def _brute_hydrogen_bonds(frame: np.ndarray) -> tuple[int, np.ndarray]:
    donated = np.zeros(len(frame), dtype=int)
    cosine_limit = math.cos(math.radians(135.0))
    for donor in range(len(frame)):
        oxygen = frame[donor, 0]
        for hydrogen_site in (1, 2):
            hydrogen = frame[donor, hydrogen_site]
            donor_vector = oxygen - hydrogen
            for acceptor in range(len(frame)):
                if acceptor == donor:
                    continue
                displacement = frame[acceptor, 0] - hydrogen
                distance = np.linalg.norm(displacement)
                cosine = float(displacement @ donor_vector) / (
                    max(distance, 1.0e-12) * np.linalg.norm(donor_vector)
                )
                if distance <= 2.5 and cosine <= cosine_limit:
                    donated[donor] += 1
    return int(np.sum(donated)), donated


def _brute_tetrahedral_order(coordinates: np.ndarray) -> np.ndarray:
    result = np.empty(len(coordinates))
    for central, point in enumerate(coordinates):
        distance = np.linalg.norm(coordinates - point, axis=1)
        neighbors = np.argsort(distance)[1:5]
        vectors = coordinates[neighbors] - point
        vectors /= np.linalg.norm(vectors, axis=1)[:, None]
        accumulator = 0.0
        for left in range(3):
            for right in range(left + 1, 4):
                accumulator += (vectors[left] @ vectors[right] + 1.0 / 3.0) ** 2
        result[central] = 1.0 - 3.0 / 8.0 * accumulator
    return result


def _brute_rdf_histogram(
    frames: np.ndarray,
    axes: np.ndarray,
    maximum: float,
    bin_count: int,
) -> tuple[np.ndarray, int]:
    bins = np.linspace(0.0, maximum, bin_count + 1)
    histogram = np.zeros(bin_count, dtype=int)
    references = 0
    for frame in frames:
        oxygen = frame[:, 0]
        rho = np.linalg.norm(oxygen / axes, axis=1)
        selected = np.flatnonzero((1.0 - rho) * np.min(axes) >= maximum)
        references += len(selected)
        for source in selected:
            distance = np.linalg.norm(oxygen - oxygen[source], axis=1)
            distance = distance[np.arange(len(oxygen)) != source]
            histogram += np.histogram(distance, bins=bins)[0]
    return histogram, references


def test_spatial_backends_match_brute_force_references():
    frames = _rigid_water_frames()
    expected_total, expected_donated = _brute_hydrogen_bonds(frames[0])
    total, donated = hydrogen_bonds(frames[0])
    assert total == expected_total
    np.testing.assert_array_equal(donated, expected_donated)

    oxygen = frames[0, :, 0]
    np.testing.assert_allclose(
        tetrahedral_order(oxygen),
        _brute_tetrahedral_order(oxygen),
        rtol=0.0,
        atol=2.0e-14,
    )

    axes = np.asarray((12.0, 12.0, 12.0))
    maximum = 4.0
    bins = 40
    number_density = 0.025
    radius, rdf, references = radial_distribution(
        frames,
        axes,
        (0,),
        (0,),
        target_site_number_density_angstrom3=number_density,
        maximum_radius_angstrom=maximum,
        bin_count=bins,
        workers=2,
    )
    histogram, expected_references = _brute_rdf_histogram(
        frames, axes, maximum, bins
    )
    edges = np.linspace(0.0, maximum, bins + 1)
    shell_volume = 4.0 * math.pi / 3.0 * (edges[1:] ** 3 - edges[:-1] ** 3)
    expected_rdf = histogram / (expected_references * number_density * shell_volume)
    assert references == expected_references
    np.testing.assert_allclose(radius, 0.5 * (edges[1:] + edges[:-1]))
    np.testing.assert_allclose(rdf, expected_rdf)


def test_threaded_rdf_is_reproducible():
    frames = _rigid_water_frames()
    arguments = dict(
        frames_angstrom=frames,
        semiaxes_angstrom=(12.0, 12.0, 12.0),
        source_sites=(0,),
        target_sites=(1, 2),
        target_site_number_density_angstrom3=0.05,
        maximum_radius_angstrom=4.0,
        bin_count=40,
    )
    serial = radial_distribution(**arguments, workers=1)
    threaded = radial_distribution(**arguments, workers=3)
    np.testing.assert_allclose(serial[0], threaded[0])
    np.testing.assert_allclose(serial[1], threaded[1])
    assert serial[2] == threaded[2]


def test_generic_fast_clustering_is_complete_deterministic_and_partition_safe():
    rng = np.random.default_rng(41)
    descriptors = np.vstack(
        (
            rng.normal(-2.0, 0.03, size=(80, 6)),
            rng.normal(0.0, 0.03, size=(80, 6)),
            rng.normal(2.0, 0.03, size=(80, 6)),
            rng.normal(4.0, 0.03, size=(80, 6)),
        )
    )
    signatures = np.repeat(np.asarray(((0, 1), (0, 1), (1, 0), (1, 0))), 80, axis=0)
    policy = FastClusteringConfig(
        subset_size=32,
        random_seed=17,
        workers=2,
    )
    first = cluster_phase_space(
        descriptors,
        partition_signatures=signatures,
        geometric_rms_threshold=0.15,
        config=policy,
    )
    second = cluster_phase_space(
        descriptors,
        partition_signatures=signatures,
        geometric_rms_threshold=0.15,
        config=policy,
    )
    assert first.populations.sum() == len(descriptors)
    assert first.geometric_rms_threshold == 0.15
    assert np.unique(first.frame_labels).size == 4
    assert np.isclose(first.population_fractions.sum(), 1.0)
    np.testing.assert_array_equal(first.frame_labels, second.frame_labels)
    for label in np.unique(first.frame_labels):
        members = np.flatnonzero(first.frame_labels == label)
        assert np.unique(signatures[members], axis=0).shape[0] == 1


def test_cluster_quality_diagnostics_are_additive_and_partition_aware():
    from matrix_cypher import cluster_quality_diagnostics

    descriptors = np.asarray(((0.0, 0.0), (0.1, 0.0), (3.0, 3.0)))
    result = cluster_phase_space(
        descriptors,
        partition_signatures=np.asarray(((0,), (0,), (1,))),
        geometric_rms_threshold=0.5,
    )
    diagnostics = cluster_quality_diagnostics(result, descriptors)
    assert diagnostics["schema"] == "matrix.cypher.cluster_quality.v1"
    assert diagnostics["coverage_complete"] is True
    assert diagnostics["partition_pure"] is True
    assert diagnostics["cluster_count"] == 2
    assert diagnostics["medoid_distance_quantiles"]["p90"] >= 0.0


def test_cluster_stability_diagnostics_is_seed_aware():
    from matrix_cypher import cluster_stability_diagnostics

    descriptors = np.vstack(
        (np.random.default_rng(3).normal(-1.0, 0.03, size=(20, 3)),
         np.random.default_rng(4).normal(1.0, 0.03, size=(20, 3)))
    )
    result = cluster_stability_diagnostics(
        descriptors,
        geometric_rms_threshold=0.2,
        config=FastClusteringConfig(subset_size=8, random_seed=4),
        repeats=3,
    )
    assert result["schema"] == "matrix.cypher.cluster_stability.v1"
    assert result["repeats"] == 3
    assert 0.0 <= result["co_membership_agreement_min"] <= 1.0


def test_cluster_transition_diagnostics_is_row_stochastic():
    from matrix_cypher import cluster_transition_diagnostics

    result = cluster_transition_diagnostics(np.asarray((0, 0, 1, 1, 0, 1)), lag=1)
    matrix = np.asarray(result["transition_probabilities"])
    assert result["schema"] == "matrix.cypher.cluster_transitions.v1"
    np.testing.assert_allclose(matrix.sum(axis=1), 1.0)
    assert result["observed_transition_count"] == 5


def test_cluster_replica_convergence_reports_population_drift():
    from matrix_cypher import cluster_replica_convergence

    descriptors = np.asarray(((0.0,), (0.1,), (3.0,), (3.1,), (0.2,), (3.2,)))
    analysis = cluster_phase_space(descriptors, geometric_rms_threshold=0.5)
    result = cluster_replica_convergence(analysis, ("a", "a", "a", "b", "b", "b"))
    assert result["schema"] == "matrix.cypher.cluster_replica_convergence.v1"
    assert len(result["population_fractions"]) == 2
    assert 0.0 <= result["pairwise_js_divergence_max"] <= 1.0


def test_solvent_permutation_rmsd_matches_swapped_molecules():
    from matrix_cypher import solvent_permutation_rmsd

    first = np.asarray(
        (
            ((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)),
            ((5.0, 0.0, 0.0), (5.0, 1.0, 0.0), (6.0, 0.0, 0.0)),
        )
    )
    second = first[::-1].copy()
    assert solvent_permutation_rmsd(first, second) < 1.0e-12
    assert solvent_permutation_rmsd(first, second, candidate_cutoff=10.0) < 1.0e-12


def test_cluster_boundary_scores_are_bounded_and_complete():
    from matrix_cypher import cluster_boundary_scores

    descriptors = np.asarray(((0.0, 0.0), (0.1, 0.0), (3.0, 3.0), (3.1, 3.0)))
    analysis = cluster_phase_space(descriptors, geometric_rms_threshold=0.5)
    result = cluster_boundary_scores(analysis, descriptors, neighbors=2)
    scores = np.asarray(result["boundary_score"])
    assert result["schema"] == "matrix.cypher.cluster_boundary.v1"
    assert scores.shape == (len(descriptors),)
    assert np.all((scores >= 0.0) & (scores <= 1.0))


def test_smooth_cluster_labels_removes_short_flicker_runs():
    from matrix_cypher import smooth_cluster_labels

    labels = np.asarray((0, 0, 1, 0, 0, 2, 2, 2))
    np.testing.assert_array_equal(
        smooth_cluster_labels(labels, minimum_run_length=2),
        np.asarray((0, 0, 0, 0, 0, 2, 2, 2)),
    )


def test_cluster_feature_importance_ranks_separating_descriptor():
    from matrix_cypher import cluster_feature_importance

    descriptors = np.asarray(((0.0, 0.0), (0.1, 0.2), (3.0, 0.0), (3.1, 0.2)))
    result = cluster_feature_importance(
        descriptors,
        np.asarray((0, 0, 1, 1)),
        feature_labels=("separating", "noise"),
    )
    assert result["schema"] == "matrix.cypher.cluster_feature_importance.v1"
    assert result["ranked_feature_labels"][0] == "separating"
    assert result["eta_squared"][0] > result["eta_squared"][1]


def test_cluster_bootstrap_diagnostics_is_seed_reproducible():
    from matrix_cypher import cluster_bootstrap_diagnostics

    descriptors = np.asarray(((0.0, 0.0), (0.1, 0.0), (3.0, 3.0), (3.1, 3.0)))
    analysis = cluster_phase_space(descriptors, geometric_rms_threshold=0.5)
    first = cluster_bootstrap_diagnostics(analysis, descriptors, repeats=20, random_seed=2)
    second = cluster_bootstrap_diagnostics(analysis, descriptors, repeats=20, random_seed=2)
    assert first == second
    assert first["schema"] == "matrix.cypher.cluster_bootstrap.v1"
    weighted = cluster_bootstrap_diagnostics(
        analysis,
        descriptors,
        repeats=10,
        random_seed=2,
        weights=np.asarray((1.0, 1.0, 3.0, 3.0)),
    )
    assert weighted["weighted"] is True


def test_cluster_transition_diagnostics_supports_reversible_implied_times():
    from matrix_cypher import cluster_transition_diagnostics

    result = cluster_transition_diagnostics(
        np.asarray((0, 0, 1, 1, 0, 1)),
        lag=1,
        reversible=True,
        time_step=0.5,
    )
    assert result["reversible"] is True
    assert result["time_step"] == 0.5
    assert isinstance(result["implied_times"], list)
    nonergodic = cluster_transition_diagnostics(np.asarray((0, 0, 1, 1)), lag=1)
    assert nonergodic["ergodic"] is False
    assert nonergodic["communicating_classes"] == [[0], [1]]


def test_streaming_cluster_accumulator_consumes_chunks():
    from matrix_cypher import StreamingClusterAccumulator

    descriptors = np.asarray(((0.0,), (0.1,), (3.0,), (3.1,)))
    accumulator = StreamingClusterAccumulator(geometric_rms_threshold=0.2)
    accumulator.update(descriptors[:2])
    accumulator.update(descriptors[2:])
    result = accumulator.finalize()
    assert result.populations.sum() == len(descriptors)
    assert len(result.populations) == 2


def test_cluster_weighted_populations_are_normalized_and_effective_size_reported():
    from matrix_cypher import cluster_weighted_populations

    descriptors = np.asarray(((0.0,), (0.1,), (3.0,), (3.1,)))
    analysis = cluster_phase_space(descriptors, geometric_rms_threshold=0.5)
    result = cluster_weighted_populations(analysis, np.asarray((1.0, 1.0, 3.0, 3.0)))
    assert result["schema"] == "matrix.cypher.cluster_weighted_populations.v1"
    assert np.isclose(sum(result["weighted_fractions"]), 1.0)
    assert result["effective_sample_size"] < 4.0


def test_streaming_accumulator_merge_is_order_independent():
    from matrix_cypher import StreamingClusterAccumulator

    first = np.asarray(((0.0,), (0.1,)))
    second = np.asarray(((3.0,), (3.1,)))
    left = StreamingClusterAccumulator(0.2)
    right = StreamingClusterAccumulator(0.2)
    left.update(first)
    right.update(second)
    left.merge(right)
    reverse_left = StreamingClusterAccumulator(0.2)
    reverse_right = StreamingClusterAccumulator(0.2)
    reverse_left.update(second)
    reverse_right.update(first)
    reverse_left.merge(reverse_right)
    np.testing.assert_array_equal(left.finalize().populations, reverse_left.finalize().populations)


def test_cluster_audit_report_records_label_changes():
    from matrix_cypher import cluster_audit_report

    descriptors = np.asarray(((0.0,), (0.1,), (3.0,), (3.1,)))
    analysis = cluster_phase_space(descriptors, geometric_rms_threshold=0.5)
    before = analysis.frame_labels.copy()
    after = before.copy()
    after[0] = 1 - before[0]
    result = cluster_audit_report(
        analysis,
        labels_before=before,
        labels_after=after,
        operations=("smooth_cluster_labels",),
    )
    assert result["schema"] == "matrix.cypher.cluster_audit.v1"
    assert result["changed_frame_indices"] == [0]


def test_cluster_feature_importance_bootstrap_reports_rank_stability():
    from matrix_cypher import cluster_feature_importance_bootstrap

    descriptors = np.asarray(((0.0, 0.0), (0.1, 0.2), (3.0, 0.0), (3.1, 0.2)))
    result = cluster_feature_importance_bootstrap(
        descriptors,
        np.asarray((0, 0, 1, 1)),
        feature_labels=("separating", "noise"),
        repeats=20,
        random_seed=3,
    )
    assert result["schema"] == "matrix.cypher.cluster_feature_importance_bootstrap.v1"
    assert result["ranked_feature_labels"][0] == "separating"
    assert result["rank_stability"][0] > 0.5


def test_smooth_cluster_labels_audited_reports_changed_frames():
    from matrix_cypher import smooth_cluster_labels_audited

    result = smooth_cluster_labels_audited(np.asarray((0, 0, 1, 0, 0)), minimum_run_length=2)
    assert result["schema"] == "matrix.cypher.temporal_smoothing_audit.v1"
    assert result["changed_frame_indices"] == [2]


def test_cluster_provenance_is_deterministic_and_seed_aware():
    from matrix_cypher import cluster_provenance

    descriptors = np.arange(12, dtype=float).reshape(4, 3)
    first = cluster_provenance(descriptors, geometric_rms_threshold=0.5)
    second = cluster_provenance(descriptors, geometric_rms_threshold=0.5)
    assert first == second
    assert first["schema"] == "matrix.cypher.cluster_provenance.v1"


def test_fast_clustering_final_centroid_pass_remains_linear_and_complete():
    descriptors = np.random.default_rng(4).normal(size=(200, 5))
    result = cluster_phase_space(
        descriptors,
        geometric_rms_threshold=1.0e-8,
        config=FastClusteringConfig(
            subset_size=8,
            maximum_iterations=1,
            random_seed=3,
        ),
    )
    assert result.populations.sum() == len(descriptors)
    assert np.unique(result.frame_labels).size == 8
    assert np.all(np.bincount(result.frame_labels) == result.populations)


def test_adaptive_phase_space_threshold_is_reported_and_can_be_frozen():
    descriptors = np.random.default_rng(91).normal(size=(40, 6))
    adaptive = cluster_phase_space(descriptors)
    from matrix_cypher import estimate_phase_space_threshold

    estimate = estimate_phase_space_threshold(descriptors)
    assert adaptive.geometric_rms_threshold is not None
    assert estimate["threshold"] == adaptive.geometric_rms_threshold
    assert estimate["sample_size"] == 40
    frozen = cluster_phase_space(
        descriptors,
        geometric_rms_threshold=adaptive.geometric_rms_threshold,
    )
    assert frozen.geometric_rms_threshold == adaptive.geometric_rms_threshold


def test_weighted_intra_cluster_cutoff_is_additive_and_deterministic():
    from matrix_cypher import estimate_intra_cluster_rms_cutoff

    descriptors = np.asarray(((0.0, 0.0), (0.1, 0.0), (3.0, 3.0), (3.2, 3.0)))
    first = estimate_intra_cluster_rms_cutoff(
        descriptors,
        ((0, 1), (2, 3)),
        base_cutoff=0.2,
    )
    second = estimate_intra_cluster_rms_cutoff(
        descriptors,
        ((0, 1), (2, 3)),
        base_cutoff=0.2,
    )
    assert first == second
    assert first["schema"] == "matrix.cypher.intra_cluster_cutoff.v1"
    assert first["cutoff"] >= 0.2


def test_seed_member_recheck_preserves_complete_partition():
    descriptors = np.asarray(
        ((0.0, 0.0), (0.02, 0.0), (0.04, 0.0), (0.9, 0.0), (3.0, 0.0), (3.02, 0.0))
    )
    result = cluster_phase_space(
        descriptors,
        geometric_rms_threshold=0.2,
        config=FastClusteringConfig(
            subset_size=8,
            random_seed=11,
            recheck_seed_members=True,
        ),
    )
    assert result.populations.sum() == len(descriptors)
    assert np.all(np.bincount(result.frame_labels) == result.populations)


def test_average_intercluster_merge_is_optional_and_partition_safe():
    descriptors = np.asarray(
        ((0.0, 0.0), (0.02, 0.0), (0.9, 0.0), (0.92, 0.0), (3.0, 0.0), (3.02, 0.0))
    )
    result = cluster_phase_space(
        descriptors,
        geometric_rms_threshold=0.05,
        config=FastClusteringConfig(
            subset_size=8,
            merge_rms_threshold=1.0,
            merge_by_average_rmsd=True,
        ),
    )
    assert result.populations.sum() == len(descriptors)
    assert np.unique(result.frame_labels).size == 2


def test_explicit_final_unassigned_pass_keeps_coverage_complete():
    descriptors = np.random.default_rng(12).normal(size=(64, 4))
    result = cluster_phase_space(
        descriptors,
        geometric_rms_threshold=1.0e-8,
        config=FastClusteringConfig(
            subset_size=8,
            maximum_iterations=1,
            final_unassigned_pass=True,
        ),
    )
    assert result.populations.sum() == len(descriptors)
    assert np.all(result.frame_labels >= 0)


def test_cypher_cli_writes_portable_cluster_archive(tmp_path):
    descriptors = np.vstack((np.zeros((12, 3)), np.full((12, 3), 3.0)))
    input_path = tmp_path / "descriptors.npy"
    output_path = tmp_path / "clusters.npz"
    np.save(input_path, descriptors)
    assert (
        main(
            (
                "cluster",
                str(input_path),
                str(output_path),
                "--rms-threshold",
                "0.1",
                "--subset-size",
                "8",
            )
        )
        == 0
    )
    with np.load(output_path) as result:
        assert result["populations"].tolist() == [12, 12]
        assert result["representative_frame_indices"].shape == (2,)


def test_sentinel_compatibility_export_uses_cypher_backend():
    from matrix_sentinel import cluster_phase_space as sentinel_cluster_phase_space

    assert sentinel_cluster_phase_space is cluster_phase_space


def test_cypher_clusters_ga_mc_and_md_with_one_mixed_coordinate_contract():
    from matrix_cypher import cluster_exploration_samples, mixed_coordinate_embedding

    values = np.asarray(
        [
            [-np.pi + 0.02, 0.10, 0.00, 0.00, 0.00],
            [np.pi - 0.02, 0.12, 0.01, 0.00, 0.00],
            [0.00, 0.85, 0.00, 0.00, np.pi / 2.0],
            [0.03, 0.82, 0.00, 0.00, np.pi / 2.0 + 0.02],
        ]
    )
    bounds = [
        [-np.pi, np.pi],
        [0.0, 1.0],
        [-np.pi, np.pi],
        [-np.pi, np.pi],
        [-np.pi, np.pi],
    ]
    descriptor = mixed_coordinate_embedding(
        values,
        bounds,
        periodic_indices=(0,),
        rotation_blocks=((2, 3, 4),),
    )
    objectives = np.asarray(
        [[0.0, 2.0], [0.2, 1.8], [1.0, 0.0], [0.9, 0.1]]
    )

    assert np.linalg.norm(descriptor[0] - descriptor[1]) < 0.1
    for sampler in ("GENETIC_ALGORITHM", "MONTE_CARLO", "MOLECULAR_DYNAMICS"):
        result = cluster_exploration_samples(
            values,
            bounds,
            [0.0, 0.2, 1.0, 0.9],
            sampler=sampler,
            objectives=objectives,
            periodic_indices=(0,),
            rotation_blocks=((2, 3, 4),),
            geometric_rms_threshold=0.08,
            maximum_representatives=4,
        )
        assert result.sampler == sampler
        assert set(result.objective_extreme_indices) == {0, 2}
        assert set(result.objective_extreme_indices).issubset(
            set(result.selected_sample_indices)
        )


def test_cypher_optimized_minimum_retention_policies_are_alternatives(tmp_path):
    from matrix_cypher import reduce_optimized_structure_records

    molecule = tmp_path / "diatom.xyz"
    molecule.write_text("2\ndiatom\nH 0 0 0\nH 0.7 0 0\n", encoding="utf-8")
    records = [
        {
            "point_id": f"minimum-{index}",
            "elements": ["H", "H"],
            "coordinates_angstrom": [[0.0, 0.0, 0.0], [distance, 0.0, 0.0]],
            "physical_energy_hartree": -10.0 + energy,
        }
        for index, (distance, energy) in enumerate(
            ((0.7, 0.0), (1.3, 0.001), (2.0, 0.010))
        )
    ]
    molecules = [{"xyz_path": str(molecule), "count": 1}]

    by_count = reduce_optimized_structure_records(
        records,
        molecules,
        rmsd_threshold_angstrom=0.20,
        maximum_minima=2,
    )
    by_window = reduce_optimized_structure_records(
        records,
        molecules,
        rmsd_threshold_angstrom=0.20,
        relative_energy_window=0.002,
    )

    assert [item["point_id"] for item in by_count.records] == [
        "minimum-0",
        "minimum-1",
    ]
    assert [item["point_id"] for item in by_window.records] == [
        "minimum-0",
        "minimum-1",
    ]
    with pytest.raises(ValueError, match="alternative"):
        reduce_optimized_structure_records(
            records,
            molecules,
            maximum_minima=2,
            relative_energy_window=0.1,
        )


def test_cypher_hybrid_retention_preserves_experimental_pareto_and_signatures(
    tmp_path,
):
    from matrix_cypher import reduce_optimized_structure_records

    molecule = tmp_path / "probe.xyz"
    molecule.write_text("2\nprobe\nH 0 0 0\nH 0.7 0 0\n", encoding="utf-8")
    records = [
        {
            "point_id": f"minimum-{index}",
            "elements": ["H", "H"],
            "coordinates_angstrom": [[0.0, 0.0, 0.0], [distance, 0.0, 0.0]],
            "physical_energy_hartree": -10.0 + energy,
            "atomic_hbond_score": atomic,
            "ring_hbond_score": ring,
            "motif_signature": signature,
        }
        for index, (distance, energy, atomic, ring, signature) in enumerate(
            (
                (0.70, 0.000, 0.1, 0.0, "plain"),
                (1.20, 0.002, 2.0, 0.0, "atomic"),
                (1.80, 0.010, 0.0, 2.0, "ring"),
                (2.50, 0.020, 0.2, 0.2, "plain"),
            )
        )
    ]

    result = reduce_optimized_structure_records(
        records,
        [{"xyz_path": str(molecule), "count": 1}],
        rmsd_threshold_angstrom=0.20,
        maximum_minima=1,
        retention_policy="hybrid",
        experimental_feature_keys=("atomic_hbond_score", "ring_hbond_score"),
        experimental_signature_keys=("motif_signature",),
    )

    assert [record["point_id"] for record in result.records] == [
        "minimum-0",
        "minimum-1",
        "minimum-2",
        "minimum-3",
    ]
    channels = {
        record["point_id"]: set(record["cypher_retention_channels"])
        for record in result.records
    }
    assert "thermodynamic" in channels["minimum-0"]
    assert "feature-extreme" in channels["minimum-1"]
    assert "feature-extreme" in channels["minimum-2"]
    assert "signature-representative" in channels["minimum-2"]
    assert "pareto-experimental" in channels["minimum-3"]


def test_cypher_experimental_signatures_partition_rmsd_families(tmp_path):
    from matrix_cypher import reduce_optimized_structure_records

    molecule = tmp_path / "probe.xyz"
    molecule.write_text("2\nprobe\nH 0 0 0\nH 0.7 0 0\n", encoding="utf-8")
    records = [
        {
            "point_id": "single-contact",
            "elements": ["H", "H"],
            "coordinates_angstrom": [[0.0, 0.0, 0.0], [0.70, 0.0, 0.0]],
            "physical_energy_hartree": -10.1,
            "motif_signature": "single",
        },
        {
            "point_id": "cyclic-double-contact",
            "elements": ["H", "H"],
            "coordinates_angstrom": [[0.0, 0.0, 0.0], [0.72, 0.0, 0.0]],
            "physical_energy_hartree": -10.0,
            "motif_signature": "cyclic",
        },
    ]

    result = reduce_optimized_structure_records(
        records,
        [{"xyz_path": str(molecule), "count": 1}],
        rmsd_threshold_angstrom=0.20,
        maximum_minima=1,
        retention_policy="hybrid",
        experimental_signature_keys=("motif_signature",),
    )

    assert [record["point_id"] for record in result.records] == [
        "single-contact",
        "cyclic-double-contact",
    ]


def test_cypher_experimental_retention_requires_declared_descriptors(tmp_path):
    from matrix_cypher import reduce_optimized_structure_records

    molecule = tmp_path / "probe.xyz"
    molecule.write_text("2\nprobe\nH 0 0 0\nH 0.7 0 0\n", encoding="utf-8")
    records = [
        {
            "elements": ["H", "H"],
            "coordinates_angstrom": [[0.0, 0.0, 0.0], [0.7, 0.0, 0.0]],
            "physical_energy_hartree": -1.0,
        },
        {
            "elements": ["H", "H"],
            "coordinates_angstrom": [[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]],
            "physical_energy_hartree": -0.9,
        },
    ]

    with pytest.raises(ValueError, match="needs feature or signature"):
        reduce_optimized_structure_records(
            records,
            [{"xyz_path": str(molecule), "count": 1}],
            retention_policy="pareto-experimental",
        )


def test_cypher_exchangeable_pose_embedding_ignores_solvent_labels():
    from matrix_cypher import mixed_coordinate_embedding

    first = np.asarray(
        [
            1.0,
            2.0,
            3.0,
            0.1,
            0.2,
            0.3,
            -2.0,
            1.0,
            0.5,
            -0.2,
            0.4,
            0.1,
        ]
    )
    swapped = np.concatenate((first[6:12], first[0:6]))
    values = np.vstack((first, swapped))
    bounds = np.tile(np.asarray(((-5.0, 5.0),)), (12, 1))
    rotations = ((3, 4, 5), (9, 10, 11))
    poses = ((0, 1, 2, 3, 4, 5), (6, 7, 8, 9, 10, 11))

    labeled = mixed_coordinate_embedding(
        values,
        bounds,
        rotation_blocks=rotations,
    )
    exchangeable = mixed_coordinate_embedding(
        values,
        bounds,
        rotation_blocks=rotations,
        exchangeable_pose_groups=(poses,),
    )

    assert not np.allclose(labeled[0], labeled[1])
    np.testing.assert_allclose(exchangeable[0], exchangeable[1], atol=1.0e-14)


def test_cypher_fills_a_limited_budget_by_energy_and_geometry():
    from matrix_cypher import cluster_exploration_samples

    values = np.asarray([[0.9], [0.1], [0.5]])
    result = cluster_exploration_samples(
        values,
        ((0.0, 1.0),),
        (3.0, 1.0, 2.0),
        sampler="GENETIC_ALGORITHM",
        geometric_rms_threshold=0.01,
        maximum_representatives=2,
    )

    assert result.selected_sample_indices[0] == 1
    assert set(result.selected_sample_indices) == {0, 1}


def test_static_umbrella_reweighting_is_normalized_and_reports_overlap():
    bias = np.asarray((0.0, 0.001, 0.002, 0.003))
    result = static_bias_reweighting(bias, temperature_kelvin=300.0)
    expected = np.exp(
        bias / (3.1668115634556e-6 * 300.0)
        - np.max(bias / (3.1668115634556e-6 * 300.0))
    )
    expected /= np.sum(expected)
    np.testing.assert_allclose(result.normalized_weights, expected)
    assert np.sum(result.normalized_weights) == pytest.approx(1.0)
    assert 1.0 <= result.effective_sample_size <= len(bias)
    assert result.effective_sample_fraction == pytest.approx(
        result.effective_sample_size / len(bias)
    )


def test_wham_recovers_a_harmonic_reference_from_overlapping_windows():
    rng = np.random.default_rng(20260727)
    temperature = 300.0
    thermal = 3.1668115634556e-6 * temperature
    physical_force = 0.004
    umbrella_force = 0.010
    centers = np.asarray((-0.8, 0.0, 0.8))
    combined_force = physical_force + umbrella_force
    windows = tuple(
        rng.normal(
            umbrella_force * center / combined_force,
            np.sqrt(thermal / combined_force),
            size=40_000,
        )
        for center in centers
    )
    result = umbrella_wham(
        windows,
        centers=centers,
        force_constants_hartree=np.full(3, umbrella_force),
        temperature_kelvin=temperature,
        bin_edges=np.linspace(-1.8, 1.8, 121),
    )
    assert result.converged
    active = result.probability > 5.0e-5
    expected = 0.5 * physical_force * result.bin_centers[active] ** 2
    expected -= np.min(expected)
    observed = result.free_energy_hartree[active]
    observed -= np.min(observed)
    assert np.sqrt(np.mean((observed - expected) ** 2)) < 2.5e-4


def test_wham_diagnostics_report_window_overlap_without_changing_result():
    from matrix_cypher import wham_diagnostics

    result = umbrella_wham(
        ((-0.1, 0.0, 0.1), (0.0, 0.1, 0.2)),
        centers=(-0.05, 0.15),
        force_constants_hartree=(0.01, 0.01),
        temperature_kelvin=300.0,
        bin_edges=(-0.5, -0.1, 0.1, 0.5),
    )
    diagnostics = wham_diagnostics(result)
    assert diagnostics["schema"] == "matrix.cypher.wham_diagnostics.v1"
    assert diagnostics["active_bin_count"] == 2
    assert diagnostics["overlap_matrix"].shape == (2, 2)


def test_wham_optional_fail_closed_mode_preserves_default_diagnostics():
    with pytest.raises(RuntimeError, match="WHAM did not converge"):
        umbrella_wham(
            ((-0.1, 0.0, 0.1), (0.0, 0.1, 0.2)),
            centers=(-0.05, 0.15),
            force_constants_hartree=(0.01, 0.01),
            temperature_kelvin=300.0,
            bin_edges=(-0.5, -0.1, 0.1, 0.5),
            maximum_iterations=1,
            tolerance=1.0e-30,
            require_converged=True,
        )


def test_well_tempered_free_energy_is_explicitly_asymptotic():
    bias = np.asarray((0.0, 0.2, 0.5))
    result = well_tempered_asymptotic_free_energy(bias, bias_factor=6.0)
    expected = -6.0 * bias / 5.0
    expected -= np.min(expected)
    np.testing.assert_allclose(result, expected)


def test_cypher_loads_and_reweights_a_named_mifune_trajectory(tmp_path):
    trajectory_path = tmp_path / "trajectory.npz"
    output_path = tmp_path / "reweighted.npz"
    np.savez_compressed(
        trajectory_path,
        schema=np.asarray("matrix.mifune.trajectory.v1"),
        sampler=np.asarray("MOLECULAR_DYNAMICS"),
        frames_bohr=np.zeros((3, 2, 3)),
        sample_steps=np.asarray((10, 20, 30)),
        collective_variable_names=np.asarray(("distance",), dtype="U"),
        collective_variable_values=np.asarray(((1.0,), (1.1,), (1.2,))),
        physical_energy_hartree=np.asarray((-1.0, -0.9, -0.8)),
        bias_energy_hartree=np.asarray((0.0, 0.001, 0.002)),
    )
    trajectory = load_enhanced_sampling_trajectory(trajectory_path)
    np.testing.assert_allclose(trajectory.variable("distance"), (1.0, 1.1, 1.2))
    assert trajectory.sample_steps.tolist() == [10, 20, 30]
    assert (
        main(
            (
                "umbrella-reweight",
                str(trajectory_path),
                str(output_path),
                "--temperature",
                "300",
            )
        )
        == 0
    )
    with np.load(output_path, allow_pickle=False) as archive:
        assert archive["schema"].item() == "matrix.cypher.umbrella_reweighting.v1"
        assert np.sum(archive["normalized_weights"]) == pytest.approx(1.0)


def test_local_solvent_analysis_chunking_is_exact():
    from matrix_cypher import (
        solute_solvent_distance_descriptors,
        solute_solvent_hydrogen_bond_membership,
    )

    rng = np.random.default_rng(20260726)
    solute = rng.normal(size=(7, 3))
    solvent = rng.normal(size=(9, 12, 3, 3))
    solvent[:, :, 1:, :] = (
        solvent[:, :, :1, :]
        + 0.4 * rng.normal(size=(9, 12, 2, 3))
    )
    descriptor_arguments = {
        "solute_sites": (0, 2, 4),
        "neighbors_per_site": 5,
    }
    np.testing.assert_array_equal(
        solute_solvent_distance_descriptors(
            solute,
            solvent,
            frame_chunk_size=1,
            **descriptor_arguments,
        ),
        solute_solvent_distance_descriptors(
            solute,
            solvent,
            frame_chunk_size=7,
            **descriptor_arguments,
        ),
    )
    membership_arguments = {
        "solute_acceptor_sites": (0, 2),
        "solute_donor_pairs": ((3, 4),),
    }
    one = solute_solvent_hydrogen_bond_membership(
        solute,
        solvent,
        frame_chunk_size=1,
        **membership_arguments,
    )
    many = solute_solvent_hydrogen_bond_membership(
        solute,
        solvent,
        frame_chunk_size=7,
        **membership_arguments,
    )
    np.testing.assert_array_equal(
        one.feature_membership,
        many.feature_membership,
    )
