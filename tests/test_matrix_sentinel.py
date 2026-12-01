from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from matrix_sentinel import (
    aromatic_ring_hydrogen_bond_interactions,
    automatic_hydrogen_pi_interactions,
    complementary_hydrogen_bond_motifs,
    halogen_bond_interaction_score,
    ClusterConstraint,
    GeneticObjective,
    GeneticCoordinateSpec,
    GeneticStrategy,
    MonteCarloStrategy,
    PointEvaluation,
    ProposalBlock,
    RadialConstraint,
    SequentialScanStrategy,
    WangLandauStrategy,
    run_protocol_cycle,
    effective_sample_size,
    incremental_block_population,
    integrated_autocorrelation_time,
    InteractionOrientationSite,
    interaction_orientation_signature,
    interaction_orientation_strata,
    metropolis_correction_from_log_acceptance,
    molecular_integrity_report,
    multiple_try_log_acceptance,
    multiple_try_selection,
    orientation_migration,
    orientation_stratified_population,
    pi_center_hydrogen_bond_interactions,
    replica_exchange_decision,
    write_genetic_solvent_archive,
    coordinate_specs_from_contract,
    coordinate_mode_from_specs,
    directional_pose_seeds,
    recommend_genetic_search,
    COORDINATE_MODE_INTERMOLECULAR_RIGID,
    COORDINATE_MODE_INTRAMOLECULAR_PUCKERING,
    COORDINATE_MODE_INTRAMOLECULAR_STAGED,
    COORDINATE_MODE_INTRAMOLECULAR_TORSIONAL,
)
from matrix_sentinel.driver import _evaluations_from_request
from matrix_sentinel.archive import conformer_rmsd, update_objective_archives
from matrix_sentinel.features import (
    feature_constraint_violation,
    feature_objective_hartree,
)
from matrix_sentinel.refinement import (
    refine_conformer_archive_xtb,
    select_exploration_candidates,
)
from matrix_sentinel.strategies import strategy_from_config


def test_sequential_strategy_batches_in_declared_order():
    strategy = SequentialScanStrategy(((0.0,), (0.1,), (0.2,)), batch_size=2)
    assert [point.values for point in strategy.propose()] == [(0.0,), (0.1,)]
    assert not strategy.complete
    assert [point.values for point in strategy.propose()] == [(0.2,)]
    assert strategy.complete


def test_genetic_strategy_is_bounded_and_restarts_deterministically():
    strategy = GeneticStrategy(((-1.0, 1.0),), population_size=4, generations=2, seed=7)
    first = strategy.propose()
    assert all(-1.0 <= point.values[0] <= 1.0 for point in first)
    strategy.update(PointEvaluation(point.point_id, point.values[0] ** 2) for point in first)
    state = strategy.state_dict()
    second = strategy.propose()
    restored = GeneticStrategy(((-1.0, 1.0),), population_size=4, generations=2, seed=999)
    restored.load_state_dict(state)
    assert restored.propose() == second


def test_pi_orientation_basins_are_rigid_covariant_and_azimuthally_distinct():
    solute = np.asarray(
        [
            [-0.67, 0.0, 0.0],
            [0.67, 0.0, 0.0],
            [-1.20, 0.95, 0.0],
            [1.20, -0.95, 0.0],
        ]
    )
    site = InteractionOrientationSite(
        "alkene-pi",
        "pi-bond",
        (0, 1),
        frame_atom_indices=(2, 3),
        azimuth_sectors=8,
        approach_distance_angstrom=2.3,
    )
    first = interaction_orientation_signature(
        np.vstack((solute, [[0.0, 2.2, 0.0]])),
        (site,),
        ((4,),),
    )
    second = interaction_orientation_signature(
        np.vstack((solute, [[0.0, 0.0, 2.2]])),
        (site,),
        ((4,),),
    )
    assert first != second

    strata = interaction_orientation_strata(
        solute,
        site,
        occluder_radii_angstrom=np.zeros(len(solute)),
        probe_radius_angstrom=0.0,
    )
    assert {stratum.face for stratum in strata} == {-1, 1}

    rotation = np.asarray(
        [
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    rotated = np.vstack((solute, [[0.0, 2.2, 0.0]])) @ rotation.T
    assert interaction_orientation_signature(
        rotated,
        (site,),
        ((4,),),
    ) == first


def test_directional_pose_seeds_accept_an_arbitrary_nonwater_fragment():
    fixed = np.asarray(
        [
            [-0.67, 0.0, 0.0],
            [0.67, 0.0, 0.0],
            [-1.20, 0.95, 0.0],
        ]
    )
    moving = np.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 1.3]])
    site = InteractionOrientationSite(
        "pi",
        "pi-bond",
        (0, 1),
        frame_atom_indices=(2,),
        azimuth_sectors=6,
    )
    seeds = directional_pose_seeds(
        fixed,
        site,
        moving,
        moving_direction_origin_index=0,
        moving_anchor_index=1,
        probe_radius_angstrom=0.0,
    )
    assert len(seeds) == 12
    assert len({seed.basin_label for seed in seeds}) == 12
    for seed in seeds:
        rotation = np.asarray(seed.rotation_matrix)
        assert rotation.T @ rotation == pytest.approx(np.eye(3), abs=1.0e-12)


def test_ring_orientation_strata_cover_both_faces_and_apply_symmetry():
    ring = np.asarray(
        [
            [np.cos(angle), np.sin(angle), 0.0]
            for angle in np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
        ]
    )
    site = InteractionOrientationSite(
        "arene",
        "ring",
        tuple(range(6)),
        azimuth_sectors=12,
        azimuth_symmetry_number=6,
        polar_sectors=2,
    )
    strata = interaction_orientation_strata(
        ring,
        site,
        occluder_radii_angstrom=np.zeros(6),
        probe_radius_angstrom=0.0,
    )
    assert {stratum.face for stratum in strata} == {-1, 1}
    assert {stratum.azimuth_sector for stratum in strata} == {0, 1}
    assert len({stratum.label for stratum in strata}) == 8


def test_terminal_atomic_site_uses_surrounding_geometry_for_azimuth_frame():
    coordinates = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.2, 0.0, 0.0],
            [1.8, 1.0, 0.0],
            [0.0, 2.0, 0.0],
        ]
    )
    site = InteractionOrientationSite(
        "terminal-acceptor",
        "atom",
        (0,),
        frame_atom_indices=(1,),
        azimuth_sectors=6,
        polar_sectors=2,
    )
    signature = interaction_orientation_signature(
        coordinates,
        (site,),
        ((3,),),
    )
    assert signature.startswith("terminal-acceptor:")


def test_fragment_orientation_signature_is_permutation_invariant():
    solute = np.asarray(
        [
            [-0.7, 0.0, 0.0],
            [0.7, 0.0, 0.0],
            [-1.2, 1.0, 0.0],
        ]
    )
    geometry = np.vstack(
        (
            solute,
            [[0.0, 2.2, 0.0], [0.0, 2.8, 0.2]],
            [[0.0, 0.0, 2.2], [0.2, 0.0, 2.8]],
        )
    )
    site = InteractionOrientationSite(
        "pi",
        "pi-bond",
        (0, 1),
        frame_atom_indices=(2,),
    )
    forward = interaction_orientation_signature(
        geometry, (site,), ((3, 4), (5, 6))
    )
    reverse = interaction_orientation_signature(
        geometry, (site,), ((5, 6), (3, 4))
    )
    assert forward == reverse
    assert "|" in forward


def test_directional_feature_batch_matches_scalar_at_pareto_resolution():
    from matrix_sentinel import (
        GeneticObjective,
        PointEvaluation,
        feature_objective_hartree,
        feature_objective_hartree_batch,
    )

    rng = np.random.default_rng(913)
    coordinates = rng.normal(size=(31, 6, 3))
    config = {
        "features": [{
            "name": "hb",
            "kind": "hydrogen-bond-network",
            "index_base": 0,
            "interactions": [
                {"donor": 0, "hydrogen": 1, "acceptor": 2},
                {"donor": 3, "hydrogen": 4, "acceptor": 5},
            ],
            "aggregation": "sum",
            "coefficient_kcal_mol": 0.0,
        }]
    }
    points = tuple(
        {"cartesian": {"coordinates_angstrom": row.tolist()}}
        for row in coordinates
    )
    scalar = tuple(feature_objective_hartree(point, config=config) for point in points)
    batch_energy, batch_features = feature_objective_hartree_batch(points, config=config)
    objective = GeneticObjective(
        "hb", source="feature:hb", sense="maximize", resolution=1.0e-10
    )
    for index, (energy, features) in enumerate(scalar):
        assert batch_energy[index] == pytest.approx(energy, abs=1.0e-15)
        left = PointEvaluation("scalar", energy, features=features)
        right = PointEvaluation(
            "batch", float(batch_energy[index]), features=batch_features[index]
        )
        assert objective.value(left) == objective.value(right)


def test_orientation_stratified_population_covers_basins_and_keeps_unguided_slots():
    candidates = np.arange(24, dtype=float).reshape(12, 2) / 24.0
    signatures = ("A", "A", "B", "B", "C", "C", *(["unassigned"] * 6))
    scores = np.linspace(1.0, 0.2, len(candidates))
    selected = orientation_stratified_population(
        candidates,
        signatures,
        scores,
        8,
        np.asarray(((0.0, 1.0), (0.0, 1.0))),
        np.random.default_rng(8),
        guided_fraction=0.75,
    )
    indices = [int(np.flatnonzero(np.all(candidates == row, axis=1))[0]) for row in selected]
    assert {"A", "B", "C"} <= {signatures[index] for index in indices}
    assert any(signatures[index] == "unassigned" for index in indices)


def test_molecular_integrity_is_solvent_independent_and_detects_transfer():
    elements = ("C", "H", "N", "H")
    reference = np.asarray(
        [[0.0, 0.0, 0.0], [1.09, 0.0, 0.0], [3.2, 0.0, 0.0], [4.21, 0.0, 0.0]]
    )
    candidate = reference.copy()
    candidate[1] = [2.25, 0.0, 0.0]
    report = molecular_integrity_report(
        elements,
        reference,
        candidate,
        ((0, 1), (2, 3)),
        fragment_atom_groups=((0, 1), (2, 3)),
    )
    assert not report.valid
    assert report.broken_bonds
    assert report.unexpected_interfragment_bonds
    assert orientation_migration("pi@F-p00-a00", "pi@F-p00-a01").status == "migrated"


def test_genetic_strategy_wraps_torsions_and_records_diagnostics():
    strategy = GeneticStrategy(
        ((-np.pi, np.pi), (-1.0, 1.0)),
        population_size=6,
        generations=2,
        mutation_scale=2.0,
        mutation_probability=1.0,
        periodic_indices=(0,),
        periodic_periods=(2.0 * np.pi,),
        seed=19,
    )
    first = strategy.propose()
    strategy.update(
        PointEvaluation(point.point_id, point.values[0] ** 2 + point.values[1] ** 2)
        for point in first
    )
    second = strategy.propose()

    assert all(-np.pi <= point.values[0] < np.pi for point in second)
    assert all(-1.0 <= point.values[1] <= 1.0 for point in second)
    assert strategy.best_values is not None
    assert len(strategy.generation_best_energy_hartree) == 1
    assert len(strategy.generation_diversity) == 1


def test_incremental_population_preserves_lineages_and_exploration():
    previous = np.arange(18, dtype=float).reshape(3, 6)
    additions = 100.0 + np.arange(24, dtype=float).reshape(4, 6)
    independent = 1000.0 + np.arange(96, dtype=float).reshape(8, 12)
    population = incremental_block_population(
        previous,
        additions,
        independent,
        8,
        np.random.default_rng(17),
        inherited_fraction=0.50,
    )

    inherited = [
        row
        for row in population
        if any(np.array_equal(row[:6], parent) for parent in previous)
    ]
    exploratory = [
        row
        for row in population
        if any(np.array_equal(row, candidate) for candidate in independent[:4])
    ]
    assert len(inherited) == 4
    assert len(exploratory) == 4


def test_incremental_population_accepts_pooled_medoid_multi_block_continuation():
    previous = np.arange(36, dtype=float).reshape(3, 12)
    additions = 100.0 + np.arange(48, dtype=float).reshape(4, 12)
    independent = 1000.0 + np.arange(192, dtype=float).reshape(8, 24)
    population = incremental_block_population(
        previous, additions, independent, 8, np.random.default_rng(23), inherited_fraction=0.5
    )
    assert population.shape == (8, 24)
    assert any(np.array_equal(row[:12], parent) for row in population for parent in previous)


def test_genetic_islands_evaluate_only_new_offspring_and_restart():
    strategy = GeneticStrategy(
        ((-np.pi, np.pi), (-1.0, 1.0)),
        population_size=4,
        offspring_size=2,
        generations=2,
        islands=2,
        migration_interval=1,
        migration_size=1,
        initialization="maximin",
        crossover_operator="mixed-sbx",
        periodic_indices=(0,),
        periodic_periods=(2.0 * np.pi,),
        seed=31,
    )
    initial = strategy.propose()
    assert len(initial) == 8
    strategy.update(
        PointEvaluation(point.point_id, sum(value * value for value in point.values))
        for point in initial
    )
    state = strategy.state_dict()
    offspring = strategy.propose()
    assert len(offspring) == 4
    assert strategy.migration_events

    restored = GeneticStrategy(
        ((-np.pi, np.pi), (-1.0, 1.0)),
        population_size=4,
        offspring_size=2,
        generations=2,
        islands=2,
        migration_interval=1,
        migration_size=1,
        periodic_indices=(0,),
        periodic_periods=(2.0 * np.pi,),
        seed=999,
    )
    restored.load_state_dict(state)
    assert restored.propose() == offspring


def test_coordinate_aware_genetic_preset_recognizes_sonic_pose_and_ring_metadata():
    specs = coordinate_specs_from_contract(
        {
            "variable_labels": ["tx", "ty", "tz", "rx", "ry", "rz", "pucker"],
            "variables": [
                {"name": "tx", "coordinate": "FTRANS:0", "block": "water"},
                {"name": "ty", "coordinate": "FTRANS:1", "block": "water"},
                {"name": "tz", "coordinate": "FTRANS:2", "block": "water"},
                {"name": "rx", "coordinate": "FROT:0", "block": "water"},
                {"name": "ry", "coordinate": "FROT:1", "block": "water"},
                {"name": "rz", "coordinate": "FROT:2", "block": "water"},
                {
                    "name": "pucker",
                    "family": "RING_PUCKER_COMPONENT",
                    "periodic": False,
                },
            ],
        }
    )
    preset = recommend_genetic_search(specs, objective_count=3)

    assert [spec.family for spec in specs[:3]] == ["fragment-translation"] * 3
    assert [spec.family for spec in specs[3:6]] == ["fragment-rotation"] * 3
    assert not any(spec.periodic for spec in specs[3:6])
    assert specs[-1].family == "ring"
    assert preset.profile == "coupled-pose"
    assert preset.population_size >= 32
    assert preset.coordinate_mode == "mixed"


def test_genetic_coordinate_modes_separate_torsions_from_ring_puckering():
    torsions = (
        GeneticCoordinateSpec("phi", coordinate="D:1", family="torsion", periodic=True),
    )
    rings = (
        GeneticCoordinateSpec("rpck1", coordinate="RPck1", family="ring"),
    )
    mode, stages = coordinate_mode_from_specs(torsions)
    assert mode == COORDINATE_MODE_INTRAMOLECULAR_TORSIONAL
    assert stages == (COORDINATE_MODE_INTRAMOLECULAR_TORSIONAL,)
    mode, stages = coordinate_mode_from_specs(rings)
    assert mode == COORDINATE_MODE_INTRAMOLECULAR_PUCKERING
    assert stages == (COORDINATE_MODE_INTRAMOLECULAR_PUCKERING,)
    mode, stages = coordinate_mode_from_specs(torsions + rings)
    assert mode == COORDINATE_MODE_INTRAMOLECULAR_STAGED
    assert stages == (
        COORDINATE_MODE_INTRAMOLECULAR_TORSIONAL,
        COORDINATE_MODE_INTRAMOLECULAR_PUCKERING,
    )
    pose = (
        GeneticCoordinateSpec("tx", family="fragment-translation"),
        GeneticCoordinateSpec("rx", family="fragment-rotation"),
    )
    mode, stages = coordinate_mode_from_specs(pose)
    assert mode == COORDINATE_MODE_INTERMOLECULAR_RIGID
    assert stages == ()
    strategy = GeneticStrategy(
        ((-1.0, 1.0),), coordinate_mode="intramolecular-torsional", generations=1
    )
    assert strategy.coordinate_mode == COORDINATE_MODE_INTRAMOLECULAR_TORSIONAL


def test_genetic_rotation_blocks_use_haar_initialization_and_so3_operators():
    strategy = GeneticStrategy(
        ((-np.pi, np.pi),) * 3,
        population_size=32,
        offspring_size=16,
        generations=2,
        initialization="maximin",
        crossover_operator="mixed-sbx",
        rotation_blocks=((0, 1, 2),),
        mutation_probability=1.0,
        seed=71,
    )
    initial = strategy.propose()
    initial_vectors = np.asarray([point.values for point in initial])
    assert np.all(np.linalg.norm(initial_vectors, axis=1) <= np.pi + 1.0e-12)
    assert np.linalg.norm(np.mean(initial_vectors, axis=0)) < 0.8

    strategy.update(
        PointEvaluation(point.point_id, float(np.dot(point.values, point.values)))
        for point in initial
    )
    offspring = strategy.propose()
    offspring_vectors = np.asarray([point.values for point in offspring])
    assert len(offspring) == 16
    assert np.all(np.isfinite(offspring_vectors))
    assert np.all(np.linalg.norm(offspring_vectors, axis=1) <= np.pi + 1.0e-10)


def test_genetic_rigid_pose_reset_and_collective_moves_restart():
    bounds = (
        ((-4.0, 4.0),) * 3
        + ((-np.pi, np.pi),) * 3
        + ((-4.0, 4.0),) * 3
        + ((-np.pi, np.pi),) * 3
    )
    keywords = {
        "population_size": 6,
        "offspring_size": 4,
        "generations": 2,
        "rotation_blocks": ((3, 4, 5), (9, 10, 11)),
        "rigid_pose_blocks": (
            (0, 1, 2, 3, 4, 5),
            (6, 7, 8, 9, 10, 11),
        ),
        "block_reset_probability": 1.0,
        "collective_pose_probability": 1.0,
        "collective_translation_scale": 0.1,
        "collective_rotation_scale": 0.2,
        "seed": 43,
    }
    strategy = GeneticStrategy(bounds, **keywords)
    initial = strategy.propose()
    strategy.update(
        PointEvaluation(point.point_id, sum(value * value for value in point.values))
        for point in initial
    )
    state = strategy.state_dict()
    offspring = strategy.propose()

    assert strategy.block_reset_events == 4
    assert strategy.collective_pose_events == 4
    assert all(
        low <= value <= high
        for point in offspring
        for value, (low, high) in zip(point.values, bounds, strict=True)
    )

    restored = GeneticStrategy(bounds, **{**keywords, "seed": 99})
    restored.load_state_dict(state)
    assert restored.block_reset_events == 4
    assert restored.collective_pose_events == 4
    assert restored.propose() == offspring


def test_rigid_pose_reset_recovers_a_disconnected_synthetic_basin():
    bounds = (
        ((-4.0, 4.0),) * 3
        + ((-np.pi, np.pi),) * 3
        + ((-4.0, 4.0),) * 3
        + ((-np.pi, np.pi),) * 3
    )
    common = {
        "population_size": 6,
        "offspring_size": 6,
        "generations": 3,
        "initial_population": np.zeros((6, 12)),
        "mutation_scale": 0.0,
        "mutation_probability": 0.0,
        "crossover_rate": 0.0,
        "rotation_blocks": ((3, 4, 5), (9, 10, 11)),
        "rigid_pose_blocks": (
            (0, 1, 2, 3, 4, 5),
            (6, 7, 8, 9, 10, 11),
        ),
        "seed": 59,
    }

    def run(reset_probability):
        strategy = GeneticStrategy(
            bounds,
            block_reset_probability=reset_probability,
            **common,
        )
        while not strategy.complete:
            proposals = strategy.propose()
            strategy.update(
                PointEvaluation(
                    point.point_id,
                    0.0
                    if point.values[0] > 1.0 or point.values[6] > 1.0
                    else 10.0,
                )
                for point in proposals
            )
        return strategy.best_energy_hartree

    assert run(0.0) == pytest.approx(10.0)
    assert run(1.0) == pytest.approx(0.0)


def test_genetic_strategy_builds_pareto_front_from_features_and_observables():
    strategy = GeneticStrategy(
        ((0.0, 3.0),),
        population_size=4,
        generations=1,
        objectives=(
            GeneticObjective(
                "energy",
                source="physical-energy",
                sense="minimize",
                scale=1.0,
                weight_min=0.2,
                weight_max=1.0,
            ),
            GeneticObjective(
                "hydrogen-bonds",
                source="feature:hbonds",
                sense="maximize",
                scale=1.0,
                weight_min=0.2,
                weight_max=1.0,
            ),
            GeneticObjective(
                "volume",
                source="observable:volume_angstrom3",
                sense="target",
                target=10.0,
                scale=2.0,
                weight_min=0.1,
                weight_max=0.5,
            ),
        ),
        initial_population=((0.0,), (1.0,), (2.0,), (3.0,)),
    )
    proposals = strategy.propose()
    records = (
        (0.0, 0.0, 10.0),
        (1.0, 1.0, 10.0),
        (2.0, 0.0, 14.0),
        (0.5, 0.2, 10.0),
    )
    strategy.update(
        PointEvaluation(
            point.point_id,
            energy,
            physical_energy_hartree=energy,
            features=(("hbonds", hbonds, 0.0),),
            observables=(("volume_angstrom3", volume),),
        )
        for point, (energy, hbonds, volume) in zip(
            proposals, records, strict=True
        )
    )

    assert strategy.generation_pareto_size == [3]
    assert strategy.pareto_values.shape == (3, 3)
    assert not np.any(np.isclose(strategy.pareto_population[:, 0], 2.0))


def test_genetic_constraint_dominance_excludes_boundary_violations():
    strategy = GeneticStrategy(
        ((0.0, 3.0),),
        population_size=4,
        generations=1,
        initial_population=((0.0,), (1.0,), (2.0,), (3.0,)),
    )
    proposals = strategy.propose()
    strategy.update(
        (
            PointEvaluation(proposals[0].point_id, 0.0),
            PointEvaluation(proposals[1].point_id, 1.0),
            PointEvaluation(
                proposals[2].point_id,
                -100.0,
                constraint_violation=0.1,
            ),
            PointEvaluation(
                proposals[3].point_id,
                -200.0,
                constraint_violation=0.2,
            ),
        )
    )
    assert strategy.best_values == (0.0,)
    assert np.all(strategy.pareto_population[:, 0] < 2.0)
    assert np.all(strategy.archive_population[:, 0] < 2.0)


def test_pareto_config_and_link_observables_are_normalized():
    strategy = strategy_from_config(
        {
            "strategy": "genetic",
            "bounds": [[-1.0, 1.0]],
            "population_size": 2,
            "generations": 1,
            "pareto_objectives": [
                {
                    "name": "energy",
                    "source": "physical-energy",
                    "sense": "minimize",
                    "weight_range": [0.2, 1.0],
                },
                {
                    "name": "dipole",
                    "source": "observable:dipole_magnitude_debye",
                    "sense": "maximize",
                    "scale": 2.0,
                },
            ],
        },
        (0.0,),
        variable_labels=("x",),
    )
    evaluations = _evaluations_from_request(
        {
            "points": [
                {
                    "point_id": "a",
                    "status": "completed",
                    "active_variables": {"values": [0.0]},
                    "cartesian": {"coordinates_angstrom": [[0.0, 0.0, 0.0]]},
                    "properties": {
                        "energy_hartree": -1.0,
                        "dipole_debye": [1.0, 2.0, 2.0],
                        "observables": {"cavity_volume_angstrom3": 100.0},
                    },
                }
            ]
        },
        config={},
    )

    assert isinstance(strategy, GeneticStrategy)
    assert strategy.objectives[1].weight_min == 1.0
    assert dict(evaluations[0].observables) == {
        "cavity_volume_angstrom3": 100.0,
        "dipole_magnitude_debye": 3.0,
        "dipole_x_debye": 1.0,
        "dipole_y_debye": 2.0,
        "dipole_z_debye": 2.0,
    }


def test_wang_landau_microcanonical_batch_restarts_deterministically():
    strategy = WangLandauStrategy(
        (0.0,),
        ((-1.0, 1.0),),
        energy_min_hartree=0.0,
        energy_max_hartree=2.0,
        energy_bins=8,
        steps=3,
        walkers=2,
        proposal_scale=0.2,
        seed=23,
    )
    initial = strategy.propose()
    strategy.update(
        PointEvaluation(point.point_id, point.values[0] ** 2 + 0.1)
        for point in initial
    )
    state = strategy.state_dict()
    trial = strategy.propose()

    restored = WangLandauStrategy(
        (0.0,),
        ((-1.0, 1.0),),
        energy_min_hartree=0.0,
        energy_max_hartree=2.0,
        energy_bins=8,
        steps=3,
        walkers=2,
        proposal_scale=0.2,
        seed=999,
    )
    restored.load_state_dict(state)

    assert restored.propose() == trial
    assert strategy.requested_properties == ("energy",)
    assert strategy.total_histogram.sum() == 2


def test_canonical_wang_landau_removes_boltzmann_weight_from_dos():
    temperature = 300.0
    strategy = WangLandauStrategy(
        (0.0,),
        ((-1.0, 1.0),),
        energy_min_hartree=-0.01,
        energy_max_hartree=0.01,
        energy_bins=4,
        ensemble="canonical",
        temperature_kelvin=temperature,
    )
    strategy.bias[0] = np.asarray((0.0, 0.2, 0.4, 0.6))
    beta = 1.0 / (3.166811563e-6 * temperature)
    expected = strategy.bias[0] + beta * strategy.energy_bin_centers_hartree
    expected -= expected[0]

    np.testing.assert_allclose(strategy.log_density_of_states, expected)


def test_wang_landau_one_over_t_schedule_avoids_error_saturation():
    strategy = WangLandauStrategy(
        (0.0,),
        ((-1.0, 1.0),),
        energy_min_hartree=0.0,
        energy_max_hartree=1.0,
        energy_bins=2,
        modification_schedule="one-over-t",
    )
    strategy._visit(0, 0)
    strategy._visit(0, 1)
    strategy._visit(0, 0)

    assert strategy.one_over_t_active[0]
    assert strategy.log_modification_factor[0] == pytest.approx(2.0 / 3.0)


def test_realized_genetic_population_is_readable_by_cyther(tmp_path):
    from matrix_cypher import load_sampling_trajectory

    output = tmp_path / "ga-solvent.npz"
    frames = np.zeros((2, 4, 5, 3, 3))
    energies = np.arange(8, dtype=float).reshape(2, 4)
    write_genetic_solvent_archive(
        output,
        frames_angstrom=frames,
        generation_energy_kcal_per_mol=energies,
        axes_angstrom=(8.0, 7.0, 6.0),
        temperature_kelvin=298.15,
    )

    trajectory = load_sampling_trajectory(output)
    assert trajectory.sampler == "GENETIC_ALGORITHM"
    assert trajectory.frames_angstrom.shape == (8, 5, 3, 3)
    np.testing.assert_array_equal(trajectory.energy_kcal_per_mol, energies.ravel())
    with np.load(output) as archive:
        assert archive["statistical_interpretation"].item() == (
            "OPTIMIZATION_POPULATION_NOT_CANONICAL"
)


def test_sentinel_public_facade_is_unique_and_resolvable() -> None:
    import matrix_sentinel

    assert len(matrix_sentinel.__all__) == len(set(matrix_sentinel.__all__))
    assert all(hasattr(matrix_sentinel, name) for name in matrix_sentinel.__all__)


def test_monte_carlo_tracks_acceptance_and_bounds():
    strategy = MonteCarloStrategy((0.0,), ((-1.0, 1.0),), walkers=2, steps=2, seed=3)
    initial = strategy.propose()
    strategy.update(PointEvaluation(point.point_id, 0.0) for point in initial)
    trial = strategy.propose()
    assert all(-1.0 <= point.values[0] <= 1.0 for point in trial)
    strategy.update(PointEvaluation(point.point_id, -0.1) for point in trial)
    assert strategy.complete
    assert strategy.acceptance_rate == 1.0


def test_completed_monte_carlo_checkpoint_can_extend_its_execution_horizon():
    strategy = MonteCarloStrategy(
        (0.0,),
        ((-1.0, 1.0),),
        walkers=1,
        steps=2,
        seed=31,
    )
    initial = strategy.propose()
    strategy.update((PointEvaluation(initial[0].point_id, 0.0),))
    trial = strategy.propose()
    strategy.update((PointEvaluation(trial[0].point_id, -0.1),))
    assert strategy.complete
    completed_state = strategy.state_dict()

    extended = MonteCarloStrategy(
        (0.0,),
        ((-1.0, 1.0),),
        walkers=1,
        steps=4,
        seed=999,
    )
    extended.load_state_dict(completed_state)

    assert not extended.complete
    assert extended.step == strategy.step
    assert extended.accepted == strategy.accepted
    assert extended.attempted == strategy.attempted
    assert extended.propose()


def test_force_biased_monte_carlo_requests_gradients_and_restarts():
    strategy = MonteCarloStrategy(
        (0.25,),
        ((-1.0, 1.0),),
        walkers=2,
        steps=3,
        temperature_hartree=0.01,
        proposal_scale=0.1,
        proposal="mala",
        seed=9,
    )
    assert strategy.requested_properties == ("energy", "gradient")
    initial = strategy.propose()
    strategy.update(
        PointEvaluation(
            point.point_id,
            0.5 * point.values[0] ** 2,
            (point.values[0],),
            point.values,
        )
        for point in initial
    )
    state = strategy.state_dict()
    trial = strategy.propose()

    restored = MonteCarloStrategy(
        (0.25,),
        ((-1.0, 1.0),),
        walkers=2,
        steps=3,
        temperature_hartree=0.01,
        proposal_scale=0.1,
        proposal="mala",
        seed=999,
    )
    restored.load_state_dict(state)
    assert restored.propose() == trial
    assert all(-1.0 <= point.values[0] <= 1.0 for point in trial)

    strategy.update(
        PointEvaluation(
            point.point_id,
            0.5 * point.values[0] ** 2,
            (point.values[0],),
            point.values,
        )
        for point in trial
    )
    assert np.all(np.isfinite(strategy.current))
    assert 0.0 <= strategy.acceptance_rate <= 1.0


def test_force_biased_monte_carlo_rejects_missing_gradient():
    strategy = MonteCarloStrategy(
        (0.0,),
        ((-1.0, 1.0),),
        proposal="mala",
    )
    initial = strategy.propose()
    with pytest.raises(ValueError, match="requires active-variable gradients"):
        strategy.update(PointEvaluation(point.point_id, 0.0) for point in initial)


def test_monte_carlo_bounds_may_be_displacements_from_reference():
    strategy = strategy_from_config(
        {
            "strategy": "monte-carlo",
            "bounds": [[-0.5, 0.5]],
            "bounds_are_displacements": True,
        },
        (3.0,),
    )

    assert isinstance(strategy, MonteCarloStrategy)
    assert strategy.bounds == pytest.approx(np.asarray(((2.5, 3.5),)))
    with pytest.raises(ValueError, match="reference must lie"):
        MonteCarloStrategy((3.0,), ((-0.5, 0.5),))


def test_centroid_distance_constraint_resolves_labels_and_hard_rejects():
    strategy = strategy_from_config(
        {
            "strategy": "monte-carlo",
            "proposal": "mala",
            "bounds": [[-2.0, 2.0], [-2.0, 2.0], [-2.0, 2.0]],
            "centroid_distance_constraints": [
                {
                    "variables": ["tx", "ty", "tz"],
                    "minimum": 0.25,
                    "maximum": 0.6,
                }
            ],
            "proposal_scale": 0.5,
            "temperature_hartree": 0.01,
            "seed": 3,
        },
        (0.5, 0.0, 0.0),
        variable_labels=("tx", "ty", "tz"),
    )
    assert isinstance(strategy, MonteCarloStrategy)
    assert strategy.radial_constraints == (RadialConstraint((0, 1, 2), 0.25, 0.6),)

    initial = strategy.propose()
    strategy.update(
        PointEvaluation(point.point_id, 0.0, (0.0, 0.0, 0.0), point.values) for point in initial
    )
    trial = strategy.propose()

    assert strategy.hard_rejected.tolist() == [True]
    assert trial[0].values == pytest.approx((0.5, 0.0, 0.0))
    strategy.update(
        (
            PointEvaluation(
                trial[0].point_id,
                0.0,
                (0.0, 0.0, 0.0),
                trial[0].values,
            ),
        )
    )
    assert strategy.constraint_rejections == 1
    assert strategy.accepted == 0


def test_centroid_distance_constraint_supports_two_mobile_fragments():
    constraint = RadialConstraint(
        (0, 1, 2),
        maximum=0.4,
        reference_indices=(3, 4, 5),
    )

    assert constraint.contains(np.asarray([0.5, 0.0, 0.0, 0.2, 0.0, 0.0]))
    assert not constraint.contains(np.asarray([0.8, 0.0, 0.0, 0.2, 0.0, 0.0]))


def test_monte_carlo_accepts_explicit_diverse_initial_walkers():
    strategy = MonteCarloStrategy(
        (0.0,),
        ((-1.0, 1.0),),
        walkers=2,
        initial_points=((-0.5,), (0.5,)),
    )

    assert [point.values for point in strategy.propose()] == [(-0.5,), (0.5,)]


def test_monte_carlo_adapts_scale_only_during_finite_warmup():
    strategy = MonteCarloStrategy(
        (0.0,),
        ((-1.0, 1.0),),
        steps=4,
        proposal_scale=0.1,
        warmup_steps=1,
        target_acceptance=0.5,
        adaptation_rate=0.2,
        seed=5,
    )
    initial = strategy.propose()
    strategy.update((PointEvaluation(initial[0].point_id, 0.0),))
    first_trial = strategy.propose()
    strategy.update((PointEvaluation(first_trial[0].point_id, -1.0),))
    adapted = strategy.proposal_scale
    second_trial = strategy.propose()
    strategy.update((PointEvaluation(second_trial[0].point_id, -2.0),))

    assert adapted > 0.1
    assert strategy.proposal_scale == pytest.approx(adapted)
    restored = MonteCarloStrategy((0.0,), ((-1.0, 1.0),))
    restored.load_state_dict(strategy.state_dict())
    assert restored.proposal_scale == pytest.approx(adapted)


def test_pooled_block_adaptation_and_esjd_are_shared_but_resolved():
    strategy = MonteCarloStrategy(
        (0.0, 0.0),
        ((-2.0, 2.0), (-2.0, 2.0)),
        steps=3,
        proposal="blocked",
        proposal_blocks=(
            ProposalBlock(
                "left",
                (0,),
                scale=0.1,
                adaptation_group="translation",
            ),
            ProposalBlock(
                "right",
                (1,),
                scale=0.2,
                adaptation_group="translation",
            ),
        ),
        warmup_steps=2,
        seed=4,
    )
    initial = strategy.propose()
    strategy.update((PointEvaluation(initial[0].point_id, 0.0),))
    proposal = strategy.propose()
    strategy.update((PointEvaluation(proposal[0].point_id, -1.0),))
    assert strategy.block_scales[0] == pytest.approx(strategy.block_scales[1])
    assert np.sum(strategy.block_translation_esjd) > 0.0


def test_native_array_proposals_avoid_python_tuple_materialization():
    strategy = MonteCarloStrategy(
        np.zeros(6000),
        np.tile(np.asarray((-1.0, 1.0)), (6000, 1)),
        proposal="blocked",
        proposal_blocks=(
            ProposalBlock("local", (345,), scale=0.1),
        ),
        seed=41,
    )
    proposals = strategy.propose_arrays()
    assert len(proposals) == 1
    point_id, values = proposals[0]
    assert isinstance(values, np.ndarray)
    assert values.shape == (6000,)
    strategy.update((PointEvaluation(point_id, 0.0),))


def test_multiple_try_helpers_preserve_aggregate_metropolis_ratio():
    rng = np.random.default_rng(5)
    forward = np.log(np.asarray((1.0, 2.0, 3.0)))
    reverse = np.log(np.asarray((2.0, 2.0, 2.0)))
    selection = multiple_try_selection(forward, reverse, rng=rng)
    assert 0 <= selection.selected_index < 3
    assert selection.log_acceptance_ratio == pytest.approx(0.0)
    assert multiple_try_log_acceptance(forward, reverse) == pytest.approx(0.0)
    correction = metropolis_correction_from_log_acceptance(
        -0.3,
        current_energy=-10.0,
        proposed_energy=-9.5,
        temperature=0.5,
    )
    assert correction == pytest.approx(0.7)


def test_replica_exchange_uses_canonical_adjacent_swap_ratio():
    favorable = replica_exchange_decision(
        np.asarray((10.0, 0.0, 5.0)),
        np.asarray((1.0, 2.0, 4.0)),
        parity=0,
        rng=np.random.default_rng(1),
    )
    assert favorable.permutation.tolist() == [1, 0, 2]
    assert favorable.accepted_pairs.tolist() == [True]


def test_effective_sample_size_detects_correlated_trace():
    rng = np.random.default_rng(9)
    independent = rng.normal(size=2048)
    correlated = np.cumsum(rng.normal(size=2048))
    assert integrated_autocorrelation_time(independent) < 3.0
    assert effective_sample_size(correlated) < effective_sample_size(independent)


@pytest.mark.parametrize(
    ("block", "reference", "bounds"),
    [
        (ProposalBlock("bond", (0,), "linear", 0.1), (1.0,), ((0.5, 2.0),)),
        (
            ProposalBlock("torsion", (0,), "periodic", 0.4),
            (3.0,),
            ((-np.pi, np.pi),),
        ),
        (ProposalBlock("radius", (0,), "log", 0.2), (1.0,), ((0.1, 10.0),)),
        (
            ProposalBlock("orientation", (0, 1, 2), "rotation", 0.1),
            (0.0, 0.0, 0.0),
            ((-np.pi, np.pi),) * 3,
        ),
    ],
)
def test_blocked_monte_carlo_supports_coordinate_specific_moves(block, reference, bounds):
    strategy = MonteCarloStrategy(
        reference,
        bounds,
        steps=2,
        proposal="blocked",
        proposal_blocks=(block,),
        seed=11,
    )
    assert strategy.requested_properties == ("energy",)
    initial = strategy.propose()
    strategy.update((PointEvaluation(initial[0].point_id, 0.0),))
    trial = strategy.propose()

    assert strategy._position_is_feasible(np.asarray(trial[0].values))
    strategy.update((PointEvaluation(trial[0].point_id, -1.0),))
    assert strategy.block_attempted.tolist() == [1]
    assert strategy.block_accepted.tolist() == [1]


def test_blocked_monte_carlo_adapts_each_block_and_restarts():
    strategy = MonteCarloStrategy(
        (0.0, 0.0),
        ((-1.0, 1.0), (-1.0, 1.0)),
        steps=3,
        walkers=2,
        proposal="blocked",
        proposal_blocks=(
            ProposalBlock("first", (0,), scale=0.1, weight=1.0),
            ProposalBlock("second", (1,), scale=0.2, weight=1.0),
        ),
        warmup_steps=1,
        adaptation_rate=0.2,
        seed=3,
    )
    initial = strategy.propose()
    strategy.update(PointEvaluation(point.point_id, 0.0) for point in initial)
    trial = strategy.propose()
    strategy.update(PointEvaluation(point.point_id, -1.0) for point in trial)

    assert np.sum(strategy.block_attempted) == 2
    assert np.any(strategy.block_scales != pytest.approx((0.1, 0.2)))
    restored = MonteCarloStrategy(
        (0.0, 0.0),
        ((-1.0, 1.0), (-1.0, 1.0)),
        walkers=2,
        proposal="blocked",
        proposal_blocks=(
            ProposalBlock("first", (0,), scale=0.1),
            ProposalBlock("second", (1,), scale=0.2),
        ),
    )
    restored.load_state_dict(strategy.state_dict())
    assert restored.block_scales == pytest.approx(strategy.block_scales)


def test_replica_exchange_swaps_configurations_without_gradients():
    strategy = MonteCarloStrategy(
        (0.0,),
        ((-2.0, 2.0),),
        walkers=2,
        temperatures_hartree=(0.001, 0.01),
        replicas_per_temperature=1,
        swap_interval=1,
        seed=7,
    )
    strategy.current[:, 0] = (1.0, -1.0)
    strategy.energies[:] = (1.0, 0.0)
    strategy._attempt_replica_swaps()

    assert strategy.current[:, 0] == pytest.approx((-1.0, 1.0))
    assert strategy.swap_attempted.tolist() == [1]
    assert strategy.swap_accepted.tolist() == [1]


def test_block_config_resolves_labels_and_kelvin_temperature_ladder():
    strategy = strategy_from_config(
        {
            "strategy": "monte-carlo",
            "proposal": "blocked",
            "bounds": [[0.5, 2.0], [-np.pi, np.pi]],
            "temperatures_kelvin": [300.0, 600.0],
            "replicas_per_temperature": 2,
            "swap_interval": 5,
            "proposal_blocks": [
                {"name": "stretch", "variables": ["r"], "kind": "distance", "scale": 0.1},
                {
                    "name": "torsion",
                    "variables": ["phi"],
                    "kind": "torsion",
                    "scale": 0.2,
                },
            ],
        },
        (1.0, 0.0),
        variable_labels=("r", "phi"),
    )

    assert isinstance(strategy, MonteCarloStrategy)
    assert strategy.walkers == 4
    assert strategy.temperature_levels == pytest.approx(np.asarray((300.0, 600.0)) * 3.166811563e-6)
    assert [block.kind for block in strategy.proposal_blocks] == ["linear", "periodic"]


def test_latin_hypercube_initial_walkers_cover_every_stratum():
    strategy = MonteCarloStrategy(
        (0.5, 0.5),
        ((0.0, 1.0), (0.0, 1.0)),
        walkers=4,
        initialization="latin-hypercube",
        seed=19,
    )

    points = np.asarray([proposal.values for proposal in strategy.propose()])
    assert sorted(np.floor(points[:, 0] * 4).astype(int)) == [0, 1, 2, 3]
    assert sorted(np.floor(points[:, 1] * 4).astype(int)) == [0, 1, 2, 3]


def test_torsion_grid_initialization_resolves_variable_labels():
    strategy = strategy_from_config(
        {
            "strategy": "monte-carlo",
            "proposal": "blocked",
            "bounds": [[-np.pi, np.pi], [-np.pi, np.pi]],
            "initialization": "torsion-grid",
            "initial_grid": [
                {"variable": "phi", "values": [-2.0, 0.0, 2.0]},
                {"variable": "psi", "values": [-1.0, 1.0]},
            ],
            "proposal_blocks": [
                {
                    "name": "torsions",
                    "variables": ["phi", "psi"],
                    "kind": "torsion",
                    "scale": 0.2,
                }
            ],
        },
        (0.0, 0.0),
        variable_labels=("phi", "psi"),
    )

    assert isinstance(strategy, MonteCarloStrategy)
    assert strategy.walkers == 6
    assert {proposal.values for proposal in strategy.propose()} == {
        (phi, psi) for phi in (-2.0, 0.0, 2.0) for psi in (-1.0, 1.0)
    }


def test_hydrogen_bond_bias_keeps_physical_and_sampling_energies_separate():
    request = {
        "points": [
            {
                "point_id": "p1",
                "status": "completed",
                "active_variables": {"values": [0.0]},
                "cartesian": {
                    "coordinates_angstrom": [
                        [0.0, 0.0, 0.0],
                        [1.0, 0.0, 0.0],
                        [2.8, 0.0, 0.0],
                    ]
                },
                "properties": {"energy_hartree": -100.0},
            }
        ]
    }
    config = {
        "hydrogen_bond_bias": {
            "strength_kcal_mol": 2.0,
            "pairs": [{"donor": 1, "hydrogen": 2, "acceptor": 3}],
        }
    }

    evaluation = _evaluations_from_request(request, config=config)[0]

    assert evaluation.physical_energy_hartree == -100.0
    assert evaluation.feature_energy_hartree < 0.0
    assert evaluation.energy_hartree == pytest.approx(
        evaluation.physical_energy_hartree + evaluation.feature_energy_hartree
    )


def test_hydrogen_bond_bias_supports_aromatic_ring_centers():
    ring = [
        [np.cos(angle), np.sin(angle), 0.0]
        for angle in np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
    ]
    request = {
        "points": [
            {
                "point_id": "ring",
                "status": "completed",
                "active_variables": {"values": [0.0]},
                "cartesian": {"coordinates_angstrom": [[0.0, 0.0, 3.0], [0.0, 0.0, 2.0], *ring]},
                "properties": {"energy_hartree": -100.0},
            }
        ]
    }
    config = {
        "hydrogen_bond_bias": {
            "pairs": [
                {
                    "donor": 1,
                    "hydrogen": 2,
                    "acceptor_ring": [3, 4, 5, 6, 7, 8],
                }
            ]
        }
    }

    evaluation = _evaluations_from_request(request, config=config)[0]

    assert evaluation.feature_energy_hartree < -1.0e-3


def test_hydrogen_bond_bias_supports_explicit_bifurcated_motifs():
    request = {
        "points": [
            {
                "point_id": "bifurcated",
                "status": "completed",
                "active_variables": {"values": [0.0]},
                "cartesian": {
                    "coordinates_angstrom": [
                        [0.0, 0.0, 0.0],
                        [1.0, 0.0, 0.0],
                        [2.5, 0.5, 0.0],
                        [2.5, -0.5, 0.0],
                    ]
                },
                "properties": {"energy_hartree": -100.0},
            }
        ]
    }
    config = {
        "hydrogen_bond_bias": {
            "angle_center_degrees": 160.0,
            "motifs": [
                {
                    "strength_kcal_mol": 3.0,
                    "combination": "geometric-mean",
                    "interactions": [
                        {"donor": 1, "hydrogen": 2, "acceptor": 3},
                        {"donor": 1, "hydrogen": 2, "acceptor": 4},
                    ],
                }
            ],
        }
    }

    evaluation = _evaluations_from_request(request, config=config)[0]

    assert evaluation.feature_energy_hartree < -2.0 / 627.5094740631


def test_hydrogen_bond_network_is_a_named_pareto_ready_feature():
    point = {
        "cartesian": {
            "coordinates_angstrom": [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [2.8, 0.0, 0.0],
                [0.0, 3.0, 0.0],
                [1.0, 3.0, 0.0],
                [2.8, 3.0, 0.0],
            ]
        }
    }
    config = {
        "features": [
            {
                "name": "hydrogen-bond-network",
                "kind": "hydrogen-bond-network",
                "coefficient_kcal_mol": 0.0,
                "aggregation": "sum",
                "interactions": [
                    {"donor": 0, "hydrogen": 1, "acceptor": 2},
                    {"donor": 3, "hydrogen": 4, "acceptor": 5},
                ],
                "index_base": 0,
            }
        ]
    }

    total, features = feature_objective_hartree(point, config=config)

    assert total == pytest.approx(0.0)
    assert features[0][0] == "hydrogen-bond-network"
    assert features[0][1] == pytest.approx(1.9414, abs=1.0e-4)


def test_ring_centred_hbonds_join_same_soft_network_with_diagnostics():
    ring = [
        [np.cos(angle), np.sin(angle), 0.0]
        for angle in np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
    ]
    point = {
        "cartesian": {
            "coordinates_angstrom": [
                [0.0, 0.0, 3.0],
                [0.0, 0.0, 2.0],
                *ring,
                [2.8, 0.0, 2.0],
            ]
        }
    }
    atomic = [{"donor": 0, "hydrogen": 1, "acceptor": 8}]
    ring_centred = aromatic_ring_hydrogen_bond_interactions(
        ((0, 1),),
        ((2, 3, 4, 5, 6, 7),),
    )
    config = {
        "features": [
            {
                "name": "hydrogen-bond-network",
                "kind": "hydrogen-bond-network",
                "interactions": atomic + ring_centred,
                "coefficient_kcal_mol": 0.0,
                "index_base": 0,
            },
            {
                "name": "atomic-hydrogen-bond-network",
                "kind": "hydrogen-bond-network",
                "interactions": atomic,
                "coefficient_kcal_mol": 0.0,
                "index_base": 0,
            },
            {
                "name": "ring-centred-hydrogen-bond-network",
                "kind": "hydrogen-bond-network",
                "interactions": ring_centred,
                "coefficient_kcal_mol": 0.0,
                "index_base": 0,
            },
        ]
    }

    total, features = feature_objective_hartree(point, config=config)
    values = {name: value for name, value, _contribution in features}

    assert total == pytest.approx(0.0)
    assert values["hydrogen-bond-network"] == pytest.approx(
        values["atomic-hydrogen-bond-network"]
        + values["ring-centred-hydrogen-bond-network"]
    )
    assert values["ring-centred-hydrogen-bond-network"] > 0.9
    assert feature_constraint_violation(features, config=config) == 0.0


def test_complementary_hbond_fitness_requires_same_bridge_and_distinct_partner_sites():
    motifs = complementary_hydrogen_bond_motifs(
        ((3, 4),),
        (3,),
        ((0, 1),),
        (0, 2),
        bridge_atoms=(3, 4, 5),
        partner_atoms=(0, 1, 2),
        index_base=0,
    )
    # The partner donor atom 0 cannot also serve as the complementary
    # acceptor. Only the distinct acceptor site 2 is retained.
    assert len(motifs) == 1
    assert motifs[0]["bridge_donor_interaction"]["acceptor"] == 2
    config = {
        "features": [
            {
                "name": "dual-role",
                "kind": "complementary-donor-acceptor",
                "index_base": 0,
                "motifs": motifs,
                "combination": "geometric-mean",
                "aggregation": "sum",
                "coefficient_kcal_mol": 0.0,
            }
        ]
    }
    cyclic = {
        "cartesian": {
            "coordinates_angstrom": [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [2.8, 2.8, 0.0],
                [2.8, 0.0, 0.0],
                [2.8, 0.96, 0.0],
                [3.55, -0.55, 0.0],
            ]
        }
    }
    open_pose = {
        "cartesian": {
            "coordinates_angstrom": [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [2.8, 2.8, 0.0],
                [2.8, 0.0, 0.0],
                [3.76, 0.0, 0.0],
                [2.8, -0.96, 0.0],
            ]
        }
    }
    cyclic_result = feature_objective_hartree(cyclic, config=config)
    open_result = feature_objective_hartree(open_pose, config=config)
    assert cyclic_result[1][0][1] > 0.9
    assert open_result[1][0][1] < 0.05

    from matrix_sentinel import feature_objective_hartree_batch

    batch_energy, batch_features = feature_objective_hartree_batch(
        (cyclic, open_pose), config=config
    )
    assert batch_energy == pytest.approx([cyclic_result[0], open_result[0]])
    assert batch_features[0][0][1] == pytest.approx(cyclic_result[1][0][1])
    assert batch_features[1][0][1] == pytest.approx(open_result[1][0][1])


def test_existing_anchored_network_fitness_recognizes_directional_solvent_chain():
    feature = {
        "name": "chain",
        "kind": "solute-anchored-solvent-network-coverage",
        "index_base": 0,
        "solute_atoms": [0, 1, 2],
        "solvent_molecules": [[3, 4, 5], [6, 7, 8]],
        "direct_interactions": [
            {"donor": 0, "hydrogen": 1, "acceptor": 3},
            {"donor": 6, "hydrogen": 7, "acceptor": 2},
        ],
        "solvent_interactions": [
            {"donor": 3, "hydrogen": 4, "acceptor": 6},
        ],
        "aggregation": "minimum",
        "coefficient_kcal_mol": 0.0,
    }
    config = {"features": [feature]}
    chain = {
        "cartesian": {
            "coordinates_angstrom": [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.04, 2.76, 0.0],
                [2.8, 0.0, 0.0],
                [2.8, 0.96, 0.0],
                [3.55, -0.55, 0.0],
                [2.8, 2.76, 0.0],
                [1.84, 2.76, 0.0],
                [3.55, 3.31, 0.0],
            ]
        }
    }
    broken = {
        "cartesian": {
            "coordinates_angstrom": [
                *chain["cartesian"]["coordinates_angstrom"][:6],
                [2.8, 6.0, 0.0],
                [1.84, 6.0, 0.0],
                [3.55, 6.55, 0.0],
            ]
        }
    }
    chain_result = feature_objective_hartree(chain, config=config)
    broken_result = feature_objective_hartree(broken, config=config)
    assert chain_result[1][0][1] > 0.9
    assert broken_result[1][0][1] < 1.0e-5

    from matrix_sentinel import feature_objective_hartree_batch

    _energies, rows = feature_objective_hartree_batch(
        (chain, broken), config=config
    )
    assert rows[0][0][1] == pytest.approx(chain_result[1][0][1])
    assert rows[1][0][1] == pytest.approx(broken_result[1][0][1])


def test_noncovalent_network_completeness_is_soft_and_rewards_two_anchors():
    feature = {
        "name": "network-completeness",
        "kind": "noncovalent-network-completeness",
        "index_base": 0,
        "solute_atoms": [0, 1, 2],
        "solvent_molecules": [[3, 4, 5], [6, 7, 8]],
        "direct_interactions": [
            {"donor": 0, "hydrogen": 1, "acceptor": 3},
            {"donor": 6, "hydrogen": 7, "acceptor": 2},
        ],
        "solvent_interactions": [
            {"donor": 3, "hydrogen": 4, "acceptor": 6},
        ],
        "coefficient_kcal_mol": 0.0,
    }
    coordinates = {
        "cartesian": {
            "coordinates_angstrom": [
                [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.04, 2.76, 0.0],
                [2.8, 0.0, 0.0], [2.8, 0.96, 0.0], [3.55, -0.55, 0.0],
                [2.8, 2.76, 0.0], [1.84, 2.76, 0.0], [3.55, 3.31, 0.0],
            ]
        }
    }
    value = feature_objective_hartree(coordinates, config={"features": [feature]})[1][0][1]
    one_anchor = dict(feature)
    one_anchor["direct_interactions"] = [feature["direct_interactions"][0]]
    reduced = feature_objective_hartree(
        coordinates, config={"features": [one_anchor]}
    )[1][0][1]
    assert value > reduced
    assert 0.0 < reduced < 1.0
    assert value <= 1.0


def test_solvent_chain_endpoints_may_have_the_same_donor_acceptor_role():
    feature = {
        "name": "acceptor-acceptor-bridge",
        "kind": "solute-anchored-solvent-network-coverage",
        "index_base": 0,
        "solute_atoms": [0, 1],
        "solvent_molecules": [[2, 3, 4]],
        "direct_interactions": [
            {"donor": 2, "hydrogen": 3, "acceptor": 0},
            {"donor": 2, "hydrogen": 4, "acceptor": 1},
        ],
        "solvent_interactions": [],
        "aggregation": "minimum",
        "coefficient_kcal_mol": 0.0,
    }
    point = {
        "cartesian": {
            "coordinates_angstrom": [
                [-2.8, 0.0, 0.0],
                [2.8, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [-0.96, 0.0, 0.0],
                [0.96, 0.0, 0.0],
            ]
        }
    }
    result = feature_objective_hartree(point, config={"features": [feature]})
    assert result[1][0][1] > 0.9


def test_alkene_pi_centred_hbond_uses_same_soft_descriptor():
    point = {
        "cartesian": {
            "coordinates_angstrom": [
                [0.0, 0.0, 3.0],
                [0.0, 0.0, 2.0],
                [-0.67, 0.0, 0.0],
                [0.67, 0.0, 0.0],
            ]
        }
    }
    alkene_pi = pi_center_hydrogen_bond_interactions(
        ((0, 1),),
        ((2, 3),),
    )
    assert alkene_pi[0]["acceptor_pi_group"] == [2, 3]
    assert "acceptor_ring" not in alkene_pi[0]
    config = {
        "features": [
            {
                "name": "pi-centred-hydrogen-bond-network",
                "kind": "hydrogen-bond-network",
                "interactions": alkene_pi,
                "coefficient_kcal_mol": 0.0,
                "index_base": 0,
            }
        ]
    }

    total, features = feature_objective_hartree(point, config=config)

    assert total == pytest.approx(0.0)
    assert features[0][1] > 0.9


def test_empty_hbond_diagnostic_sum_is_zero_for_nonpolar_molecules():
    config = {
        "features": [
            {
                "name": "atomic-hydrogen-bond-network",
                "kind": "hydrogen-bond-network",
                "interactions": [],
                "aggregation": "sum",
                "coefficient_kcal_mol": 0.0,
            }
        ]
    }

    total, features = feature_objective_hartree(
        {"cartesian": {"coordinates_angstrom": [[0.0, 0.0, 0.0]]}},
        config=config,
    )

    assert total == pytest.approx(0.0)
    assert features[0][1] == pytest.approx(0.0)


def test_named_features_are_available_to_genetic_objective_ranking():
    request = {
        "points": [
            {
                "point_id": "plain",
                "status": "completed",
                "active_variables": {"values": [0.0]},
                "cartesian": {
                    "coordinates_angstrom": [
                        [0.0, 0.0, 0.0],
                        [1.0, 0.0, 0.0],
                        [5.0, 0.0, 0.0],
                    ]
                },
                "properties": {"energy_hartree": -100.001},
            },
            {
                "point_id": "bonded",
                "status": "completed",
                "active_variables": {"values": [1.0]},
                "cartesian": {
                    "coordinates_angstrom": [
                        [0.0, 0.0, 0.0],
                        [1.0, 0.0, 0.0],
                        [2.8, 0.0, 0.0],
                    ]
                },
                "properties": {"energy_hartree": -100.0},
            },
        ]
    }
    config = {
        "features": [
            {
                "name": "NH-to-O",
                "kind": "hydrogen-bond",
                "reward_kcal_mol": 2.0,
                "donor": 1,
                "hydrogen": 2,
                "acceptor": 3,
            }
        ]
    }
    evaluations = _evaluations_from_request(request, config=config)
    strategy = GeneticStrategy(((-1.0, 2.0),), population_size=2, generations=1)
    strategy.population = np.asarray([[0.0], [1.0]])
    strategy.awaiting = ("plain", "bonded")

    strategy.update(evaluations)

    assert strategy.population[0, 0] == 1.0
    assert evaluations[1].features[0][0] == "NH-to-O"
    assert evaluations[1].features[0][2] < 0.0


def test_solute_solvent_hbond_coverage_excludes_incomplete_pareto_shells():
    feature = {
        "name": "direct-shell-coverage",
        "kind": "solute-solvent-direct-coverage",
        "coefficient_kcal_mol": 0.0,
        "required_minimum": 0.5,
        "solute_atoms": [1, 2],
        "solvent_molecules": [[3, 4], [5, 6]],
        "interactions": [
            {"donor": 3, "hydrogen": 4, "acceptor": 1},
            {"donor": 5, "hydrogen": 6, "acceptor": 2},
        ],
    }
    covered = {
        "point_id": "covered",
        "status": "completed",
        "active_variables": {"values": [0.0]},
        "cartesian": {
            "coordinates_angstrom": [
                [0.0, 0.0, 0.0],
                [0.0, 3.0, 0.0],
                [2.8, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [2.8, 3.0, 0.0],
                [1.0, 3.0, 0.0],
            ]
        },
        "properties": {"energy_hartree": -30.0},
    }
    solvent_only = {
        **covered,
        "point_id": "solvent-only",
        "active_variables": {"values": [1.0]},
        "cartesian": {
            "coordinates_angstrom": [
                [0.0, 0.0, 0.0],
                [0.0, 3.0, 0.0],
                [2.8, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [8.0, 3.0, 0.0],
                [7.0, 3.0, 0.0],
            ]
        },
        "properties": {"energy_hartree": -31.0},
    }
    evaluations = _evaluations_from_request(
        {"points": [covered, solvent_only]},
        config={"features": [feature]},
    )
    objective = GeneticObjective(
        "directly bound first shell",
        source="feature:direct-shell-coverage",
        sense="maximize",
    )

    assert objective.value(evaluations[0]) > 0.95
    assert evaluations[0].constraint_violation == pytest.approx(0.0)
    assert evaluations[1].constraint_violation > 0.49
    assert evaluations[0].feature_energy_hartree == pytest.approx(0.0)

    strategy = GeneticStrategy(
        ((0.0, 1.0),),
        population_size=2,
        generations=1,
        objectives=(objective,),
        initial_population=((0.0,), (1.0,)),
    )
    proposals = strategy.propose()
    strategy.update(
        PointEvaluation(
            proposal.point_id,
            evaluation.energy_hartree,
            features=evaluation.features,
            constraint_violation=evaluation.constraint_violation,
        )
        for proposal, evaluation in zip(proposals, evaluations, strict=True)
    )
    assert strategy.pareto_population[:, 0].tolist() == [0.0]


def test_direct_shell_coverage_supports_nonprotic_contact_descriptors():
    point = {
        "point_id": "aprotic-shell",
        "status": "completed",
        "active_variables": {"values": [0.0]},
        "cartesian": {
            "coordinates_angstrom": [
                [0.0, 0.0, 0.0],
                [2.5, 0.0, 0.0],
                [0.0, 2.5, 0.0],
            ]
        },
        "properties": {"energy_hartree": -10.0},
    }
    feature = {
        "name": "direct-shell-coverage",
        "kind": "solute-solvent-direct-coverage",
        "coefficient_kcal_mol": 0.0,
        "required_minimum": 0.5,
        "solute_atoms": [1],
        "solvent_molecules": [[2], [3]],
        "interactions": [
            {
                "kind": "contact",
                "atoms": [1, 2],
                "reference_distance_angstrom": 3.0,
                "exponent": 6,
            },
            {
                "kind": "coordination",
                "atoms": [1, 3],
                "reference_distance_angstrom": 3.0,
                "exponent": 6,
            },
        ],
    }

    evaluation = _evaluations_from_request(
        {"points": [point]},
        config={"features": [feature]},
    )[0]

    assert dict((name, value) for name, value, _ in evaluation.features)[
        "direct-shell-coverage"
    ] > 0.7
    assert evaluation.constraint_violation == pytest.approx(0.0)


def test_anchored_solvent_network_accepts_a_bridge_between_direct_contacts():
    point = {
        "point_id": "anchored-chain",
        "status": "completed",
        "active_variables": {"values": [0.0]},
        "cartesian": {
            "coordinates_angstrom": [
                [0.0, 0.0, 0.0],
                [6.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [3.0, 0.0, 0.0],
                [5.0, 0.0, 0.0],
            ]
        },
        "properties": {"energy_hartree": -10.0},
    }
    feature = {
        "name": "anchored-network",
        "kind": "solute-anchored-solvent-network-coverage",
        "coefficient_kcal_mol": 0.0,
        "required_minimum": 0.5,
        "solute_atoms": [1, 2],
        "solvent_molecules": [[3], [4], [5]],
        "direct_interactions": [
            {
                "kind": "contact",
                "atoms": [1, 3],
                "reference_distance_angstrom": 1.5,
                "exponent": 6,
            },
            {
                "kind": "contact",
                "atoms": [2, 5],
                "reference_distance_angstrom": 1.5,
                "exponent": 6,
            },
        ],
        "solvent_interactions": [
            {
                "kind": "contact",
                "atoms": [3, 4],
                "reference_distance_angstrom": 2.5,
                "exponent": 6,
            },
            {
                "kind": "contact",
                "atoms": [4, 5],
                "reference_distance_angstrom": 2.5,
                "exponent": 6,
            },
        ],
    }

    evaluation = _evaluations_from_request(
        {"points": [point]},
        config={"features": [feature]},
    )[0]
    value = dict(
        (name, score) for name, score, _contribution in evaluation.features
    )["anchored-network"]

    assert value == pytest.approx(1.0 / (1.0 + (2.0 / 2.5) ** 6))
    assert evaluation.constraint_violation == pytest.approx(0.0)


def test_anchored_solvent_network_rejects_a_dangling_branch():
    point = {
        "point_id": "dangling-branch",
        "status": "completed",
        "active_variables": {"values": [0.0]},
        "cartesian": {
            "coordinates_angstrom": [
                [0.0, 0.0, 0.0],
                [6.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [3.0, 0.0, 0.0],
                [5.0, 0.0, 0.0],
                [3.0, 2.0, 0.0],
            ]
        },
        "properties": {"energy_hartree": -10.0},
    }
    feature = {
        "name": "anchored-network",
        "kind": "first-shell-network-coverage",
        "coefficient_kcal_mol": 0.0,
        "required_minimum": 0.5,
        "solute_atoms": [1, 2],
        "solvent_molecules": [[3], [4], [5], [6]],
        "direct_interactions": [
            {"kind": "contact", "atoms": [1, 3], "reference_distance_angstrom": 1.5},
            {"kind": "contact", "atoms": [2, 5], "reference_distance_angstrom": 1.5},
        ],
        "solvent_interactions": [
            {"kind": "contact", "atoms": [3, 4], "reference_distance_angstrom": 2.5},
            {"kind": "contact", "atoms": [4, 5], "reference_distance_angstrom": 2.5},
            {"kind": "contact", "atoms": [4, 6], "reference_distance_angstrom": 2.5},
        ],
    }

    evaluation = _evaluations_from_request(
        {"points": [point]},
        config={"features": [feature]},
    )[0]

    assert dict(
        (name, score) for name, score, _contribution in evaluation.features
    )["anchored-network"] == pytest.approx(0.0)
    assert evaluation.constraint_violation == pytest.approx(0.5)


def test_genetic_strategy_accepts_space_filling_and_grid_initial_populations():
    latin = strategy_from_config(
        {
            "strategy": "genetic",
            "bounds": [[-np.pi, np.pi], [-np.pi, np.pi]],
            "population_size": 4,
            "generations": 1,
            "initialization": "latin-hypercube",
            "seed": 13,
        },
        (0.0, 0.0),
        variable_labels=("phi", "psi"),
    )
    grid = strategy_from_config(
        {
            "strategy": "genetic",
            "bounds": [[-np.pi, np.pi], [-np.pi, np.pi]],
            "generations": 1,
            "initialization": "torsion-grid",
            "initial_grid": [
                {"variable": "phi", "values": [-2.0, 2.0]},
                {"variable": "psi", "values": [-1.0, 1.0]},
            ],
        },
        (0.0, 0.0),
        variable_labels=("phi", "psi"),
    )

    assert isinstance(latin, GeneticStrategy)
    latin_points = np.asarray([point.values for point in latin.propose()])
    assert sorted(np.floor((latin_points[:, 0] + np.pi) / (2 * np.pi) * 4).astype(int)) == [
        0,
        1,
        2,
        3,
    ]
    assert isinstance(grid, GeneticStrategy)
    assert {point.values for point in grid.propose()} == {
        (-2.0, -1.0),
        (-2.0, 1.0),
        (2.0, -1.0),
        (2.0, 1.0),
    }


def test_genetic_site_guided_initialization_uses_weakest_pair_and_exploration():
    strategy = strategy_from_config(
        {
            "strategy": "genetic",
            "bounds": [[-5.0, 5.0], [-5.0, 5.0]],
            "population_size": 3,
            "generations": 1,
            "initialization": "site-guided",
            "guided_fraction": 2.0 / 3.0,
            "seed": 17,
            "site_guided_candidates": [
                {
                    "values": [-2.0, 0.0],
                    "site_pairs": [
                        {
                            "acid_base_complementarity": 1.0,
                            "solute_accessibility": 0.9,
                            "solvent_accessibility": 1.0,
                        },
                        {
                            "complementarity": 0.8,
                            "solute_accessibility": 1.0,
                            "solvent_accessibility": 1.0,
                        },
                    ],
                },
                {"values": [2.0, 0.0], "guidance_score": 0.75},
                {
                    "values": [0.0, 0.0],
                    "site_pairs": [
                        {
                            "complementarity": 1.0,
                            "solute_accessibility": 1.0,
                            "solvent_accessibility": 1.0,
                        },
                        {
                            "complementarity": 0.1,
                            "solute_accessibility": 1.0,
                            "solvent_accessibility": 1.0,
                        },
                    ],
                },
                {"values": [5.0, 5.0], "guidance_score": 0.0},
            ],
        },
        (0.0, 0.0),
        variable_labels=("x", "y"),
    )

    assert isinstance(strategy, GeneticStrategy)
    points = {point.values for point in strategy.propose()}
    assert (-2.0, 0.0) in points
    assert (2.0, 0.0) in points
    assert (5.0, 5.0) in points
    assert (0.0, 0.0) not in points


def test_genetic_docking_is_explicit_site_guided_alias():
    strategy = strategy_from_config(
        {
            "strategy": "genetic",
            "bounds": [[-2.0, 2.0]],
            "population_size": 2,
            "generations": 1,
            "initialization": "docking",
            "guided_fraction": 1.0,
            "seed": 9,
            "docking_candidates": [
                {
                    "values": [-1.0],
                    "site_pairs": [
                        {"complementarity": 1.0},
                        {"complementarity": 0.8},
                    ],
                },
                {"values": [1.0], "guidance_score": 0.7},
            ],
        },
        (0.0,),
    )

    assert isinstance(strategy, GeneticStrategy)
    assert {point.values for point in strategy.propose()} == {(-1.0,), (1.0,)}


def test_genetic_orientation_stratified_config_covers_declared_signatures():
    strategy = strategy_from_config(
        {
            "strategy": "genetic",
            "bounds": [[-4.0, 4.0]],
            "population_size": 4,
            "generations": 1,
            "initialization": "orientation-stratified",
            "guided_fraction": 0.75,
            "seed": 12,
            "docking_candidates": [
                {
                    "values": [-3.0],
                    "guidance_score": 0.9,
                    "orientation_signature": "site:a0",
                },
                {
                    "values": [-1.0],
                    "guidance_score": 0.8,
                    "orientation_signature": "site:a1",
                },
                {
                    "values": [1.0],
                    "guidance_score": 0.7,
                    "orientation_signature": "site:a2",
                },
                {
                    "values": [3.0],
                    "guidance_score": 0.1,
                    "orientation_signature": "unassigned",
                },
                {
                    "values": [0.0],
                    "guidance_score": 0.2,
                    "orientation_signature": "unassigned",
                },
            ],
        },
        (0.0,),
    )

    assert strategy.initialization == "orientation-stratified"
    assert {proposal.values for proposal in strategy.propose()} >= {
        (-3.0,),
        (-1.0,),
        (1.0,),
    }


def test_genetic_site_guided_initialization_rejects_invalid_accessibility():
    with pytest.raises(ValueError, match="accessibility"):
        strategy_from_config(
            {
                "strategy": "genetic",
                "bounds": [[-1.0, 1.0]],
                "population_size": 2,
                "initialization": "site-guided",
                "site_guided_candidates": [
                    {
                        "values": [-0.5],
                        "site_pairs": [
                            {
                                "complementarity": 1.0,
                                "solute_accessibility": 1.1,
                            }
                        ],
                    },
                    {"values": [0.5], "guidance_score": 0.5},
                ],
            },
            (0.0,),
        )


def test_feature_schedule_exclusivity_and_total_cap():
    point = {
        "cartesian": {
            "coordinates_angstrom": [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [2.8, 0.0, 0.0],
            ]
        }
    }
    config = {
        "maximum_total_feature_kcal_mol": 1.0,
        "features": [
            {
                "name": "weak",
                "kind": "hydrogen-bond",
                "reward_kcal_mol": 2.0,
                "exclusive_group": "network",
                "schedule": {"ramp_cycles": 2},
                "donor": 1,
                "hydrogen": 2,
                "acceptor": 3,
            },
            {
                "name": "strong",
                "kind": "hydrogen-bond",
                "reward_kcal_mol": 4.0,
                "exclusive_group": "network",
                "schedule": {"ramp_cycles": 2},
                "donor": 1,
                "hydrogen": 2,
                "acceptor": 3,
            },
        ],
    }

    total, features = feature_objective_hartree(point, config=config, cycle=0)

    assert [item[0] for item in features] == ["strong"]
    assert total == pytest.approx(-1.0 / 627.5094740631)


def test_objective_archive_is_persistent_ranked_and_deduplicated(tmp_path):
    request = {
        "run_id": "run",
        "transaction_id": "run:0001",
        "cycle": 1,
        "points": [
            {
                "point_id": "a",
                "active_variables": {"labels": ["phi"], "values": [0.0]},
                "cartesian": {
                    "atoms": ["C", "C", "O"],
                    "coordinates_angstrom": [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
                },
            },
            {
                "point_id": "b",
                "active_variables": {"labels": ["phi"], "values": [0.05]},
                "cartesian": {
                    "atoms": ["C", "C", "O"],
                    "coordinates_angstrom": [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
                },
            },
            {
                "point_id": "c",
                "active_variables": {"labels": ["phi"], "values": [2.0]},
                "cartesian": {
                    "atoms": ["C", "C", "O"],
                    "coordinates_angstrom": [[0, 0, 0], [1, 0, 0], [0, 0, 1]],
                },
            },
        ],
    }
    evaluations = (
        PointEvaluation("a", -10.0, physical_energy_hartree=-10.0),
        PointEvaluation("b", -10.1, physical_energy_hartree=-10.1),
        PointEvaluation("c", -10.05, physical_energy_hartree=-10.05),
    )
    config = {
        "proposal_blocks": [{"kind": "torsion", "variables": ["phi"]}],
        "archive": {
            "torsion_threshold_radian": 0.2,
            "rmsd_threshold_angstrom": 0.1,
            "energy_window_kcal_mol": 100.0,
            "selective_quench": {
                "max_candidates": 1,
                "energy_window_kcal_mol": 100.0,
            },
        },
    }

    update_objective_archives(tmp_path, request, evaluations, config=config)
    update_objective_archives(tmp_path, request, evaluations, config=config)
    archive = json.loads((tmp_path / "conformer_archive.json").read_text())

    assert (tmp_path / "objective_batches" / "run_0001.json").is_file()
    assert [item["point_id"] for item in archive["conformers"]] == ["b", "c"]
    assert archive["conformers"][0]["occurrences"] == 2
    hierarchy = json.loads((tmp_path / "hierarchical_archive.json").read_text())
    queue = json.loads((tmp_path / "quench_queue.json").read_text())
    assert len(hierarchy["basins"]) == 2
    assert len(hierarchy["intramolecular_conformers"]) == 2
    assert [item["point_id"] for item in queue["candidates"]] == ["b"]


def test_pose_hybrid_selection_uses_full_energy_window_and_loss_objectives(
    tmp_path,
):
    count = 40
    angles = np.linspace(-np.pi, np.pi, count, endpoint=False)
    values = np.column_stack(
        (
            np.linspace(-1.0, 1.0, count),
            angles,
            np.zeros((count, 4)),
        )
    )
    energies = np.linspace(-100.0, -91.0, count)
    hbond = np.linspace(0.0, 2.0, count)
    structures = np.zeros((count, 2, 3))
    structures[:, 1, 0] = 0.7 + np.linspace(0.0, 2.0, count)
    ensemble = tmp_path / "ensemble.npz"
    np.savez_compressed(
        ensemble,
        active_variable_values=values,
        bounds=np.asarray(
            [
                [-1.0, 1.0],
                [-np.pi, np.pi],
                [-1.0, 1.0],
                [-1.0, 1.0],
                [-1.0, 1.0],
                [-1.0, 1.0],
            ]
        ),
        energy_kcal_per_mol=energies,
        objective_values=np.column_stack((energies, hbond)),
        objective_loss_values=np.column_stack((energies, -hbond)),
        periodic_indices=np.asarray([1]),
        rotation_blocks=np.empty((0, 3), dtype=int),
        constraint_violation=np.zeros(count),
        elements=np.asarray(["H", "H"]),
        coordinates_angstrom=structures,
    )
    request = tmp_path / "simulation-request.json"
    request.write_text(
        json.dumps(
            {
                "sampler": "GENETIC_ALGORITHM",
                "analysis": {
                    "candidate_selection": {
                        "method": "pose_hybrid",
                        "energy_window_kcal_mol": 10.0,
                        "maximum_candidates": 32,
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    output = select_exploration_candidates(
        ensemble, request, tmp_path / "selected"
    )
    payload = json.loads(output.read_text(encoding="utf-8"))

    assert payload["selection"]["archive_size"] == 40
    assert payload["selection"]["energy_window_size"] == 40
    assert payload["selection"]["selected_candidates"] == 32
    assert len(payload["conformers"]) == 32
    assert any(
        item["sample_index"] == count - 1 for item in payload["conformers"]
    )


def test_pose_hybrid_reduces_permutations_before_limit_and_backfills(tmp_path):
    water = tmp_path / "water.xyz"
    water.write_text(
        "3\nwater\n"
        "O 0.000000 0.000000 0.000000\n"
        "H 0.957200 0.000000 0.000000\n"
        "H -0.239987 0.927297 0.000000\n",
        encoding="utf-8",
    )
    first = np.asarray(
        [
            [-2.0, 0.0, 0.0],
            [-1.0428, 0.0, 0.0],
            [-2.239987, 0.927297, 0.0],
            [2.0, 0.0, 0.0],
            [2.9572, 0.0, 0.0],
            [1.760013, 0.927297, 0.0],
        ]
    )
    swapped = np.vstack((first[3:], first[:3]))
    distinct = first.copy()
    distinct[3:, 0] += 1.0
    ensemble = tmp_path / "permuted-waters.npz"
    np.savez_compressed(
        ensemble,
        active_variable_values=np.asarray([[0.0], [0.1], [0.2]]),
        bounds=np.asarray([[-1.0, 1.0]]),
        energy_kcal_per_mol=np.asarray([0.0, 0.1, 0.2]),
        objective_loss_values=np.asarray([[0.0], [0.1], [0.2]]),
        constraint_violation=np.zeros(3),
        elements=np.asarray(["O", "H", "H", "O", "H", "H"]),
        coordinates_angstrom=np.asarray([first, swapped, distinct]),
    )
    request = tmp_path / "simulation-request.json"
    request.write_text(
        json.dumps(
            {
                "sampler": "GENETIC_ALGORITHM",
                "molecules": [{"xyz_path": str(water), "count": 2}],
                "analysis": {
                    "candidate_selection": {
                        "energy_window_kcal_mol": 10.0,
                        "maximum_candidates": 2,
                        "rmsd_threshold_angstrom": 0.1,
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    output = select_exploration_candidates(
        ensemble, request, tmp_path / "selected-permuted"
    )
    payload = json.loads(output.read_text(encoding="utf-8"))

    assert payload["selection"]["ordered_count"] == 3
    assert payload["selection"]["permutation_unique_count"] == 2
    assert payload["selection"]["selected_candidates"] == 2
    assert {item["sample_index"] for item in payload["conformers"]} == {0, 2}
    raw = payload["raw_pool"]
    assert raw[0]["representative_sample_index"] == 0
    assert raw[1]["representative_sample_index"] == 0
    assert raw[2]["representative_sample_index"] == 2


def test_feature_bias_can_be_annealed_and_records_physical_reweighting():
    point = {
        "point_id": "monte-carlo-s000004-w0000",
        "status": "completed",
        "active_variables": {"values": [0.0]},
        "cartesian": {"coordinates_angstrom": [[0, 0, 0], [1, 0, 0], [2.8, 0, 0]]},
        "properties": {"energy_hartree": -10.0},
    }
    config = {
        "temperature_hartree": 0.01,
        "features": [
            {
                "name": "annealed",
                "kind": "hydrogen-bond",
                "reward_kcal_mol": 2.0,
                "schedule": {
                    "ramp_cycles": 1,
                    "anneal_start_cycle": 3,
                    "anneal_cycles": 2,
                },
                "donor": 1,
                "hydrogen": 2,
                "acceptor": 3,
            }
        ],
    }
    request = {"cycle": 3, "points": [point]}
    evaluation = _evaluations_from_request(request, config=config)[0]
    assert evaluation.feature_energy_hartree < 0.0
    assert evaluation.physical_reweight_log == pytest.approx(
        evaluation.feature_energy_hartree / 0.01
    )
    vanished, _ = feature_objective_hartree(point, config=config, cycle=4)
    assert vanished == pytest.approx(0.0)


def test_mc_umbrella_uses_the_same_named_feature_as_pareto_objectives():
    point = {
        "point_id": "monte-carlo-s000001-w0000",
        "status": "completed",
        "active_variables": {"values": [0.0]},
        "cartesian": {
            "coordinates_angstrom": [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
        },
        "properties": {"energy_hartree": -1.0},
    }
    config = {
        "temperature_hartree": 0.01,
        "features": [
            {
                "name": "separation",
                "kind": "distance",
                "atoms": [1, 2],
            }
        ],
        "biases": [
            {
                "kind": "umbrella",
                "variable": "separation",
                "center": 1.5,
                "force_constant_kcal_mol": 4.0,
            }
        ],
        "objectives": [
            {
                "name": "compact",
                "source": "feature:separation",
                "sense": "minimize",
            }
        ],
    }
    evaluation = _evaluations_from_request(
        {"cycle": 1, "points": [point]},
        config=config,
    )[0]
    expected = 0.5 * 4.0 * (2.0 - 1.5) ** 2 / 627.5094740631
    assert evaluation.feature_energy_hartree == pytest.approx(expected)
    assert evaluation.features[0][0] == "separation"
    assert evaluation.features[0][1] == pytest.approx(2.0)
    assert evaluation.features[0][2] == pytest.approx(expected)
    objective = GeneticObjective(
        "compact",
        source="feature:separation",
        sense="minimize",
    )
    assert objective.value(evaluation) == pytest.approx(2.0)


def test_protocol_restart_rejects_changed_complete_configuration(tmp_path):
    config = tmp_path / "strategy.json"
    config.write_text(
        json.dumps({"strategy": "sequential", "points": [[0.0]], "batch_size": 1}),
        encoding="utf-8",
    )
    request = {
        "schema": "matrix.link.sentinel.request.v1",
        "protocol_version": "1.0",
        "run_id": "run",
        "transaction_id": "run:0000",
        "cycle": 0,
        "coordinate_contract_sha256": "a" * 64,
        "coordinate_contract": {
            "active_variables": {
                "variable_labels": ["q1"],
                "reference_values": [0.0],
            }
        },
        "points": [],
    }
    request_path = tmp_path / "cycle_0000" / "request.json"
    request_path.parent.mkdir()
    request_path.write_text(json.dumps(request), encoding="utf-8")
    run_protocol_cycle(request_path, request_path.parent / "response.json", config)
    config.write_text(
        json.dumps({"strategy": "sequential", "points": [[0.0]], "batch_size": 2}),
        encoding="utf-8",
    )
    request["transaction_id"] = "run:0001"
    request["cycle"] = 1
    second_request = tmp_path / "cycle_0001" / "request.json"
    second_request.parent.mkdir()
    second_request.write_text(json.dumps(request), encoding="utf-8")

    with pytest.raises(ValueError, match="configuration has changed"):
        run_protocol_cycle(second_request, second_request.parent / "response.json", config)


def test_geometry_prefilter_rejects_collision_without_qm(tmp_path, monkeypatch):
    import matrix_chem
    from matrix_link.external_driver import _geometry_filter_rejection

    monkeypatch.setattr(matrix_chem, "topology_bonds_from_xyzin", lambda path: ((1, 2),))
    service = SimpleNamespace(
        atoms=("C", "H", "O"),
        reference_coordinates=np.asarray([[0, 0, 0], [1, 0, 0], [0, 3, 0]], dtype=float),
        xyzin_path=tmp_path / "molecule.xyzin",
    )
    coordinates = np.asarray([[0, 0, 0], [1, 0, 0], [0.1, 0, 0]], dtype=float)

    reason = _geometry_filter_rejection(
        service,
        coordinates,
        {"minimum_nonbonded_covalent_scale": 0.65},
    )

    assert reason is not None
    assert "collision" in reason


def test_selective_xtb_refinement_clusters_duplicate_minima(tmp_path, monkeypatch):
    import matrix_xtb

    archive = tmp_path / "archive.json"
    archive.write_text(
        json.dumps(
            {
                "conformers": [
                    {
                        "point_id": "a",
                        "atoms": ["H", "H", "O"],
                        "coordinates_angstrom": [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
                        "physical_energy_hartree": -10.0,
                    },
                    {
                        "point_id": "b",
                        "atoms": ["H", "H", "O"],
                        "coordinates_angstrom": [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
                        "physical_energy_hartree": -9.99,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    def fake_write(path, atoms, coordinates, **kwargs):
        del atoms, coordinates, kwargs
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("3\n\nH 0 0 0\nH 1 0 0\nO 0 1 0\n")
        return path

    def fake_run(workdir, **kwargs):
        del kwargs
        (workdir / "xtbopt.xyz").write_text("3\n\nH 0 0 0\nH 1 0 0\nO 0 1 0\n")
        output = workdir / "xtb.out"
        output.write_text("normal termination of xtb\n")
        return SimpleNamespace(success=True, output_path=output, message="")

    geometry = SimpleNamespace(
        atoms=("H", "H", "O"),
        coordinates_angstrom=np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float),
    )
    monkeypatch.setattr(matrix_xtb, "write_xtb_point_input", fake_write)
    monkeypatch.setattr(matrix_xtb, "run_xtb_job", fake_run)
    monkeypatch.setattr(
        matrix_xtb,
        "summarize_xtb_output",
        lambda *args, **kwargs: SimpleNamespace(final_energy_hartree=-10.2),
    )
    monkeypatch.setattr(matrix_xtb, "read_xtb_output_geometry", lambda *args, **kwargs: geometry)

    output = refine_conformer_archive_xtb(
        archive,
        tmp_path / "refined",
        workers=2,
        rmsd_threshold_angstrom=0.01,
    )
    result = json.loads(output.read_text())

    assert result["selection"]["completed"] == 2
    assert result["selection"]["unique"] == 1


def test_xtb_refinement_has_no_implicit_postoptimization_energy_cutoff(
    tmp_path, monkeypatch
):
    import matrix_sentinel.refinement as refinement_module

    archive = tmp_path / "archive-no-cutoff.json"
    archive.write_text(
        json.dumps(
            {
                "conformers": [
                    {
                        "point_id": "low",
                        "atoms": ["C", "C"],
                        "coordinates_angstrom": [[0, 0, 0], [1, 0, 0]],
                        "physical_energy_hartree": -5.0,
                    },
                    {
                        "point_id": "high",
                        "atoms": ["C", "C"],
                        "coordinates_angstrom": [[0, 0, 0], [2, 0, 0]],
                        "physical_energy_hartree": -4.99,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    def fake_refine(index, record, **kwargs):
        del kwargs
        result = dict(record)
        result.update(
            {
                "status": "completed",
                "physical_energy_hartree": -10.0 + 0.02 * index,
            }
        )
        return result

    monkeypatch.setattr(refinement_module, "_refine_one_xtb", fake_refine)
    output = refine_conformer_archive_xtb(
        archive,
        tmp_path / "refined-no-cutoff",
        workers=1,
        rmsd_threshold_angstrom=0.01,
        rmsd_atom_indices=[1, 2],
    )
    result = json.loads(output.read_text(encoding="utf-8"))

    assert result["selection"]["unique"] == 2
    assert result["selection"]["post_energy_window_kcal_mol"] is None
    assert result["selection"]["optimization_energy_window_kcal_mol"] is None
    assert result["selection"]["optimization_eligible"] == 2
    assert len(result["optimization_candidates"]) == 2


def test_protocol_driver_is_idempotent_and_uses_v1_envelope(tmp_path):
    config = tmp_path / "strategy.json"
    config.write_text(
        json.dumps({"strategy": "sequential", "points": [[-0.1], [0.1]], "batch_size": 2}),
        encoding="utf-8",
    )
    request = tmp_path / "cycle_0000" / "request.json"
    request.parent.mkdir()
    request.write_text(
        json.dumps(
            {
                "schema": "matrix.link.sentinel.request.v1",
                "protocol_version": "1.0",
                "run_id": "run",
                "transaction_id": "run:0000",
                "cycle": 0,
                "coordinate_contract_sha256": "a" * 64,
                "coordinate_contract": {
                    "active_variables": {
                        "variable_labels": ["q1"],
                        "reference_values": [0.0],
                    }
                },
                "points": [],
            }
        ),
        encoding="utf-8",
    )
    response = request.parent / "response.json"
    first = run_protocol_cycle(request, response, config)
    second = run_protocol_cycle(request, response, config)
    assert first == second
    assert first["schema"] == "matrix.link.sentinel.response.v1"
    assert [point["variable_values"] for point in first["next_points"]] == [[-0.1], [0.1]]


def test_protocol_driver_serializes_unevaluated_coordinate_aware_ga(tmp_path):
    config = tmp_path / "genetic.json"
    config.write_text(
        json.dumps(
            {
                "strategy": "genetic",
                "preset": "coordinate-aware",
                "bounds": [[-np.pi, np.pi]],
                "population_size": 4,
                "offspring_size": 2,
                "generations": 2,
            }
        ),
        encoding="utf-8",
    )
    request = tmp_path / "cycle_0000" / "request.json"
    response = request.parent / "response.json"
    request.parent.mkdir()
    request.write_text(
        json.dumps(
            {
                "schema": "matrix.link.sentinel.request.v1",
                "run_id": "ga-run",
                "transaction_id": "ga-run:0000",
                "cycle": 0,
                "coordinate_contract_sha256": "b" * 64,
                "coordinate_contract": {
                    "active_variables": {
                        "variable_labels": ["torsion"],
                        "reference_values": [0.0],
                        "variables": [
                            {
                                "name": "torsion",
                                "kind": "sonic",
                                "function": "D",
                                "family": "TORSION",
                                "periodic": True,
                                "period": 2.0 * np.pi,
                            }
                        ],
                    }
                },
                "points": [],
            }
        ),
        encoding="utf-8",
    )

    payload = run_protocol_cycle(request, response, config)
    checkpoint = json.loads(
        (tmp_path / "sentinel_state" / "sampling_strategy.json").read_text()
    )

    assert payload["status"] == "continue"
    assert len(payload["next_points"]) == 8
    assert checkpoint["state"]["best_energy_hartree"] is None


def test_force_biased_protocol_requests_energy_and_gradient(tmp_path):
    config = tmp_path / "mala.json"
    config.write_text(
        json.dumps(
            {
                "strategy": "monte-carlo",
                "proposal": "mala",
                "bounds": [[-1.0, 1.0]],
                "walkers": 2,
                "steps": 2,
                "temperature_hartree": 0.01,
                "proposal_scale": 0.1,
                "seed": 17,
            }
        ),
        encoding="utf-8",
    )
    request = tmp_path / "cycle_0000" / "request.json"
    request.parent.mkdir()
    request.write_text(
        json.dumps(
            {
                "schema": "matrix.link.sentinel.request.v1",
                "protocol_version": "1.0",
                "run_id": "mala-run",
                "transaction_id": "mala-run:0000",
                "cycle": 0,
                "coordinate_contract_sha256": "b" * 64,
                "coordinate_contract": {
                    "active_variables": {
                        "variable_labels": ["q1"],
                        "reference_values": [0.0],
                    }
                },
                "points": [],
            }
        ),
        encoding="utf-8",
    )
    response = request.parent / "response.json"
    payload = run_protocol_cycle(request, response, config)

    assert all(
        point["requested_properties"] == ["energy", "gradient"] for point in payload["next_points"]
    )


def test_delayed_acceptance_schedules_screening_then_only_stage_one_survivors():
    strategy = MonteCarloStrategy(
        (0.0,),
        ((-1.0, 1.0),),
        walkers=2,
        steps=2,
        delayed_acceptance=True,
        screening_calculator_id="gfn-ff",
        target_calculator_id="gfn2",
        temperature_hartree=0.01,
        seed=4,
    )
    screening = strategy.propose()
    assert {point.calculator_id for point in screening} == {"gfn-ff"}
    assert {point.stage for point in screening} == {"screening"}
    strategy.update(PointEvaluation(point.point_id, 0.0) for point in screening)
    target = strategy.propose()
    assert len(target) == 2
    assert {point.calculator_id for point in target} == {"gfn2"}
    strategy.update(PointEvaluation(point.point_id, 0.0) for point in target)

    trial = strategy.propose()
    trial_energies = (100.0, -1.0)
    strategy.update(
        PointEvaluation(point.point_id, energy)
        for point, energy in zip(trial, trial_energies, strict=True)
    )
    surviving = strategy.propose()
    assert len(surviving) == 1
    assert surviving[0].point_id.endswith("-w0001-target")


def test_delayed_acceptance_protocol_uses_calculator_profiles_and_archives_only_target(
    tmp_path,
):
    config = tmp_path / "delayed.json"
    config.write_text(
        json.dumps(
            {
                "strategy": "monte-carlo",
                "bounds": [[-1.0, 1.0]],
                "walkers": 1,
                "steps": 2,
                "delayed_acceptance": {
                    "screening_calculator_id": "xtb-gfnff",
                    "target_calculator_id": "xtb-gfn2",
                },
            }
        )
    )
    state = tmp_path / "state"

    def request(cycle, transaction, points):
        return {
            "schema": "matrix.link.sentinel.request.v1",
            "protocol_version": "1.0",
            "run_id": "delayed",
            "transaction_id": transaction,
            "cycle": cycle,
            "coordinate_contract_sha256": "d" * 64,
            "coordinate_contract": {
                "active_variables": {
                    "variable_labels": ["q"],
                    "reference_values": [0.0],
                }
            },
            "points": points,
        }

    request_path = tmp_path / "request.json"
    response_path = tmp_path / "response.json"
    request_path.write_text(json.dumps(request(0, "delayed:0000", [])))
    screening_response = run_protocol_cycle(request_path, response_path, config, state_dir=state)
    screening_point = screening_response["next_points"][0]
    assert screening_point["calculator_id"] == "xtb-gfnff"

    completed = {
        "point_id": screening_point["point_id"],
        "status": "completed",
        "active_variables": {"labels": ["q"], "values": [0.0]},
        "cartesian": {
            "atoms": ["He"],
            "coordinates_angstrom": [[0.0, 0.0, 0.0]],
        },
        "properties": {"energy_hartree": -1.0},
    }
    request_path.write_text(json.dumps(request(1, "delayed:0001", [completed])))
    target_response = run_protocol_cycle(request_path, response_path, config, state_dir=state)
    target_point = target_response["next_points"][0]
    assert target_point["calculator_id"] == "xtb-gfn2"
    assert not (state / "conformer_archive.json").exists()

    completed["point_id"] = target_point["point_id"]
    request_path.write_text(json.dumps(request(2, "delayed:0002", [completed])))
    run_protocol_cycle(request_path, response_path, config, state_dir=state)
    archive = json.loads((state / "conformer_archive.json").read_text())
    assert [item["point_id"] for item in archive["conformers"]] == [target_point["point_id"]]


def test_cluster_constraint_requires_a_connected_compact_fragment_cluster():
    constraint = ClusterConstraint(
        ((0, 1, 2), (3, 4, 5), (6, 7, 8)),
        maximum_radius=2.0,
        maximum_primary_distance=3.0,
        contact_distance=1.6,
    )
    connected = np.asarray([0, 0, 0, 1.5, 0, 0, 3.0, 0, 0], dtype=float)
    disconnected = np.asarray([0, 0, 0, 1.5, 0, 0, 3.2, 0, 0], dtype=float)
    assert constraint.contains(connected)
    assert not constraint.contains(disconnected)


@pytest.mark.parametrize(
    ("kind", "width", "extra"),
    [
        ("concerted", 2, {"coefficients": [1.0, -1.0]}),
        ("targeted", 2, {"target": [0.25, -0.25]}),
        ("network", 2, {}),
        ("rigid-body", 6, {}),
    ],
)
def test_specialized_non_covalent_moves_are_bounded(kind, width, extra):
    bounds = tuple((-np.pi, np.pi) for _ in range(width))
    block = ProposalBlock(
        kind,
        tuple(range(width)),
        kind=kind,
        scale=0.1,
        **extra,
    )
    strategy = MonteCarloStrategy(
        (0.0,) * width,
        bounds,
        steps=2,
        proposal="blocked",
        proposal_blocks=(block,),
        seed=11,
    )
    initial = strategy.propose()
    strategy.update((PointEvaluation(initial[0].point_id, 0.0),))
    point = strategy.propose()[0]
    assert all(lower <= value <= upper for value, (lower, upper) in zip(point.values, bounds))


def test_symmetry_aware_rmsd_accepts_exchange_of_equivalent_fragments():
    first = {
        "atoms": ["O", "H", "O", "H"],
        "coordinates_angstrom": [[-1, 0, 0], [-1, 1, 0], [1, 0, 0], [1, -1, 0]],
    }
    swapped = {
        "atoms": ["O", "H", "O", "H"],
        "coordinates_angstrom": [[1, 0, 0], [1, -1, 0], [-1, 0, 0], [-1, 1, 0]],
    }
    assert conformer_rmsd(
        first,
        swapped,
        atom_indices=[1, 2, 3, 4],
        equivalent_fragment_groups=[[[1, 2], [3, 4]]],
    ) == pytest.approx(0.0, abs=1.0e-12)


def test_symmetry_aware_rmsd_uses_mass_weighted_principal_axis_frames():
    first_coordinates = np.asarray(
        [
            [-1.1, 0.2, 0.4],
            [0.3, 1.4, -0.2],
            [1.7, -0.5, 0.8],
            [2.2, 0.4, -1.3],
        ],
        dtype=float,
    )
    angle = 0.71
    rotation = np.asarray(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    translated = first_coordinates @ rotation + np.asarray([7.0, -3.0, 2.5])
    first = {
        "atoms": ["C", "N", "O", "H"],
        "coordinates_angstrom": first_coordinates,
    }
    second = {
        "atoms": ["C", "N", "O", "H"],
        "coordinates_angstrom": translated,
    }

    assert conformer_rmsd(
        first,
        second,
        atom_indices=[1, 2, 3, 4],
    ) == pytest.approx(0.0, abs=1.0e-12)


def test_symmetry_aware_rmsd_resolves_proper_principal_axis_signs():
    first = {
        "atoms": ["C", "N", "O", "H"],
        "coordinates_angstrom": [
            [-1.1, 0.2, 0.4],
            [0.3, 1.4, -0.2],
            [1.7, -0.5, 0.8],
            [2.2, 0.4, -1.3],
        ],
    }
    second = {
        "atoms": ["C", "N", "O", "H"],
        "coordinates_angstrom": [
            [1.1, -0.2, 0.4],
            [-0.3, -1.4, -0.2],
            [-1.7, 0.5, 0.8],
            [-2.2, -0.4, -1.3],
        ],
    }

    assert conformer_rmsd(
        first,
        second,
        atom_indices=[1, 2, 3, 4],
    ) == pytest.approx(0.0, abs=1.0e-12)


def test_symmetry_aware_rmsd_treats_enantiomers_as_one_family_by_default():
    coordinates = np.asarray(
        [
            [-1.1, 0.2, 0.4],
            [0.3, 1.4, -0.2],
            [1.7, -0.5, 0.8],
            [2.2, 0.4, -1.3],
        ],
        dtype=float,
    )
    first = {
        "atoms": ["C", "N", "O", "H"],
        "coordinates_angstrom": coordinates,
    }
    mirrored = {
        "atoms": ["C", "N", "O", "H"],
        "coordinates_angstrom": coordinates * np.asarray([-1.0, 1.0, 1.0]),
    }

    assert conformer_rmsd(
        first,
        mirrored,
        atom_indices=[1, 2, 3, 4],
    ) == pytest.approx(0.0, abs=1.0e-12)
    assert conformer_rmsd(
        first,
        mirrored,
        atom_indices=[1, 2, 3, 4],
        enantiomer_equivalent=False,
    ) > 0.1


def test_symmetry_aware_rmsd_handles_degenerate_principal_axes():
    tetrahedron = np.asarray(
        [
            [1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
        ],
        dtype=float,
    )
    angle = 0.43
    rotation = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.0, np.cos(angle), -np.sin(angle)],
            [0.0, np.sin(angle), np.cos(angle)],
        ],
        dtype=float,
    )
    first = {
        "atoms": ["C", "C", "C", "C"],
        "coordinates_angstrom": tetrahedron,
    }
    second = {
        "atoms": ["C", "C", "C", "C"],
        "coordinates_angstrom": tetrahedron @ rotation,
    }

    assert conformer_rmsd(
        first,
        second,
        atom_indices=[1, 2, 3, 4],
    ) == pytest.approx(0.0, abs=1.0e-12)


def test_symmetry_aware_rmsd_scales_beyond_exhaustive_water_permutations():
    water = np.asarray(
        [[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.239987, 0.927297, 0.0]]
    )
    centers = np.asarray(
        [[-4, 0, 0], [-1, 2, 0], [0, -2, 1], [2, 1, -1], [4, -1, 0]],
        dtype=float,
    )
    coordinates = np.vstack([water + center for center in centers])
    order = [3, 0, 4, 1, 2]
    permuted = np.vstack(
        [coordinates[3 * index : 3 * index + 3] for index in order]
    )
    fragments = [
        list(range(3 * index + 1, 3 * index + 4)) for index in range(5)
    ]
    terminal_atoms = [
        [3 * index + 2, 3 * index + 3] for index in range(5)
    ]

    assert conformer_rmsd(
        {"atoms": ["O", "H", "H"] * 5, "coordinates_angstrom": coordinates},
        {"atoms": ["O", "H", "H"] * 5, "coordinates_angstrom": permuted},
        atom_indices=list(range(1, 16)),
        equivalent_atom_groups=terminal_atoms,
        equivalent_fragment_groups=[fragments],
    ) == pytest.approx(0.0, abs=1.0e-12)


def test_async_replica_exchange_rotates_replica_pairs():
    strategy = MonteCarloStrategy(
        (0.0,),
        ((-1.0, 1.0),),
        walkers=4,
        temperatures_hartree=(0.01, 0.02),
        replicas_per_temperature=2,
        asynchronous_replica_exchange=True,
    )
    strategy.energies[:] = 0.0
    strategy._attempt_replica_swaps()
    strategy.swap_round = 0
    strategy._attempt_replica_swaps()
    assert strategy.swap_attempted.tolist() == [2]
    assert strategy.swap_replica_cursor.tolist() == [2]


def test_sentinel_evaluates_zaff_cavity_population_in_parallel_order():
    from matrix_sentinel import evaluate_zaff_cavity_population

    class Functional:
        def evaluate(self, geometry, shape):
            energy = float(np.sum(geometry**2) + 0.01 * shape[0])
            return SimpleNamespace(
                energy_hartree=energy,
                coordinate_gradient_hartree_per_bohr=2.0 * geometry,
                components_hartree={"zaff": energy},
            )

    geometries = np.asarray(
        [
            [[0.0, 0.0, 0.0]],
            [[1.0, 0.0, 0.0]],
            [[2.0, 0.0, 0.0]],
        ]
    )
    result = evaluate_zaff_cavity_population(
        Functional(),
        geometries,
        np.arange(9.0),
        relax_cavity=False,
        workers=2,
    )
    np.testing.assert_allclose(result.energies_hartree, [0.0, 1.0, 4.0])
    assert result.converged == (True, True, True)
    assert len(result.coordinate_gradients_hartree_per_bohr) == 3


def test_rigid_solvent_analysis_module_reports_hydrogen_bonds_and_density():
    from matrix_sentinel import (
        RigidSolventAnalysisConfig,
        analyze_rigid_solvent_trajectory,
        hydrogen_bonds,
        tetrahedral_order,
    )

    oxygen = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [2.8, 0.0, 0.0],
            [-0.9333, 2.6399, 0.0],
            [-0.9333, -1.3199, 2.2862],
            [-0.9333, -1.3199, -2.2862],
        ]
    )
    frame = np.zeros((5, 3, 3))
    frame[:, 0, :] = oxygen
    frame[:, 1, :] = oxygen + np.asarray([1.0, 0.0, 0.0])
    frame[:, 2, :] = oxygen + np.asarray([-0.25, 0.968, 0.0])
    total, donated = hydrogen_bonds(frame)
    assert total >= 1
    assert donated.shape == (5,)
    assert tetrahedral_order(oxygen).shape == (5,)

    trajectory = np.repeat(frame[None, :, :, :], 2, axis=0)
    result = analyze_rigid_solvent_trajectory(
        trajectory,
        (20.0, 19.0, 18.0),
        (-0.8, 0.4, 0.4),
        config=RigidSolventAnalysisConfig(
            rdf_maximum_angstrom=4.5,
            rdf_bin_count=90,
            density_shell_count=8,
        ),
    )
    assert result.radius_angstrom.shape == (90,)
    assert result.central_site_density_angstrom3.shape == (8,)
    assert result.hydrogen_bonds_per_frame.tolist() == [total, total]
    assert result.tetrahedral_order.shape == (10,)


def test_solute_water_hydrogen_bonds_drive_site_resolved_clustering():
    from matrix_sentinel import (
        cluster_solute_solvent_hydrogen_bonds,
        solute_solvent_distance_descriptors,
        solute_solvent_hydrogen_bond_fingerprints,
        solute_solvent_hydrogen_bond_membership,
    )

    # A--H--Ow and Os--Hw--A are linear by construction.
    solute = np.asarray(
        [
            [0.0, 0.0, 0.0],  # acceptor A
            [5.0, 5.0, 0.0],  # donor D
            [4.0, 5.0, 0.0],  # donor H
        ]
    )
    solvent = np.asarray(
        [
            [
                [[2.8, 0.0, 0.0], [1.8, 0.0, 0.0], [3.0, 0.9, 0.0]],
                [[2.2, 5.0, 0.0], [2.4, 5.9, 0.0], [2.4, 4.1, 0.0]],
            ],
            [
                [[2.8, 0.0, 0.0], [1.8, 0.0, 0.0], [3.0, 0.9, 0.0]],
                [[8.0, 0.0, 0.0], [8.2, 0.9, 0.0], [8.2, -0.9, 0.0]],
            ],
            [
                [[8.0, 0.0, 0.0], [8.2, 0.9, 0.0], [8.2, -0.9, 0.0]],
                [[9.0, 0.0, 0.0], [9.2, 0.9, 0.0], [9.2, -0.9, 0.0]],
            ],
        ]
    )
    fingerprints = solute_solvent_hydrogen_bond_fingerprints(
        solute,
        solvent,
        solute_acceptor_sites=(0,),
        solute_donor_pairs=((1, 2),),
        solute_site_labels=("O7", "N0", "H6"),
    )
    assert fingerprints.feature_labels == (
        "solvent->solute:O7",
        "solute->N0-H6",
    )
    assert fingerprints.counts.tolist() == [[1, 1], [1, 0], [0, 0]]
    membership = solute_solvent_hydrogen_bond_membership(
        solute,
        solvent,
        solute_acceptor_sites=(0,),
        solute_donor_pairs=((1, 2),),
        solute_site_labels=("O7", "N0", "H6"),
    )
    assert membership.feature_labels == fingerprints.feature_labels
    assert membership.feature_membership.sum(axis=1).tolist() == [
        [1, 1],
        [1, 0],
        [0, 0],
    ]
    assert membership.molecule_membership.tolist() == [
        [True, True],
        [True, False],
        [False, False],
    ]
    clusters = cluster_solute_solvent_hydrogen_bonds(fingerprints)
    assert clusters.populations.tolist() == [1, 1, 1]
    assert sorted(map(tuple, clusters.hydrogen_bond_signatures)) == [
        (0, 0),
        (1, 0),
        (1, 1),
    ]
    descriptors = solute_solvent_distance_descriptors(
        solute,
        solvent,
        solute_sites=(0, 2),
        neighbors_per_site=2,
    )
    assert descriptors.shape == (3, 4)
    refined = cluster_solute_solvent_hydrogen_bonds(
        fingerprints,
        geometric_descriptors=descriptors,
        geometric_rms_threshold=0.25,
    )
    assert np.sum(refined.populations) == 3


def test_radial_first_shell_contact_has_no_angle_gate_or_double_counting():
    from matrix_sentinel import (
        solute_solvent_hydrogen_bond_fingerprints,
        solute_solvent_hydrogen_bond_membership,
    )

    solute = np.asarray([[0.0, 0.0, 0.0]])
    # Both hydrogens of the same water lie within 2.7 A of the solute
    # acceptor, but neither O-H...A angle reaches 135 degrees.
    solvent = np.asarray(
        [[[[0.0, 2.0, 0.0], [0.8, 1.5, 0.0], [-0.8, 1.5, 0.0]]]]
    )
    angular = solute_solvent_hydrogen_bond_fingerprints(
        solute,
        solvent,
        solute_acceptor_sites=(0,),
        solute_donor_pairs=(),
        maximum_hydrogen_acceptor_distance_angstrom=2.70,
        minimum_donor_angle_degree=135.0,
    )
    radial = solute_solvent_hydrogen_bond_fingerprints(
        solute,
        solvent,
        solute_acceptor_sites=(0,),
        solute_donor_pairs=(),
        maximum_hydrogen_acceptor_distance_angstrom=2.70,
        minimum_donor_angle_degree=None,
    )
    membership = solute_solvent_hydrogen_bond_membership(
        solute,
        solvent,
        solute_acceptor_sites=(0,),
        solute_donor_pairs=(),
        maximum_hydrogen_acceptor_distance_angstrom=2.70,
        minimum_donor_angle_degree=None,
    )
    assert angular.counts.tolist() == [[0]]
    assert radial.counts.tolist() == [[1]]
    assert membership.molecule_membership.tolist() == [[True]]


def test_geometric_first_shell_is_independent_of_hydrogen_bond_sites():
    from matrix_sentinel import solute_solvent_radial_shell_membership

    solute = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
        ]
    )
    solvent = np.asarray(
        [
            [
                [[6.6, 0.0, 0.0], [7.4, 0.0, 0.0], [6.9, 0.8, 0.0]],
                [[0.0, 3.4, 0.0], [0.0, 2.6, 0.0], [0.8, 3.7, 0.0]],
                [[0.0, 4.0, 0.0], [0.0, 3.2, 0.0], [0.8, 4.3, 0.0]],
            ]
        ]
    )
    membership = solute_solvent_radial_shell_membership(
        solute,
        solvent,
        maximum_distance_angstrom=2.70,
    )
    # The first water is selected through O...solute proximity and the second
    # through H...solute proximity; the third has no atom inside the shell.
    assert membership.tolist() == [[True, True, False]]


def test_hydrogen_bond_pairs_expose_donor_and_acceptor_identity():
    from matrix_sentinel import hydrogen_bond_pairs, hydrogen_bonds

    frame = np.asarray(
        [
            [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
            [[2.70, 0.0, 0.0], [3.66, 0.0, 0.0], [2.46, 0.93, 0.0]],
        ]
    )
    donors, acceptors = hydrogen_bond_pairs(frame)
    total, donated = hydrogen_bonds(frame)
    assert donors.tolist() == [0]
    assert acceptors.tolist() == [1]
    assert total == 1
    assert donated.tolist() == [1, 0]


def test_local_solvent_environment_analysis_is_geometry_invariant():
    from matrix_sentinel import analyze_local_solvent_environments

    water = np.asarray(
        [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]
    )
    centers = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [2.70, 0.0, 0.0],
            [-2.80, 0.0, 0.0],
            [0.0, 2.85, 0.0],
            [0.0, 0.0, 2.90],
            [0.0, 0.0, -2.95],
        ]
    )
    frame = water[None, :, :] + centers[:, None, :]
    rotation = np.asarray(
        [
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    trajectory = np.stack((frame, frame @ rotation.T))
    result = analyze_local_solvent_environments(
        trajectory,
        (10.0, 10.0, 10.0),
        shell_cutoff_angstrom=3.20,
        descriptor_neighbors=5,
        workers=2,
    )
    assert result.reference_molecule_indices.tolist() == [0, 0]
    assert [len(shell) for shell in result.reference_shell_indices] == [5, 5]
    assert len(result.reference_hydrogen_bonded_indices) == 2
    assert result.reference_signatures[0].tolist() == result.reference_signatures[
        1
    ].tolist()
    assert np.allclose(
        result.reference_descriptors[0],
        result.reference_descriptors[1],
    )
    assert len(result.geometric_neighbor_counts) == 12


def test_automatic_hydrogen_pi_detection_discovers_planar_ring_contact():
    angles = np.arange(6, dtype=float) * np.pi / 3.0
    ring = np.column_stack((1.4 * np.cos(angles), 1.4 * np.sin(angles), np.zeros(6)))
    coordinates = np.vstack((ring, [[0.0, 0.0, 3.0], [0.0, 0.0, 2.0]]))
    elements = ["C"] * 6 + ["N", "H"]
    bonds = [[index + 1, (index + 1) % 6 + 1] for index in range(6)] + [[7, 8]]
    interactions = automatic_hydrogen_pi_interactions(coordinates, elements, bonds)
    assert len(interactions) == 1
    assert interactions[0]["donor"] == 7
    assert interactions[0]["hydrogen"] == 8
    assert interactions[0]["acceptor_pi_group"] == [1, 2, 3, 4, 5, 6]


def test_solvent_network_penalty_is_a_soft_pareto_feature():
    point = {
        "cartesian": {
            "coordinates_angstrom": [
                [0.0, 0.0, 0.0], [0.0, 0.0, 1.0],
                [2.7, 0.0, 0.0], [2.7, 0.0, 1.0],
                [6.0, 0.0, 0.0], [6.0, 0.0, 1.0],
            ]
        }
    }
    config = {
        "features": [
            {
                "name": "network",
                "kind": "solvent-network-penalty",
                "solute_atoms": [1, 2],
                "solvent_molecules": [[3, 4], [5, 6]],
                "interactions": [
                    {"kind": "contact", "atoms": [1, 3], "distance_cutoff_angstrom": 3.0}
                ],
            }
        ],
        "biases": [],
    }
    _energy, features = feature_objective_hartree(point, config=config)
    assert dict((name, value) for name, value, _ in features)["network"] == pytest.approx(1.0)


def test_halogen_bond_fitness_is_directional_and_pareto_compatible():
    coordinates = np.asarray([[0.0, 0.0, 0.0], [1.8, 0.0, 0.0], [5.1, 0.0, 0.0]])
    interaction = {"kind": "halogen-bond", "anchor": 1, "halogen": 2, "acceptor": 3}
    score = halogen_bond_interaction_score(
        interaction,
        coordinates=coordinates,
        index_base=1,
        defaults={
            "xb_distance_cutoff_angstrom": 3.5,
            "xb_distance_width_angstrom": 0.25,
            "xb_angle_center_degrees": 180.0,
            "xb_angle_width_degrees": 20.0,
        },
    )
    assert score > 0.6
    point = {"cartesian": {"coordinates_angstrom": coordinates.tolist()}}
    _energy, features = feature_objective_hartree(
        point,
        config={
            "features": [
                {
                    "name": "xb",
                    "kind": "halogen-bond",
                    "coefficient_kcal_mol": 0.0,
                    "interactions": [interaction],
                }
            ],
            "biases": [],
        },
    )
    assert dict((name, value) for name, value, _ in features)["xb"] == pytest.approx(score)
