from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pytest

from matrix_chem import (
    MolecularGeometry,
    build_atom_transfer_reactive_block,
    build_endpoint_primitive_partition,
    partition_reaction_topology,
    reaction_atlas,
    reaction_atlas_entry,
    read_xyz,
    validate_transition_state_exploration_campaign,
)


ROOT = Path(__file__).resolve().parents[1]
LCB25 = ROOT / "data" / "lcb26" / "l1_geometries" / "records"
PYRIDONE = LCB25 / "00490_2_tautomers_91bdfbe3c5.xyz"
HYDROXYPYRIDINE = LCB25 / "00515_2hyp_88a81b6313.xyz"
PYRIDONE_TO_HYDROXYPYRIDINE = (0, 1, 2, 3, 4, 9, 5, 6, 11, 7, 8, 10)


def test_reaction_atlas_has_executable_atom_transfer_and_barrierless_atom_loss():
    identifiers = {entry.class_id for entry in reaction_atlas()}
    assert "ATOM_TRANSFER" in identifiers
    assert reaction_atlas_entry("ATOM_TRANSFER").executable
    assert reaction_atlas_entry("ATOM_TRANSFER").stationary_policy == "INDEX_ONE"
    assert reaction_atlas_entry("ATOM_ELIMINATION").stationary_policy == "NO_TS_DEFAULT"
    assert reaction_atlas_entry("CONFORMATIONAL_TRANSITION").executable
    assert reaction_atlas_entry("NONCOVALENT_REORIENTATION").executable


def test_ts_exploration_campaign_covers_every_reaction_atlas_class():
    campaign_path = (
        ROOT
        / "packages"
        / "matrix-chem"
        / "src"
        / "matrix_chem"
        / "data"
        / "ts_exploration_campaign_v1.json"
    )
    campaign = json.loads(campaign_path.read_text(encoding="utf-8"))
    validate_transition_state_exploration_campaign(campaign)
    covered = {case["reaction_class_id"] for case in campaign["cases"]}
    atlas = {entry.class_id for entry in reaction_atlas()}

    assert campaign["default_image_count"] == 7
    assert covered == atlas
    assert {tier["tier"] for tier in campaign["tiers"]} == {0, 1, 2, 3}


def test_identical_connected_topology_is_a_conformational_transition():
    start = MolecularGeometry(
        atoms=("O", "H", "H"),
        coordinates_angstrom=np.asarray(((0.0, 0.0, 0.0), (0.96, 0.0, 0.0), (-0.24, 0.93, 0.0))),
    )
    end = MolecularGeometry(
        atoms=start.atoms,
        coordinates_angstrom=np.asarray(((0.0, 0.0, 0.0), (0.92, 0.28, 0.0), (-0.48, 0.83, 0.0))),
    )

    topology = partition_reaction_topology(start, end)

    assert topology.reaction_class_id == "CONFORMATIONAL_TRANSITION"
    assert topology.mobile_atoms == ()
    assert topology.broken_edges == ()
    assert topology.formed_edges == ()


def test_identical_disconnected_topology_is_a_noncovalent_reorientation():
    start = MolecularGeometry(
        atoms=("H", "H", "H", "H"),
        coordinates_angstrom=np.asarray(
            ((-0.37, 0.0, 0.0), (0.37, 0.0, 0.0), (3.0, -0.37, 0.0), (3.0, 0.37, 0.0))
        ),
    )
    end = MolecularGeometry(
        atoms=start.atoms,
        coordinates_angstrom=np.asarray(
            ((-0.37, 0.0, 0.0), (0.37, 0.0, 0.0), (3.2, 0.0, -0.37), (3.2, 0.0, 0.37))
        ),
    )

    topology = partition_reaction_topology(start, end)

    assert topology.reaction_class_id == "NONCOVALENT_REORIENTATION"
    assert topology.mobile_atoms == (2, 3)
    assert topology.fixed_atoms == (0, 1)


def test_lcb25_tautomer_pair_is_one_atom_transfer_between_n_and_o():
    pyridone = read_xyz(PYRIDONE)
    hydroxypyridine = read_xyz(HYDROXYPYRIDINE)
    topology = partition_reaction_topology(
        pyridone,
        hydroxypyridine,
        atom_mapping=PYRIDONE_TO_HYDROXYPYRIDINE,
    )

    assert topology.reaction_class_id == "ATOM_TRANSFER"
    assert topology.mobile_atoms == (8,)
    assert topology.broken_edges == ((8, 10),)
    assert topology.formed_edges == ((8, 11),)
    assert topology.start_anchor_atoms == (10,)
    assert topology.end_anchor_atoms == (11,)
    assert 10 in topology.start_domain_atoms
    assert 11 in topology.end_domain_atoms


def test_lcb25_atom_transfer_separates_common_and_reactive_definitions():
    pyridone = read_xyz(PYRIDONE)
    hydroxypyridine = read_xyz(HYDROXYPYRIDINE)
    topology = partition_reaction_topology(
        pyridone,
        hydroxypyridine,
        atom_mapping=PYRIDONE_TO_HYDROXYPYRIDINE,
    )
    coordinates = build_endpoint_primitive_partition(
        pyridone,
        hydroxypyridine,
        topology,
    )

    assert coordinates.common
    assert coordinates.start_reactive
    assert coordinates.end_reactive
    assert all(8 in primitive.atoms for primitive in coordinates.start_reactive)
    assert all(8 in primitive.atoms for primitive in coordinates.end_reactive)
    assert any(
        primitive.kind == "bond" and set(primitive.atoms) == {8, 10}
        for primitive in coordinates.start_reactive
    )
    assert any(
        primitive.kind == "bond" and set(primitive.atoms) == {8, 11}
        for primitive in coordinates.end_reactive
    )

    reactive = build_atom_transfer_reactive_block(
        pyridone,
        hydroxypyridine,
        topology,
        coordinates,
    )
    assert reactive.reactive_rank == 3
    assert reactive.start_projected_rank == 3
    assert reactive.end_projected_rank == 3
    assert len(reactive.transformation) == 3
    assert all(len(row) == 6 for row in reactive.transformation)
    assert reactive.endpoint_displacement[0] > 0.0
    transformation = np.asarray(reactive.transformation)
    np.testing.assert_allclose(transformation[:2, (2, 5)], 0.0, atol=1.0e-14)
    np.testing.assert_allclose(transformation[2, (0, 1, 3, 4)], 0.0, atol=1.0e-14)
    assert reactive.source_labels[2].startswith("SIN[")
    assert reactive.source_labels[5].startswith("SIN[")
    assert reactive.endpoint_displacement[2] == pytest.approx(0.0, abs=1.0e-12)
    assert reactive.minimum_singular_value_start > 0.0
    assert reactive.minimum_singular_value_end > 0.0


def test_single_atom_elimination_is_classified_as_no_ts_by_default():
    start = MolecularGeometry(
        atoms=("C", "H", "H", "H", "H"),
        coordinates_angstrom=np.asarray(
            (
                (0.0, 0.0, 0.0),
                (0.63, 0.63, 0.63),
                (-0.63, -0.63, 0.63),
                (-0.63, 0.63, -0.63),
                (0.63, -0.63, -0.63),
            )
        ),
    )
    end_coordinates = start.coordinates_angstrom.copy()
    end_coordinates[4] = (4.0, 0.0, 0.0)
    end = MolecularGeometry(atoms=start.atoms, coordinates_angstrom=end_coordinates)

    topology = partition_reaction_topology(start, end)

    assert topology.reaction_class_id == "ATOM_ELIMINATION"
    assert topology.mobile_atoms == (4,)
    assert reaction_atlas_entry(topology.reaction_class_id).stationary_policy == "NO_TS_DEFAULT"


def test_diatomic_elimination_keeps_the_two_atom_product_as_one_mobile_domain():
    start = MolecularGeometry(
        atoms=("C", "C", "H", "H"),
        coordinates_angstrom=np.asarray(
            ((-0.75, 0.0, 0.0), (0.75, 0.0, 0.0), (-1.82, 0.0, 0.0), (1.82, 0.0, 0.0))
        ),
    )
    end = MolecularGeometry(
        atoms=start.atoms,
        coordinates_angstrom=np.asarray(
            ((-0.65, 0.0, 0.0), (0.65, 0.0, 0.0), (0.0, 4.0, 0.0), (0.0, 4.74, 0.0))
        ),
    )

    topology = partition_reaction_topology(start, end)

    assert topology.reaction_class_id == "DIATOMIC_ELIMINATION"
    assert topology.mobile_atoms == (2, 3)
    assert topology.broken_edges == ((0, 2), (1, 3))
    assert topology.formed_edges == ((2, 3),)


def test_substitution_distinguishes_incoming_and_leaving_mobile_components():
    start = MolecularGeometry(
        atoms=("C", "H", "H", "H", "Br", "Cl"),
        coordinates_angstrom=np.asarray(
            (
                (0.0, 0.0, 0.0),
                (0.0, 1.05, 0.0),
                (0.91, -0.53, 0.0),
                (-0.91, -0.53, 0.0),
                (0.0, 0.0, 1.94),
                (0.0, 0.0, -4.0),
            )
        ),
    )
    end_coordinates = start.coordinates_angstrom.copy()
    end_coordinates[4] = (0.0, 0.0, 4.0)
    end_coordinates[5] = (0.0, 0.0, -1.78)
    end = MolecularGeometry(atoms=start.atoms, coordinates_angstrom=end_coordinates)

    topology = partition_reaction_topology(start, end)

    assert topology.reaction_class_id == "SUBSTITUTION"
    assert topology.mobile_atoms == (4, 5)
    assert topology.broken_edges == ((0, 4),)
    assert topology.formed_edges == ((0, 5),)
