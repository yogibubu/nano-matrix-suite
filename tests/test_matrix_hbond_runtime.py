from __future__ import annotations

import numpy as np

from matrix_chem import (
    build_topology_objects,
    perceive_proton_transfer_bridges,
    prepare_hydrogen_bond_recognition,
    pseudo_bond_pairs,
)


def test_shared_hydrogen_cutoff_uses_element_specific_covalent_radii():
    linear = np.asarray(((-1.25, 0.0, 0.0), (0.0, 0.0, 0.0), (1.25, 0.0, 0.0)))

    for numbers in ((7, 1, 7), (8, 1, 8), (15, 1, 15), (16, 1, 16), (7, 1, 8)):
        assert perceive_proton_transfer_bridges(numbers, linear, ()) == ((1, 0, 2),)

    too_long_for_oxygen = np.asarray(
        ((-1.60, 0.0, 0.0), (0.0, 0.0, 0.0), (1.60, 0.0, 0.0))
    )
    assert perceive_proton_transfer_bridges((8, 1, 8), too_long_for_oxygen, ()) == ()


def test_non_linear_or_asymmetric_nops_contacts_are_not_shared_bridges():
    bent = np.asarray(((-1.20, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 1.20, 0.0)))
    asymmetric = np.asarray(((-1.00, 0.0, 0.0), (0.0, 0.0, 0.0), (1.50, 0.0, 0.0)))

    assert perceive_proton_transfer_bridges((8, 1, 8), bent, ()) == ()
    assert perceive_proton_transfer_bridges((8, 1, 8), asymmetric, ()) == ()


def test_bent_symmetric_proton_transfer_bridge_is_retained_above_140_degrees():
    coordinates = np.asarray(
        (
            (-1.300854, 0.846345, 0.0),
            (0.0, 1.220202, 0.0),
            (1.300854, 0.846345, 0.0),
        )
    )

    assert perceive_proton_transfer_bridges((8, 1, 8), coordinates, ()) == ((1, 0, 2),)


def test_diborane_bridge_hydrogens_are_bivalent_in_discrete_topology():
    numbers = (5, 5, 1, 1, 1, 1, 1, 1)
    coordinates = np.asarray(
        (
            (-0.89, 0.00, 0.00),
            (0.89, 0.00, 0.00),
            (0.00, 0.98, 0.00),
            (0.00, -0.98, 0.00),
            (-1.44, 0.00, 1.05),
            (-1.44, 0.00, -1.05),
            (1.44, 0.00, 1.05),
            (1.44, 0.00, -1.05),
        )
    )

    _continuous, discrete, rings, _synthons, _aromaticity = build_topology_objects(
        coordinates,
        numbers,
    )

    assert discrete.hydrogen_bridges == ((2, 0, 1), (3, 0, 1))
    assert discrete.adjacency[2] == {0, 1}
    assert discrete.adjacency[3] == {0, 1}
    assert all(len(discrete.adjacency[index]) == 1 for index in (4, 5, 6, 7))
    assert len(rings.rings) == 2
    assert pseudo_bond_pairs(numbers, coordinates, discrete.bonds) == ()


def test_proton_bridge_excludes_a_nearby_third_structural_centre():
    numbers = (8, 8, 15, 1)
    coordinates = np.asarray(
        (
            (-1.20, 0.00, 0.00),
            (1.20, 0.00, 0.00),
            (0.00, 1.65, 0.00),
            (0.00, 0.00, 0.00),
        )
    )

    _continuous, discrete, _rings, _synthons, _aromaticity = build_topology_objects(
        coordinates,
        numbers,
    )

    assert discrete.hydrogen_bridges == ((3, 0, 1),)
    assert discrete.adjacency[3] == {0, 1}
    assert (2, 3) not in discrete.bonds


def test_central_proton_bridge_is_detected_without_inventing_covalent_bonds():
    numbers = (8, 1, 8)
    bonds = ()
    coordinates = np.asarray(((-1.20, 0.0, 0.0), (0.0, 0.0, 0.0), (1.20, 0.0, 0.0)))

    assert perceive_proton_transfer_bridges(numbers, coordinates, bonds) == ((1, 0, 2),)
    plan = prepare_hydrogen_bond_recognition(numbers, bonds)
    contacts = plan.new_pair_list(skin_angstrom=0.0).perceive(coordinates)
    assert [(item.donor, item.hydrogen, item.acceptor) for item in contacts] == [(0, 1, 2)]
    pseudo_pairs = pseudo_bond_pairs(numbers, coordinates, bonds)
    assert ((0, 1), "INTRAMOLECULAR_PROTON_BRIDGE") in pseudo_pairs
    assert ((1, 2), "INTRAMOLECULAR_PROTON_BRIDGE") in pseudo_pairs


def test_spatial_proton_bridge_search_preserves_many_distant_fragments():
    fragment = np.asarray(((-1.20, 0.0, 0.0), (0.0, 0.0, 0.0), (1.20, 0.0, 0.0)))
    coordinates = np.concatenate([
        fragment + np.asarray((10.0 * index, 0.0, 0.0))
        for index in range(50)
    ])
    numbers = (8, 1, 8) * 50
    assert perceive_proton_transfer_bridges(numbers, coordinates, ()) == tuple(
        (3 * index + 1, 3 * index, 3 * index + 2)
        for index in range(50)
    )


def test_reusable_hbond_pair_list_rebuilds_only_after_half_skin_displacement():
    numbers = (8, 1, 1, 8, 1, 1)
    bonds = ((0, 1), (0, 2), (3, 4), (3, 5))
    coordinates = np.asarray(
        (
            (0.0000, 0.0000, 0.0000),
            (0.9572, 0.0000, 0.0000),
            (-0.2400, 0.9273, 0.0000),
            (2.8072, 0.0000, 0.0000),
            (3.7644, 0.0000, 0.0000),
            (2.5672, 0.9273, 0.0000),
        )
    )
    runtime = prepare_hydrogen_bond_recognition(numbers, bonds)
    pair_list = runtime.new_pair_list(skin_angstrom=0.4)

    assert len(pair_list.perceive(coordinates)) == 1
    assert pair_list.rebuild_count == 1
    shifted = coordinates.copy()
    shifted[:, 1] += 0.1
    assert len(pair_list.perceive(shifted)) == 1
    assert pair_list.rebuild_count == 1
    shifted[:, 1] += np.linspace(0.0, 0.25, len(shifted))
    pair_list.perceive(shifted)
    assert pair_list.rebuild_count == 2


def test_configured_sites_extend_shared_runtime_to_chloroform():
    numbers = (6, 1, 17, 17, 17, 6, 1, 17, 17, 17)
    bonds = (
        (0, 1), (0, 2), (0, 3), (0, 4),
        (5, 6), (5, 7), (5, 8), (5, 9),
    )
    coordinates = np.asarray(
        (
            (0.0, 0.0, 0.0), (1.1, 0.0, 0.0),
            (-0.6, 1.6, 0.0), (-0.6, -0.8, 1.4), (-0.6, -0.8, -1.4),
            (4.7, 0.0, 0.0), (5.8, 0.0, 0.0),
            (2.9, 0.0, 0.0), (5.3, 1.5, 0.0), (5.3, -1.5, 0.0),
        )
    )
    default = prepare_hydrogen_bond_recognition(numbers, bonds)
    configured = prepare_hydrogen_bond_recognition(
        numbers,
        bonds,
        donor_hydrogens=((0, 1),),
        acceptor_atoms=(7,),
    )

    assert default.new_pair_list().perceive(coordinates) == ()
    contacts = configured.new_pair_list().perceive(coordinates)
    assert len(contacts) == 1
    assert (contacts[0].donor, contacts[0].hydrogen, contacts[0].acceptor) == (
        0, 1, 7
    )


def test_zaff_reuses_shared_hbond_pair_list_without_reentering_oracle_workflow():
    from matrix_architect import compile_zaff_seed_model
    from matrix_oracle import evaluate_water_hydrogen_bond_charge_response
    from matrix_zaff import ZaffSeedDynamicsRuntime

    coordinates = np.asarray(
        (
            (0.0000, 0.0000, 0.0000),
            (0.9572, 0.0000, 0.0000),
            (-0.2400, 0.9273, 0.0000),
            (2.8072, 0.0000, 0.0000),
            (3.7644, 0.0000, 0.0000),
            (2.5672, 0.9273, 0.0000),
        )
    )
    model = compile_zaff_seed_model(
        ("O", "H", "H", "O", "H", "H"),
        coordinates,
        (-0.84844, 0.42422, 0.42422) * 2,
    )
    runtime = ZaffSeedDynamicsRuntime(
        model,
        charge_response_model="water_hbond_surrogate",
        water_charge_response_evaluator=(
            evaluate_water_hydrogen_bond_charge_response
        ),
    )

    first = runtime.evaluate(coordinates)
    second = runtime.evaluate(coordinates + np.asarray((0.0, 0.05, 0.0)))

    assert first.execution["polarization_backend"] == (
        "MATRIX_SHARED_LOCAL_HBOND_RESPONSE"
    )
    assert first.execution["hbond_pair_list_rebuild_count"] == 1
    assert second.execution["hbond_pair_list_rebuild_count"] == 1
