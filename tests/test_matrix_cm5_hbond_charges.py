from __future__ import annotations

import numpy as np

from matrix_chem import (
    load_cm5_hydrogen_bond_charge_table,
    prepare_cm5_hydrogen_bond_charge_model,
    tune_cm5_hydrogen_bond_charges,
)


WATER_DIMER_NUMBERS = (8, 1, 1, 8, 1, 1)
WATER_DIMER_BONDS = ((0, 1), (0, 2), (3, 4), (3, 5))
WATER_DIMER_COORDINATES = np.asarray(
    (
        (0.0000, 0.0000, 0.0000),
        (0.9572, 0.0000, 0.0000),
        (-0.2400, 0.9273, 0.0000),
        (2.8072, 0.0000, 0.0000),
        (3.7644, 0.0000, 0.0000),
        (2.5672, 0.9273, 0.0000),
    )
)


def test_shared_table_is_the_statistical_4_by_5_runtime_resource():
    table = load_cm5_hydrogen_bond_charge_table()

    assert len(table.rules) == 20
    assert table.total_observations == 320
    assert {rule.observation_count for rule in table.rules} == {16}
    assert max(rule.maximum_bootstrap_half_width_e for rule in table.rules) <= 0.0080
    assert (
        max(
            rule.maximum_leave_one_environment_out_shift_e
            for rule in table.rules
        )
        <= 0.0085
    )


def test_any_matrix_tool_can_tune_intrinsic_cm5_charges_in_one_call():
    intrinsic = np.asarray((-0.67, 0.335, 0.335) * 2)
    result = tune_cm5_hydrogen_bond_charges(
        WATER_DIMER_NUMBERS,
        WATER_DIMER_COORDINATES,
        WATER_DIMER_BONDS,
        intrinsic,
    )

    assert result.contact_classes == (("OH", "O"),)
    assert len(result.contacts) == 1
    assert np.linalg.norm(result.polarization_delta_e) > 0.0
    assert np.linalg.norm(result.charge_transfer_delta_e) > 0.0
    np.testing.assert_allclose(
        result.charges_e,
        intrinsic + result.polarization_delta_e + result.charge_transfer_delta_e,
        atol=1.0e-14,
    )
    assert abs(np.sum(result.charges_e) - np.sum(intrinsic)) < 1.0e-12


def test_environment_polarized_cm5_is_an_exact_reference_round_trip():
    intrinsic = np.asarray((-0.67, 0.335, 0.335) * 2)
    observed = tune_cm5_hydrogen_bond_charges(
        WATER_DIMER_NUMBERS,
        WATER_DIMER_COORDINATES,
        WATER_DIMER_BONDS,
        intrinsic,
    ).charges_e
    model = prepare_cm5_hydrogen_bond_charge_model(
        WATER_DIMER_NUMBERS,
        WATER_DIMER_COORDINATES,
        WATER_DIMER_BONDS,
        observed,
        reference_kind="environment_polarized",
    )

    np.testing.assert_allclose(
        model.evaluate(WATER_DIMER_COORDINATES).charges_e,
        observed,
        atol=2.0e-12,
    )
    assert model.pair_list.rebuild_count == 1
    displaced = WATER_DIMER_COORDINATES.copy()
    displaced[3:, 0] += 0.10
    changed = model.evaluate(displaced)
    assert model.pair_list.rebuild_count == 1
    assert not np.allclose(changed.charges_e, observed)


def test_carbonyl_acceptor_class_can_use_mayer_order_or_geometry():
    numbers = (8, 1, 6, 8, 1, 1)
    bonds = ((0, 1), (2, 3), (2, 4), (2, 5))
    coordinates = np.asarray(
        (
            (0.000, 0.000, 0.000),
            (0.960, 0.000, 0.000),
            (3.360, 0.000, 0.000),
            (2.810, 0.000, 0.000),
            (3.750, 0.900, 0.000),
            (3.750, -0.900, 0.000),
        )
    )
    result = tune_cm5_hydrogen_bond_charges(
        numbers,
        coordinates,
        bonds,
        (-0.65, 0.65, -0.10, -0.45, 0.275, 0.275),
        bond_orders={(2, 3): 1.8},
    )

    assert result.contact_classes == (("OH", "C=O"),)
