from __future__ import annotations

import numpy as np
import pytest

from matrix_oracle import (
    HydrogenBondChargeContact,
    PopulationFragmentResult,
    assemble_overlapping_cm5_mayer,
    evaluate_hydrogen_bond_charge_response,
    plan_overlapping_population_fragments,
    prepare_oracle_electrostatics,
    standard_cm5_mayer_request,
)

ANGSTROM_TO_BOHR = 1.8897261254578281

WATER_NUMBERS = (8, 1, 1)
WATER_COORDINATES = np.asarray(
    [[0.000000, 0.000000, 0.000000], [0.957200, 0.000000, 0.000000], [-0.239987, 0.927297, 0.000000]]
)


def test_standard_population_request_is_one_fixed_cm5_mayer_level():
    request = standard_cm5_mayer_request()
    assert request["method"] == "PBE0"
    assert request["accuracy_level"] == "L0"
    assert request["basis"] == "def2-TZVP"
    assert request["pseudopotential"] == "NONE_ALL_ELECTRON"
    assert request["required_observables"] == ["CM5_CHARGES", "MAYER_BOND_ORDERS"]
    assert request["population_analyzer"] == "APOC"
    assert request["basis_convergence_contract"].startswith("SINGLE_L0_REFERENCE")
    assert request["extrapolation_role"] == "REFERENCE_ONLY"
    assert request["required_electronic_state"][-2:] == [
        "NATURAL_ORBITALS",
        "NATURAL_OCCUPATIONS",
    ]
    assert "PNO_REQUIRES_PAIR_CONSTRUCTION" in request["natural_orbital_contract"]

    heavy = standard_cm5_mayer_request(atomic_numbers=(6, 53))
    assert heavy["basis"] == "def2-TZVP"
    assert heavy["pseudopotential"] == "def2-ECP_Rb-Rn"

    mp2 = standard_cm5_mayer_request(
        accuracy_level="L1",
        basis="cc-pVTZ",
        atomic_numbers=(1, 8),
    )
    assert mp2["density_contract"] == "MP2_ONE_PARTICLE_DENSITY"
    assert mp2["pair_correlation_artifacts"] == [
        "MP2_T2_AMPLITUDES",
        "MP2_PAIR_DENSITIES",
    ]
    assert mp2["basis_convergence_contract"].startswith("MP2_CARDINAL")
    assert mp2["extrapolation_role"] == "PRIMARY_CORRELATED_EXTRAPOLATION_LEVEL"
    assert "PNO_READY" in mp2["natural_orbital_contract"]
    assert mp2["pl1_compatibility"].startswith("REQUIRES_RECALIBRATION")

    with pytest.raises(ValueError, match="has not been standardized"):
        standard_cm5_mayer_request(accuracy_level="L1", atomic_numbers=(1, 8))

    with pytest.raises(ValueError, match="beyond Rn"):
        standard_cm5_mayer_request(atomic_numbers=(1, 92))


def test_oracle_electrostatics_equalizes_equivalent_hydrogens_and_neutralizes_group():
    result = prepare_oracle_electrostatics(WATER_NUMBERS, WATER_COORDINATES)

    assert result.charge_source == "ORACLE electronegativity estimate"
    assert result.bond_order_source == "ORACLE Pauling estimate"
    assert result.atom_type_ids[1] == result.atom_type_ids[2]
    assert result.intrinsic_charges_e[1] == pytest.approx(result.intrinsic_charges_e[2])
    assert np.sum(result.intrinsic_charges_e) == pytest.approx(0.0, abs=1.0e-12)
    assert len(result.charge_groups) == 1
    assert result.charge_groups[0].neutral
    assert result.projection.maximum_constraint_residual_e < 1.0e-12


def test_complete_cm5_mayer_level_is_selected_as_an_indivisible_pair():
    result = prepare_oracle_electrostatics(
        WATER_NUMBERS,
        WATER_COORDINATES,
        cm5_charges_e=(-0.57, 0.29, 0.28),
        mayer_bond_orders={(0, 1): 0.91, (0, 2): 0.89},
    )

    assert result.charge_source == "APOC CM5"
    assert result.bond_order_source == "APOC Mayer"
    assert result.source_charges_e.tolist() == pytest.approx([-0.57, 0.29, 0.28])
    assert result.intrinsic_charges_e[1] == pytest.approx(result.intrinsic_charges_e[2])


def test_reference_cm5_hbond_response_is_an_exact_depolarize_reconstruct_roundtrip():
    numbers = (8, 1, 1, 8, 1, 1)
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
    baseline = np.asarray((-0.57, 0.285, 0.285) * 2)
    contact = HydrogenBondChargeContact(
        donor=0,
        hydrogen=1,
        acceptor=3,
        donor_polarization_response_e=((0, -0.03), (1, 0.03)),
        acceptor_polarization_response_e=((3, -0.02), (4, 0.01), (5, 0.01)),
        charge_transfer_e=0.04,
        reference_distance_angstrom=1.85,
    )
    reference_response = evaluate_hydrogen_bond_charge_response(
        coordinates * ANGSTROM_TO_BOHR,
        np.zeros(6),
        (contact,),
    )
    observed_cm5 = baseline + reference_response.charges_e

    result = prepare_oracle_electrostatics(
        numbers,
        coordinates,
        cm5_charges_e=observed_cm5,
        mayer_bond_orders={
            (0, 1): 0.9,
            (0, 2): 0.9,
            (3, 4): 0.9,
            (3, 5): 0.9,
        },
        hydrogen_bond_responses=(contact,),
    )

    np.testing.assert_allclose(result.intrinsic_charges_e, baseline, atol=2.0e-14)
    np.testing.assert_allclose(result.physical_charges_e, observed_cm5, atol=2.0e-14)
    assert result.reference_reconstruction_residual_e < 2.0e-14
    assert result.projected_reference_residual_e < 2.0e-14
    contract = result.reference_fluctuation
    assert contract.schema == "matrix.oracle.reference_charge_fluctuation.v1"
    assert contract.observation == "environment_polarized"
    assert contract.contact_triplets == ((0, 1, 3),)
    assert contract.contact_strengths == pytest.approx((1.0,))
    np.testing.assert_allclose(contract.no_hbond_charges_e, baseline, atol=2.0e-14)
    assert contract.to_record()["roundtrip_residual_e"] < 2.0e-14


def test_fragment_population_assembly_uses_overlap_and_conserves_total_charge():
    fragments = (
        PopulationFragmentResult(
            identifier="left",
            atoms=(0, 1, 2),
            core_atoms=(0, 1),
            cm5_charges_e=(-0.20, 0.10, 0.11),
            mayer_bond_orders=((0, 1, 1.0), (1, 2, 1.1)),
        ),
        PopulationFragmentResult(
            identifier="right",
            atoms=(1, 2, 3),
            core_atoms=(2, 3),
            cm5_charges_e=(0.12, 0.09, -0.19),
            mayer_bond_orders=((1, 2, 0.9), (2, 3, 1.0)),
        ),
    )
    result = assemble_overlapping_cm5_mayer(
        4,
        ((0, 1), (1, 2), (2, 3)),
        fragments,
        total_charge_e=0.0,
    )

    assert np.sum(result.cm5_charges_e) == pytest.approx(0.0, abs=1.0e-14)
    assert result.charge_observation_count.tolist() == [1, 1, 1, 1]
    assert result.overlap_observation_count.tolist() == [1, 2, 2, 1]
    assert result.mayer_bond_orders[(1, 2)] == pytest.approx(1.0)
    assert result.bond_order_observation_count[(1, 2)] == 2


def test_fragment_population_assembly_rejects_undefined_atoms():
    with pytest.raises(ValueError, match="leave atoms undefined"):
        assemble_overlapping_cm5_mayer(
            3,
            ((0, 1), (1, 2)),
            (
                PopulationFragmentResult(
                    identifier="incomplete",
                    atoms=(0, 1),
                    cm5_charges_e=(-0.1, 0.1),
                    mayer_bond_orders=((0, 1, 1.0),),
                ),
            ),
            total_charge_e=0.0,
        )


def test_core_halo_assembly_does_not_mix_boundary_populations():
    fragments = (
        PopulationFragmentResult(
            identifier="left",
            atoms=(0, 1, 2),
            core_atoms=(0, 1),
            cm5_charges_e=(-0.3, 0.2, 9.0),
            mayer_bond_orders=((0, 1, 1.0), (1, 2, 0.8)),
        ),
        PopulationFragmentResult(
            identifier="right",
            atoms=(1, 2, 3),
            core_atoms=(2, 3),
            cm5_charges_e=(-9.0, 0.2, -0.1),
            mayer_bond_orders=((1, 2, 1.2), (2, 3, 1.0)),
        ),
    )
    result = assemble_overlapping_cm5_mayer(
        4,
        ((0, 1), (1, 2), (2, 3)),
        fragments,
        total_charge_e=0.0,
    )

    assert result.cm5_charges_e.tolist() == pytest.approx([-0.3, 0.2, 0.2, -0.1])
    assert result.charge_observation_count.tolist() == [1, 1, 1, 1]
    assert result.overlap_observation_count.tolist() == [1, 2, 2, 1]
    assert result.mayer_bond_orders[(1, 2)] == pytest.approx(1.0)
    assert np.max(result.charge_standard_error_e) > 3.0


def test_population_fragment_planner_builds_owned_cores_and_overlapping_halos():
    plans = plan_overlapping_population_fragments(
        6,
        ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5)),
        {"left": (0, 1, 2), "right": (3, 4, 5)},
        halo_depth=2,
    )

    assert plans[0].core_atoms == (0, 1, 2)
    assert plans[0].atoms == (0, 1, 2, 3, 4)
    assert plans[0].boundary_bonds == ((4, 5),)
    assert plans[1].atoms == (1, 2, 3, 4, 5)
    assert plans[1].boundary_bonds == ((0, 1),)
