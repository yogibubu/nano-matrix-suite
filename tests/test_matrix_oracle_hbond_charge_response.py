from __future__ import annotations

import numpy as np
import pytest

from matrix_architect import (
    evaluate_local_charge_electrostatics,
    local_charge_electrostatic_hessian_vector_product,
)
from matrix_oracle import (
    WATER_CM5_REFERENCE,
    WATER_HBOND_CHARGE_TRANSFER_E,
    WATER_TIP3P_FB_REFERENCE,
    EllipsoidalBoundaryResponse,
    HydrogenBondChargeContact,
    evaluate_hydrogen_bond_charge_response,
    evaluate_water_hydrogen_bond_charge_response,
    fit_cm5_hydrogen_bond_response,
    qmmm_mm_charge_response_contacts,
    water_coordination_response_clusters,
)


ANGSTROM_TO_BOHR = 1.8897261254578281


def test_generic_hbond_response_conserves_charge_with_analytic_derivatives() -> None:
    angle = np.deg2rad(20.0)
    coordinates = (
        np.asarray(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0 + 2.1 * np.cos(angle), 2.1 * np.sin(angle), 0.0],
                [4.0, 0.5, 0.0],
            ]
        )
        * ANGSTROM_TO_BOHR
    )
    contact = HydrogenBondChargeContact(
        donor=0,
        hydrogen=1,
        acceptor=2,
        donor_polarization_response_e=((0, -0.03), (1, 0.03)),
        acceptor_polarization_response_e=((2, -0.02), (3, 0.02)),
        label="INTRA_OR_INTERMOLECULAR_TEST",
    )

    def evaluate(xyz: np.ndarray):
        return evaluate_hydrogen_bond_charge_response(
            xyz, np.zeros(4), (contact,)
        )

    result = evaluate(coordinates)
    direction = np.asarray(
        [
            [0.10, -0.07, 0.03],
            [-0.04, 0.02, -0.01],
            [0.03, 0.08, -0.05],
            [-0.02, 0.01, 0.04],
        ]
    )
    step = 2.0e-4
    plus = evaluate(coordinates + step * direction)
    minus = evaluate(coordinates - step * direction)
    numerical_first = (plus.charges_e - minus.charges_e) / (2.0 * step)
    numerical_second = (
        plus.charges_e - 2.0 * result.charges_e + minus.charges_e
    ) / step**2
    np.testing.assert_allclose(
        result.charge_directional_derivative(direction),
        numerical_first,
        rtol=2.0e-6,
        atol=2.0e-10,
    )
    np.testing.assert_allclose(
        result.charge_second_directional_derivative(direction),
        numerical_second,
        rtol=3.0e-4,
        atol=2.0e-8,
    )
    assert np.sum(result.charges_e) == pytest.approx(0.0, abs=2.0e-14)
    np.testing.assert_allclose(
        np.asarray(result.charge_jacobian_e_per_bohr.sum(axis=0)),
        0.0,
        atol=2.0e-12,
    )


def test_isolated_water_is_cm5_and_boundary_limit_is_tip3p_fb() -> None:
    geometry = (
        np.asarray(
            [
                [10.0, 0.0, 0.0],
                [10.96, 0.0, 0.0],
                [9.76, 0.93, 0.0],
            ]
        )
        * ANGSTROM_TO_BOHR
    )
    isolated = evaluate_water_hydrogen_bond_charge_response(
        geometry, ((0, 1, 2),)
    )
    np.testing.assert_allclose(isolated.charges_e, WATER_CM5_REFERENCE, atol=1.0e-12)
    boundary = EllipsoidalBoundaryResponse(
        center_bohr=np.zeros(3),
        semiaxes_bohr=np.full(3, 10.0 * ANGSTROM_TO_BOHR),
        rotation=np.eye(3),
    )
    exposed = evaluate_water_hydrogen_bond_charge_response(
        geometry, ((0, 1, 2),), boundary=boundary
    )
    np.testing.assert_allclose(
        exposed.charges_e, WATER_TIP3P_FB_REFERENCE, atol=1.0e-12
    )
    assert exposed.boundary_exposures.tolist() == [1.0]
    assert np.sum(exposed.charges_e) == pytest.approx(0.0, abs=2.0e-14)


def test_symmetric_water_pentamer_central_water_is_exactly_tip3p_fb() -> None:
    pentamer = next(
        cluster
        for cluster in water_coordination_response_clusters()
        if (cluster.donor_count, cluster.acceptor_count) == (2, 2)
    )
    response = evaluate_water_hydrogen_bond_charge_response(
        pentamer.coordinates_angstrom * ANGSTROM_TO_BOHR,
        pentamer.waters,
    )

    np.testing.assert_allclose(response.contact_strengths, 1.0, atol=1.0e-14)
    np.testing.assert_allclose(
        response.charges_e[:3],
        WATER_TIP3P_FB_REFERENCE,
        atol=2.0e-14,
    )
    assert np.sum(response.charges_e[:3]) == pytest.approx(0.0, abs=2.0e-14)
    assert np.sum(response.charges_e) == pytest.approx(0.0, abs=2.0e-14)


def test_directed_water_dimer_uses_published_charge_transfer_scale() -> None:
    dimer = next(
        cluster
        for cluster in water_coordination_response_clusters()
        if (cluster.donor_count, cluster.acceptor_count) == (1, 0)
    )
    response = evaluate_water_hydrogen_bond_charge_response(
        dimer.coordinates_angstrom * ANGSTROM_TO_BOHR,
        dimer.waters,
    )

    assert np.sum(response.charge_transfer_delta_e[:3]) == pytest.approx(
        WATER_HBOND_CHARGE_TRANSFER_E,
        abs=2.0e-14,
    )
    assert np.sum(response.charge_transfer_delta_e[3:6]) == pytest.approx(
        -WATER_HBOND_CHARGE_TRANSFER_E,
        abs=2.0e-14,
    )


def test_contact_response_rejects_nonconserving_rule() -> None:
    with pytest.raises(ValueError, match="conserve fragment charge"):
        HydrogenBondChargeContact(
            donor=0,
            hydrogen=1,
            acceptor=2,
            donor_polarization_response_e=((0, -0.02), (1, 0.03)),
            acceptor_polarization_response_e=((2, -0.005),),
        )


def test_fit_cm5_pair_separates_local_response_and_charge_transfer() -> None:
    unbound = np.asarray((-0.40, 0.30, 0.10, -0.50, 0.25, 0.25))
    bonded = unbound + np.asarray((-0.02, 0.03, 0.01, -0.03, 0.005, 0.005))
    calibration = fit_cm5_hydrogen_bond_response(
        unbound,
        bonded,
        donor=0,
        hydrogen=1,
        acceptor=3,
        donor_fragment_atoms=(0, 1, 2),
        acceptor_fragment_atoms=(3, 4, 5),
        donor_synthon="alcohol_OH",
        acceptor_synthon="carbonyl_O",
        reference_strength=0.5,
        reference_source="APOC CM5 separated reference",
        target_source="APOC CM5 hydrogen-bonded dimer",
    )
    assert calibration.charge_transfer_e == pytest.approx(0.04)
    assert calibration.contact.label == "alcohol_OH...carbonyl_O"
    record = calibration.to_record()
    assert record["reference_strength"] == 0.5
    evaluated = evaluate_hydrogen_bond_charge_response(
        np.asarray(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [2.8, 0.0, 0.0],
                [3.0, 1.0, 0.0],
                [3.0, -1.0, 0.0],
            ]
        )
        * ANGSTROM_TO_BOHR,
        unbound,
        (calibration.contact,),
    )
    assert np.sum(evaluated.charges_e) == pytest.approx(np.sum(unbound), abs=2.0e-14)
    assert np.sum(evaluated.polarization_delta_e) == pytest.approx(0.0, abs=2.0e-14)
    assert np.sum(evaluated.charge_transfer_delta_e) == pytest.approx(0.0, abs=2.0e-14)


def test_zaff_electrostatics_applies_complete_local_charge_chain_rule() -> None:
    angle = np.deg2rad(20.0)
    coordinates = (
        np.asarray(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0 + 2.1 * np.cos(angle), 2.1 * np.sin(angle), 0.0],
                [4.0, 0.5, 0.0],
            ]
        )
        * ANGSTROM_TO_BOHR
    )
    contact = HydrogenBondChargeContact(
        donor=0,
        hydrogen=1,
        acceptor=2,
        donor_polarization_response_e=((0, -0.03), (1, 0.03)),
        acceptor_polarization_response_e=((2, -0.02), (3, 0.02)),
        charge_transfer_e=0.01,
    )
    reference = np.asarray((-0.35, 0.25, -0.20, 0.30))
    widths = np.asarray((1.1, 0.8, 1.2, 0.9))

    def evaluate(xyz: np.ndarray):
        response = evaluate_hydrogen_bond_charge_response(
            xyz, reference, (contact,)
        )
        electrostatic = evaluate_local_charge_electrostatics(
            xyz, widths, response, backend="direct"
        )
        return response, electrostatic

    response, electrostatic = evaluate(coordinates)
    direction = np.asarray(
        [
            [0.10, -0.07, 0.03],
            [-0.04, 0.02, -0.01],
            [0.03, 0.08, -0.05],
            [-0.02, 0.01, 0.04],
        ]
    )
    step = 2.0e-5
    _plus_response, plus = evaluate(coordinates + step * direction)
    _minus_response, minus = evaluate(coordinates - step * direction)
    numerical_energy_first = (
        plus.energy_hartree - minus.energy_hartree
    ) / (2.0 * step)
    numerical_hessian_vector = (
        plus.gradient_hartree_per_bohr - minus.gradient_hartree_per_bohr
    ) / (2.0 * step)
    assert np.dot(
        electrostatic.gradient_hartree_per_bohr, direction.reshape(-1)
    ) == pytest.approx(numerical_energy_first, rel=2.0e-7, abs=2.0e-10)
    analytic_hessian_vector = local_charge_electrostatic_hessian_vector_product(
        coordinates,
        widths,
        response,
        direction,
        backend="direct",
    )
    np.testing.assert_allclose(
        analytic_hessian_vector,
        numerical_hessian_vector,
        rtol=3.0e-5,
        atol=3.0e-8,
    )


def test_qmmm_projection_keeps_only_mm_polarization_across_boundary() -> None:
    contact = HydrogenBondChargeContact(
        donor=0,
        hydrogen=1,
        acceptor=2,
        donor_polarization_response_e=((0, -0.03), (1, 0.03)),
        acceptor_polarization_response_e=((2, -0.02), (3, 0.02)),
        charge_transfer_e=0.01,
    )
    qm_donor = qmmm_mm_charge_response_contacts((contact,), qm_atoms=(0, 1))
    assert len(qm_donor) == 1
    assert qm_donor[0].donor_polarization_response_e == ()
    assert qm_donor[0].acceptor_polarization_response_e == ((2, -0.02), (3, 0.02))
    assert qm_donor[0].charge_transfer_e == 0.0
    assert qmmm_mm_charge_response_contacts((contact,), qm_atoms=(0, 1, 2, 3)) == ()
