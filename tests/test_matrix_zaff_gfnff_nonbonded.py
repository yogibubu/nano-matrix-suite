from __future__ import annotations

import pytest
import numpy as np

from matrix_zaff import (
    DirectionalExpPEContact,
    ZAFFDirectionalParameters,
    FrozenGFNFFNonbondedPair,
    GFNFFReferenceDispersion,
    compile_gfnff_exppe_pair_table,
    evaluate_damped_exppe_dimensionless,
    fit_directional_exppe_contact,
    compile_zaff_directional_exppe_contact,
    zaff_directional_charge_factor,
    gfnff_log_coordination_numbers,
    gfnff_reference_weights,
    GFNFFDynamicGaussianBondModel,
)


def _representative_pair() -> FrozenGFNFFNonbondedPair:
    return FrozenGFNFFNonbondedPair(
        repulsion_prefactor=2.0,
        repulsion_alpha=0.35,
        c6=100.0,
        zeta_scale=0.95,
        dispersion_scale=1.0,
        damping_r0_squared=5.0,
        c8_coefficient=18.0,
    )


def test_frozen_gfnff_pair_maps_minimum_to_exppe() -> None:
    source = _representative_pair()
    assert source.energy(0.1) > 0.0
    minimum = source.minimum_derivatives(0.8, 8.0)
    translated = source.to_exppe(0.8, 8.0)

    def energy(distance: float) -> float:
        return float(
            translated.epsilon
            * evaluate_damped_exppe_dimensionless(
                np.asarray(distance / translated.r_min),
                translated.alpha,
            )
        )

    h = 1.0e-4 * minimum.r_min
    first = (energy(minimum.r_min + h) - energy(minimum.r_min - h)) / (2.0 * h)
    second = (
        energy(minimum.r_min + h)
        - 2.0 * energy(minimum.r_min)
        + energy(minimum.r_min - h)
    ) / h**2
    assert energy(minimum.r_min) == pytest.approx(-minimum.epsilon, rel=5.0e-6)
    assert first == pytest.approx(0.0, abs=2.0e-5)
    assert second == pytest.approx(minimum.second, rel=3.0e-5)
    assert source.energy(minimum.r_min) == pytest.approx(-minimum.epsilon)


def test_frozen_gfnff_pair_rejects_nonphysical_parameters() -> None:
    with pytest.raises(ValueError, match="not physical"):
        FrozenGFNFFNonbondedPair(
            repulsion_prefactor=20.0,
            repulsion_alpha=0.35,
            c6=-1.0,
            zeta_scale=1.0,
            dispersion_scale=1.0,
            damping_r0_squared=5.0,
            c8_coefficient=18.0,
        )


def test_gfnff_coordination_and_reference_c6_pipeline() -> None:
    radii = np.ones(8)
    cn = gfnff_log_coordination_numbers(
        (1, 1),
        np.asarray([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]]),
        radii,
    )
    assert cn[0] == pytest.approx(cn[1])
    assert 0.9 < cn[0] < 1.1
    weights = gfnff_reference_weights(cn[0], (0.0, 1.0, 2.0))
    assert np.sum(weights) == pytest.approx(1.0)
    assert int(np.argmax(weights)) == 1

    dispersion = GFNFFReferenceDispersion(
        reference_cn_by_atomic_number={1: (0.0, 1.0)},
        reference_c6_by_pair={(1, 1): np.asarray([[8.0, 9.0], [9.0, 10.0]])},
    )
    table = compile_gfnff_exppe_pair_table(
        (1,),
        (0.1,),
        (1,),
        (cn[0],),
        (1,),
        (-0.1,),
        (1,),
        (cn[1],),
        repan_by_atomic_number=(1.071395,),
        repz_by_atomic_number=(1.0,),
        sqrt_z_r4_over_r2_by_atomic_number=(2.0,),
        effective_nuclear_charge_by_atomic_number=(1.0,),
        hardness_by_atomic_number=(0.47259288,),
        reference_dispersion=dispersion,
    )
    assert table.epsilon_kcal_per_mol.shape == (1, 1)
    assert table.r_min_angstrom.shape == (1, 1)
    assert table.alpha[0, 0] > 4.0
    assert "charge/CN" in table.source


def test_gfnff_intrinsic_coordination_excludes_nonbonded_intrafragment_pairs() -> None:
    radii = np.ones(8)
    coordinates = np.asarray(
        [[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [2.8, 0.0, 0.0]]
    )
    covalent_only = gfnff_log_coordination_numbers(
        (1, 1, 1),
        coordinates,
        radii,
        bonded_pairs=((0, 1),),
    )
    assert covalent_only[2] == pytest.approx(0.0)
    assert covalent_only[0] == pytest.approx(covalent_only[1])


def test_dynamic_gfnff_gaussian_bond_has_sparse_analytic_derivatives() -> None:
    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (1.35, 0.10, 0.0), (2.65, -0.15, 0.2))
    )
    model = GFNFFDynamicGaussianBondModel(
        coordination_pairs=np.asarray(((0, 1), (1, 2), (0, 2))),
        coordination_radii_angstrom=np.asarray((1.45, 1.50, 1.40)),
        bonds=np.asarray(((0, 1), (1, 2))),
        amplitudes_hartree=np.asarray((-0.18, -0.13)),
        exponents_per_angstrom2=np.asarray((0.9, 0.7)),
        reference_bases_angstrom=np.asarray((1.20, 1.22)),
        reference_cn_coefficients_angstrom=np.asarray(
            ((0.035, 0.045), (0.045, 0.030))
        ),
    )
    direction = np.asarray(((0.2, -0.1, 0.3), (-0.4, 0.1, 0.0), (0.1, 0.2, -0.2)))
    energy, gradient, product, coordination = model.evaluate(coordinates, direction)
    assert product is not None
    assert energy < 0.0
    assert np.all(coordination > 0.0)

    step = 2.0e-6
    plus_energy, plus_gradient, _, _ = model.evaluate(coordinates + step * direction)
    minus_energy, minus_gradient, _, _ = model.evaluate(coordinates - step * direction)
    assert np.sum(gradient * direction) == pytest.approx(
        (plus_energy - minus_energy) / (2.0 * step), abs=2.0e-10
    )
    np.testing.assert_allclose(
        product,
        (plus_gradient - minus_gradient) / (2.0 * step),
        atol=2.0e-9,
        rtol=2.0e-8,
    )


@pytest.mark.parametrize("kind", ("hydrogen_bond", "halogen_bond"))
def test_gfnff_directional_terms_compile_to_common_exppe(kind: str) -> None:
    from matrix_zaff.radial import DampedExpPEPotential

    source = DirectionalExpPEContact(
        kind=kind,
        radial=DampedExpPEPotential(epsilon=0.01, r_min=2.0, alpha=12.0),
        angular_power=4,
    )
    distances = np.repeat(np.linspace(1.7, 3.4, 12), 3)
    angles = np.tile(np.deg2rad((180.0, 155.0, 125.0)), 12)
    energies = source.energy(distances, angles)
    baseline = 0.003 / distances
    fitted = fit_directional_exppe_contact(
        kind,
        distances,
        angles,
        energies + baseline,
        baseline_energies=baseline,
        reference_distance=2.0,
    )
    np.testing.assert_allclose(
        fitted.energy(distances, angles),
        energies,
        atol=2.0e-7,
    )
    np.testing.assert_allclose(
        fitted.energy_from_cosine(
            distances,
            np.cos(angles),
            radial_evaluation="lookup",
        ),
        fitted.energy(distances, angles),
        rtol=2.0e-6,
        atol=2.0e-8,
    )
    assert fitted.kind == kind


def test_resident_hbond_energy_gradient_hessian_vanish_at_switch_boundary() -> None:
    from matrix_zaff.radial import DampedExpPEPotential

    contact = DirectionalExpPEContact(
        kind="hydrogen_bond",
        radial=DampedExpPEPotential(epsilon=0.01, r_min=2.0, alpha=12.0),
        angular_power=4,
        switch_on_angstrom=2.5,
        switch_off_angstrom=3.0,
    )
    step = 1.0e-4
    energy = lambda r: contact.energy(r, np.pi)
    assert energy(2.0) < 0.0
    assert energy(3.0) == pytest.approx(0.0, abs=1.0e-14)
    assert energy(3.1) == pytest.approx(0.0, abs=1.0e-14)
    first = (energy(3.0 + step) - energy(3.0 - step)) / (2 * step)
    second = (energy(3.0 + step) - 2 * energy(3.0)
              + energy(3.0 - step)) / step**2
    assert abs(first) < 1.0e-8
    assert abs(second) < 1.0e-4


def test_directional_hbond_xbond_use_cm5_and_synthon_modulation() -> None:
    from matrix_zaff.radial import DampedExpPEPotential

    contact = DirectionalExpPEContact(
        kind="xbond",
        radial=DampedExpPEPotential(epsilon=1.0, r_min=2.0, alpha=12.0),
        angular_power=4,
        charge_beta=1.5,
        synthon_beta=0.5,
    )
    base = contact.energy(2.0, np.pi, charge_product=0.0, synthon_score=0.0)
    polarized = contact.energy(2.0, np.pi, charge_product=0.4, synthon_score=1.0)
    assert contact.kind == "halogen_bond"
    assert polarized < base  # attractive Morse-polynomial energy is amplified
    np.testing.assert_allclose(
        contact.energy_from_cosine(
            np.asarray([2.0]), np.asarray([-1.0]),
            charge_product=np.asarray([0.4]), synthon_score=np.asarray([1.0]),
            radial_evaluation="analytic",
        ),
        np.asarray([polarized]),
    )


def test_directional_fit_recovers_cm5_synthon_response() -> None:
    from matrix_zaff.radial import DampedExpPEPotential

    source = DirectionalExpPEContact(
        kind="hydrogen_bond",
        radial=DampedExpPEPotential(epsilon=0.02, r_min=2.0, alpha=12.0),
        angular_power=4,
        charge_beta=1.2,
        synthon_beta=-0.7,
    )
    distances = np.repeat(np.linspace(1.7, 3.2, 14), 3)
    angles = np.tile(np.deg2rad((180.0, 155.0, 125.0)), 14)
    charge = np.tile(np.asarray((-0.4, 0.0, 0.3, -0.4, 0.0, 0.3)), 7)
    synthon = np.tile(np.asarray((1.0, 1.0, 1.0, -1.0, -1.0, -1.0)), 7)
    values = source.energy(
        distances, angles, charge_product=charge, synthon_score=synthon
    )
    baseline = np.zeros_like(values)
    fitted = fit_directional_exppe_contact(
        "hydrogen_bond", distances, angles, values,
        baseline_energies=baseline,
        charge_products=charge,
        synthon_scores=synthon,
    )
    predicted = fitted.energy(
        distances, angles, charge_product=charge, synthon_score=synthon
    )
    np.testing.assert_allclose(predicted, values, rtol=2.0e-4, atol=2.0e-7)
    assert fitted.charge_beta == pytest.approx(1.2, abs=0.15)
    assert fitted.synthon_beta == pytest.approx(-0.7, abs=0.15)


@pytest.mark.parametrize("kind", ("hbond", "xbond"))
def test_native_gfnff_directional_constants_translate_to_morse_polynomial(kind: str) -> None:
    contact = compile_zaff_directional_exppe_contact(
        kind,
        radial_scale_angstrom=2.0,
        amplitude_kcal_per_mol=2.0,
        parameters=ZAFFDirectionalParameters(),
    )
    assert contact.source.startswith("ZAFF-fast resident")
    assert 1.0 < contact.radial.r_min < 3.0
    assert contact.radial.alpha > 4.0
    assert contact.energy(contact.radial.r_min, np.pi) < 0.0


def test_native_gfnff_charge_scaling_has_distinct_hbond_and_xbond_limits() -> None:
    hbond = zaff_directional_charge_factor("hbond", 0.2, -0.3, -0.5)
    xbond = zaff_directional_charge_factor("xbond", 0.2, -0.3)
    assert 0.0 < hbond < 1.0
    assert 0.0 < xbond < 1.0
    assert hbond != xbond
