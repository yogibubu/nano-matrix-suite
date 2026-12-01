from __future__ import annotations

import numpy as np

from matrix_cypher import (
    ClusterIRReference,
    FixedChargeElectrostaticModel,
    GaussianChargeElectrostaticModel,
    PointChargeEnvironment,
    analyze_cluster_ir_frame,
    analyze_cluster_ir_frames,
    assemble_multilevel_harmonic_hessian,
    qm_ir_reference_from_engine,
    zaff_hessian_differences_along_modes,
)


def _environment(x: float, charge: float = -0.4) -> PointChargeEnvironment:
    return PointChargeEnvironment(
        coordinates_bohr=np.asarray(((x, 1.3, -0.2),)),
        charges_e=np.asarray((charge,)),
        label=f"x={x}",
    )


def test_fixed_charge_interaction_has_exact_analytic_gradient_and_hessian():
    coordinates = np.asarray(((-0.7, 0.0, 0.0), (0.7, 0.0, 0.0)))
    model = FixedChargeElectrostaticModel(np.asarray((0.3, -0.3)))
    environment = _environment(3.2)
    analytic = model.evaluate(coordinates, environment)

    step = 2.0e-5
    numerical_gradient = np.zeros(6)
    numerical_hessian = np.zeros((6, 6))
    flat = coordinates.reshape(-1)
    for column in range(6):
        plus = flat.copy()
        minus = flat.copy()
        plus[column] += step
        minus[column] -= step
        plus_jet = model.evaluate(plus.reshape((-1, 3)), environment)
        minus_jet = model.evaluate(minus.reshape((-1, 3)), environment)
        numerical_gradient[column] = (
            plus_jet.energy_hartree - minus_jet.energy_hartree
        ) / (2.0 * step)
        numerical_hessian[:, column] = (
            plus_jet.gradient_hartree_per_bohr
            - minus_jet.gradient_hartree_per_bohr
        ) / (2.0 * step)
    np.testing.assert_allclose(
        analytic.gradient_hartree_per_bohr,
        numerical_gradient,
        rtol=2.0e-9,
        atol=2.0e-10,
    )
    np.testing.assert_allclose(
        analytic.hessian_hartree_per_bohr2,
        numerical_hessian,
        rtol=2.0e-8,
        atol=2.0e-9,
    )


def test_gaussian_charge_interaction_has_exact_analytic_gradient_and_hessian():
    coordinates = np.asarray(((-0.7, 0.0, 0.0), (0.7, 0.0, 0.0)))
    model = GaussianChargeElectrostaticModel(
        np.asarray((0.3, -0.3)),
        np.asarray((0.8, 1.1)),
    )
    environment = PointChargeEnvironment(
        coordinates_bohr=np.asarray(((3.2, 1.3, -0.2),)),
        charges_e=np.asarray((-0.4,)),
        gaussian_widths_bohr=np.asarray((0.9,)),
    )
    analytic = model.evaluate(coordinates, environment)
    step = 2.0e-5
    numerical_gradient = np.zeros(6)
    numerical_hessian = np.zeros((6, 6))
    flat = coordinates.reshape(-1)
    for column in range(6):
        plus = flat.copy()
        minus = flat.copy()
        plus[column] += step
        minus[column] -= step
        plus_jet = model.evaluate(plus.reshape((-1, 3)), environment)
        minus_jet = model.evaluate(minus.reshape((-1, 3)), environment)
        numerical_gradient[column] = (
            plus_jet.energy_hartree - minus_jet.energy_hartree
        ) / (2.0 * step)
        numerical_hessian[:, column] = (
            plus_jet.gradient_hartree_per_bohr
            - minus_jet.gradient_hartree_per_bohr
        ) / (2.0 * step)
    np.testing.assert_allclose(
        analytic.gradient_hartree_per_bohr,
        numerical_gradient,
        rtol=2.0e-9,
        atol=2.0e-10,
    )
    np.testing.assert_allclose(
        analytic.hessian_hartree_per_bohr2,
        numerical_hessian,
        rtol=2.0e-8,
        atol=2.0e-9,
    )


def test_cluster_ir_uses_member_minus_medoid_hessian_and_is_parallel_reproducible():
    coordinates = np.asarray(((-0.7, 0.0, 0.0), (0.7, 0.0, 0.0)))
    masses = np.asarray((1.0, 1.0))
    spring = np.zeros((6, 6))
    spring[0, 0] = spring[3, 3] = 0.2
    spring[0, 3] = spring[3, 0] = -0.2
    reference = ClusterIRReference(
        cluster_id=4,
        representative_frame_index=17,
        atomic_numbers=np.asarray((1, 1)),
        coordinates_bohr=coordinates,
        masses_amu=masses,
        cartesian_hessian_hartree_per_bohr2=spring,
        environment=_environment(4.0),
        energy_hartree=-1.0,
        dipole_jacobian_au_per_bohr=np.asarray(
            (
                (-0.5, 0.0, 0.0, 0.5, 0.0, 0.0),
                (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            )
        ),
    )
    model = FixedChargeElectrostaticModel(np.asarray((0.3, -0.3)))
    member = _environment(3.0)
    result = analyze_cluster_ir_frame(reference, member, model, frame_index=23)
    member_jet = model.evaluate(coordinates, member)
    medoid_jet = model.evaluate(coordinates, reference.environment)
    expected = (
        spring
        + member_jet.hessian_hartree_per_bohr2
        - medoid_jet.hessian_hartree_per_bohr2
    )
    np.testing.assert_allclose(result.cartesian_hessian_hartree_per_bohr2, expected)
    assert result.reference_frame_index == 17
    assert result.frequencies_cm.shape == (1,)
    assert result.ir_strengths_au2 is not None
    assert result.ir_strengths_au2.shape == (1,)

    serial = analyze_cluster_ir_frames(
        reference,
        (_environment(3.0), _environment(3.5)),
        model,
        frame_indices=(23, 29),
        workers=1,
    )
    parallel = analyze_cluster_ir_frames(
        reference,
        (_environment(3.0), _environment(3.5)),
        model,
        frame_indices=(23, 29),
        workers=2,
    )
    assert [item.frame_index for item in parallel] == [23, 29]
    for left, right in zip(serial, parallel, strict=True):
        np.testing.assert_allclose(left.frequencies_cm, right.frequencies_cm)


def test_gaussian_backend_reference_imports_hessian_energy_and_dipole_derivatives():
    reference = qm_ir_reference_from_engine(
        "gaussian",
        "tests/fixtures/gf/h2o.fchk",
        cluster_id="water",
        representative_frame_index=8,
        environment=PointChargeEnvironment(
            coordinates_bohr=np.empty((0, 3)),
            charges_e=np.empty(0),
        ),
    )
    assert reference.source == "gaussian-fchk"
    assert reference.energy_hartree is not None
    assert reference.cartesian_hessian_hartree_per_bohr2.shape == (9, 9)
    assert reference.dipole_jacobian_au_per_bohr is not None
    assert reference.dipole_jacobian_au_per_bohr.shape == (3, 9)
    assert reference.provenance["CYTHER_REFERENCE"] == "cluster-medoid"


def test_multilevel_hessian_assembly_cancels_low_level_isolated_baseline():
    isolated_high = np.diag((5.0, 6.0))
    isolated_low = np.diag((2.0, 3.0))
    medoid_low = np.asarray(((2.4, 0.1), (0.1, 3.8)))
    fluctuation = np.asarray(((0.2, -0.05), (-0.05, -0.1)))
    result = assemble_multilevel_harmonic_hessian(
        isolated_high,
        isolated_low,
        medoid_low,
        fluctuation,
    )
    np.testing.assert_allclose(
        result,
        np.asarray(((5.6, 0.05), (0.05, 6.7))),
    )


def test_zaff_anharmonic_differences_use_final_composite_mode_directions():
    coordinates = np.zeros((2, 3))
    masses = np.asarray((1.0, 4.0))
    modes = np.zeros((1, 2, 3))
    modes[0, 0, 0] = 1.0 / np.sqrt(2.0)
    modes[0, 1, 0] = -1.0 / np.sqrt(2.0)
    linear = np.diag(np.arange(1.0, 7.0))
    quadratic = np.diag(np.arange(2.0, 14.0, 2.0))

    def analytic_zaff_hessian(displaced: np.ndarray) -> np.ndarray:
        direction = modes.reshape(6) / np.sqrt(np.repeat(masses, 3))
        coordinate = float(displaced.reshape(6) @ direction / (direction @ direction))
        return np.eye(6) + coordinate * linear + 0.5 * coordinate**2 * quadratic

    result = zaff_hessian_differences_along_modes(
        coordinates,
        masses,
        modes,
        analytic_zaff_hessian,
        steps_mass_weighted_bohr_sqrt_amu=0.03,
    )
    np.testing.assert_allclose(result.first_derivatives[0], linear, atol=1.0e-12)
    np.testing.assert_allclose(result.second_derivatives[0], quadratic, atol=1.0e-10)
    np.testing.assert_allclose(
        result.cartesian_directions_per_sqrt_amu[0],
        modes.reshape(6) / np.sqrt(np.repeat(masses, 3)),
    )
