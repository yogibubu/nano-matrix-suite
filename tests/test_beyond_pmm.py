import numpy as np
import pytest

from matrix_gfn2 import (
    ElectronicClusteringPolicy,
    ClusterEnvironmentContract,
    DiabaticManifold,
    DifferentialStateReference,
    DifferentialTBReference,
    GFN2Calculator,
    adaptive_electronic_clustering,
    build_projected_charge_tda_reference,
    evaluate_differential_states,
    evaluate_differential_tb,
    evaluate_projected_charge_tda,
    grimme_xtb_stda,
)


def test_adaptive_clustering_splits_electronically_inhomogeneous_geometry_cluster():
    geometry = np.asarray(((0.00,), (0.05,), (0.10,), (0.15,), (0.20,), (0.25,)))
    # Geometry alone forms one compact cluster.  The electronic descriptor
    # separates two response regimes with different Beyond-PMM errors.
    electronic = np.asarray(((0.00,), (0.02,), (0.04,), (2.00,), (2.02,), (2.04,)))
    approximate = np.asarray((0.000, 0.001, 0.002, 0.003, 0.004, 0.005))
    reference = approximate.copy()
    reference[3:] += np.asarray((0.020, 0.021, 0.022))
    result = adaptive_electronic_clustering(
        geometry,
        electronic,
        reference,
        approximate,
        policy=ElectronicClusteringPolicy(
            initial_cluster_count=1,
            maximum_residual_hartree=2.0e-3,
            maximum_rms_residual_hartree=1.0e-3,
            minimum_cluster_size=2,
        ),
    )
    assert result.fully_qualified
    assert result.split_count == 1
    assert len(result.certificates) == 2
    assert np.array_equal(result.labels[:3], np.zeros(3, dtype=int))
    assert np.array_equal(result.labels[3:], np.ones(3, dtype=int))


def test_adaptive_clustering_fails_closed_when_policy_prevents_required_split():
    geometry = np.arange(4, dtype=float)[:, None]
    descriptor = geometry.copy()
    approximate = np.zeros(4)
    reference = np.asarray((0.0, 0.0, 0.02, 0.02))
    result = adaptive_electronic_clustering(
        geometry,
        descriptor,
        reference,
        approximate,
        policy=ElectronicClusteringPolicy(
            maximum_residual_hartree=1.0e-3,
            maximum_rms_residual_hartree=1.0e-3,
            maximum_split_depth=0,
        ),
    )
    assert not result.fully_qualified
    assert len(result.certificates) == 1
    assert not result.certificates[0].qualified


def _contract():
    return ClusterEnvironmentContract(
        "water-cluster-7",
        np.asarray((8, 1, 1, 8, 1, 1)),
        np.asarray((True, True, True, True, True, True)),
        np.asarray((8.0, 7.0, 6.0)),
        "pure-solvent-fixed-charges+oracle-additive-hbond",
        "epoc-ellipsoidal-reaction-field",
        "ORACLE-JCTC-2026",
    )


def test_differential_tb_energy_and_gradient_are_conservative_at_reference():
    contract = _contract()
    coordinates = np.arange(18, dtype=float).reshape(6, 3) * 0.1
    accurate_gradient = np.linspace(-0.2, 0.3, 18).reshape(6, 3)
    tb_reference_gradient = np.linspace(0.1, -0.1, 18).reshape(6, 3)
    reference = DifferentialTBReference(
        contract,
        coordinates,
        -76.0,
        accurate_gradient,
        -5.0,
        tb_reference_gradient,
    )
    direction = np.linspace(-0.3, 0.4, 18).reshape(6, 3)
    curvature = 0.37

    def tb(displacement):
        energy = -5.0 + np.sum(tb_reference_gradient * displacement)
        energy += 0.5 * curvature * np.sum(displacement * displacement)
        gradient = tb_reference_gradient + curvature * displacement
        return energy, gradient

    displacement = 0.02 * direction
    energy, gradient = tb(displacement)
    result = evaluate_differential_tb(
        reference,
        coordinates + displacement,
        energy,
        gradient,
        contract_fingerprint=contract.fingerprint,
    )
    step = 1.0e-5
    plus_e, plus_g = tb(displacement + step * direction)
    minus_e, minus_g = tb(displacement - step * direction)
    plus = evaluate_differential_tb(
        reference,
        coordinates + displacement + step * direction,
        plus_e,
        plus_g,
        contract_fingerprint=contract.fingerprint,
    )
    minus = evaluate_differential_tb(
        reference,
        coordinates + displacement - step * direction,
        minus_e,
        minus_g,
        contract_fingerprint=contract.fingerprint,
    )
    numerical = (plus.energy_hartree - minus.energy_hartree) / (2.0 * step)
    assert numerical == pytest.approx(
        np.sum(result.gradient_hartree_per_bohr * direction), abs=2.0e-9
    )


def test_differential_states_align_permuted_phased_frame_and_contract_gradient():
    contract = _contract()
    accurate_h = np.asarray(((-0.2, 0.03), (0.03, 0.15)))
    tb_reference_h = np.asarray(((-0.18, 0.01), (0.01, 0.17)))
    derivative_shape = (6, 3, 2, 2)
    accurate_d = np.zeros(derivative_shape)
    accurate_d[0, 0] = ((0.10, 0.02), (0.02, -0.03))
    tb_reference_d = np.zeros(derivative_shape)
    tb_reference_d[0, 0] = ((0.04, 0.01), (0.01, 0.02))
    descriptors = np.eye(2)
    reference = DifferentialStateReference(
        contract,
        DiabaticManifold(accurate_h, accurate_d, descriptors),
        DiabaticManifold(tb_reference_h, tb_reference_d, descriptors),
    )
    physical_frame_h = tb_reference_h + np.asarray(((0.02, -0.005), (-0.005, -0.01)))
    physical_frame_d = tb_reference_d.copy()
    physical_frame_d[0, 0] += ((0.03, -0.004), (-0.004, 0.01))
    # Frame states arrive swapped, with the second matched descriptor phase-flipped.
    transform = np.asarray(((0.0, -1.0), (1.0, 0.0)))
    frame = DiabaticManifold(
        transform @ physical_frame_h @ transform.T,
        np.einsum(
            "pi,...ij,qj->...pq", transform, physical_frame_d, transform, optimize=True
        ),
        np.asarray(((0.0, 1.0), (-1.0, 0.0))),
    )
    result = evaluate_differential_states(
        reference, frame, contract_fingerprint=contract.fingerprint
    )
    expected_h = accurate_h + physical_frame_h - tb_reference_h
    expected_e, expected_v = np.linalg.eigh(expected_h)
    expected_d = accurate_d + physical_frame_d - tb_reference_d
    expected_g = np.einsum(
        "ir,...ij,jr->r...", expected_v, expected_d, expected_v, optimize=True
    )
    assert np.allclose(result.energies_hartree, expected_e, atol=2.0e-14)
    assert np.allclose(result.gradients_hartree_per_bohr, expected_g, atol=2.0e-14)
    assert tuple(result.state_assignment) == (1, 0)


def test_differential_model_rejects_changed_explicit_region():
    contract = _contract()
    reference = DifferentialTBReference(
        contract, np.zeros((6, 3)), -1.0, np.zeros((6, 3)), -0.5, np.zeros((6, 3))
    )
    with pytest.raises(ValueError, match="new cluster"):
        evaluate_differential_tb(
            reference,
            np.zeros((6, 3)),
            -0.5,
            np.zeros((6, 3)),
            contract_fingerprint="changed-region",
        )


def test_projected_charge_tda_is_exact_at_reference_and_has_analytic_point_gradient():
    coordinates = np.asarray(
        (
            (0.0000002, 0.0000003, -0.0000000),
            (-0.5889081, 0.9004925, -0.1876176),
            (-0.4808989, -0.8558214, -0.4787531),
            (0.0657480, -0.1743516, 1.0761868),
            (1.0040588, 0.1296801, -0.4098161),
        )
    )
    charges = np.asarray((0.31, -0.22, -0.09))
    points = np.asarray(((3.2, -0.4, 0.7), (-2.6, 1.1, -0.3), (0.2, 3.4, 1.5)))
    ground = GFN2Calculator(
        ("C", "H", "H", "H", "H"),
        temperature_kelvin=0.0,
        point_charges_electron=charges,
        point_charge_coordinates_angstrom=points,
    ).evaluate(coordinates, retain_orbitals=True, compute_bond_orders=False)
    assert ground.orbital_state is not None
    tda = grimme_xtb_stda(ground.orbital_state, roots=3, spectral_range_ev=20.0)
    reference = build_projected_charge_tda_reference(
        ground.orbital_state,
        tda,
        charges,
        points / 0.529177210903,
    )
    at_reference = evaluate_projected_charge_tda(
        reference, points / 0.529177210903
    )
    np.testing.assert_allclose(
        at_reference.excitation_energies_hartree,
        tda.excitation_energies_hartree,
        atol=2.0e-14,
        rtol=0.0,
    )
    np.testing.assert_allclose(
        at_reference.atomic_potential_change_hartree_per_electron,
        0.0,
        atol=2.0e-15,
        rtol=0.0,
    )

    displaced = points / 0.529177210903
    displaced = displaced.copy()
    displaced[0, 1] += 0.03
    result = evaluate_projected_charge_tda(reference, displaced)
    step = 2.0e-5
    plus = displaced.copy()
    minus = displaced.copy()
    plus[0, 1] += step
    minus[0, 1] -= step
    finite_difference = (
        evaluate_projected_charge_tda(reference, plus).excitation_energies_hartree
        - evaluate_projected_charge_tda(reference, minus).excitation_energies_hartree
    ) / (2.0 * step)
    np.testing.assert_allclose(
        result.point_charge_gradients_hartree_per_bohr[:, 0, 1],
        finite_difference,
        atol=2.0e-9,
        rtol=0.0,
    )
