import numpy as np
import pytest

from matrix_smith import evaluate_two_state_evb

from matrix_architect import (
    ArchitectEvaluation,
    BasinWeightJet,
    CompactQuadraticBridge,
    EVBCouplingJet,
    MillerCompactSupport,
    MillerGaussianEVBCoupling,
    MillerGaussianParameters,
    ReactiveCoordinateJet,
    TwoBasinQuinticWeights,
    ZAFFBasinInterpolation,
    ZAFFMultiStateEVB,
    certify_zaff_evb_for_kinetics,
    certify_zaff_interpolation_for_kinetics,
    fit_compact_quadratic_bridge_from_transition_state,
    fit_miller_gaussian_from_transition_state,
)


class DiabaticWell:
    def __init__(self, center: float):
        self.center = center

    def __call__(self, xyz):
        x, y, z = np.asarray(xyz, dtype=float).reshape(-1)
        dx = x - self.center
        energy = 0.02 * dx * dx + 0.03 * y * y + 0.04 * z * z
        gradient = np.array([0.04 * dx, 0.06 * y, 0.08 * z])
        return ArchitectEvaluation(
            energy,
            gradient,
            np.diag([0.04, 0.06, 0.08]),
            ("energy", "gradient", "hessian"),
        )


def compact_coupling(xyz):
    x = float(np.asarray(xyz).reshape(-1)[0])
    # Even quartic coupling: zero value and first two derivatives at x=+-1.
    if abs(x) >= 1.0:
        value = first = second = 0.0
    else:
        scale = 0.006
        value = scale * (1.0 - x * x) ** 3
        first = -6.0 * scale * x * (1.0 - x * x) ** 2
        second = -6.0 * scale * (1.0 - x * x) * (1.0 - 5.0 * x * x)
    matrix = np.array([[0.0, value], [value, 0.0]])
    gradient = np.zeros((2, 2, 3))
    gradient[0, 1, 0] = gradient[1, 0, 0] = first
    hessian = np.zeros((2, 2, 3, 3))
    hessian[0, 1, 0, 0] = hessian[1, 0, 0, 0] = second
    return EVBCouplingJet(matrix, gradient, hessian)


def basin_weights(xyz):
    x = float(np.asarray(xyz).reshape(-1)[0])
    u = 0.5 * (x + 1.0)
    if u <= 0.0:
        value = first = second = 0.0
    elif u >= 1.0:
        value, first, second = 1.0, 0.0, 0.0
    else:
        value = 6.0 * u**5 - 15.0 * u**4 + 10.0 * u**3
        first = 0.5 * (30.0 * u**4 - 60.0 * u**3 + 30.0 * u**2)
        second = 0.25 * (120.0 * u**3 - 180.0 * u**2 + 60.0 * u)
    values = np.array([1.0 - value, value])
    gradients = np.zeros((2, 3))
    gradients[:, 0] = [-first, first]
    hessians = np.zeros((2, 3, 3))
    hessians[:, 0, 0] = [-second, second]
    return BasinWeightJet(values, gradients, hessians)


def identity_reactive_coordinates(xyz):
    values = np.asarray(xyz, dtype=float).reshape(-1)
    return ReactiveCoordinateJet(
        values,
        np.eye(values.size),
        np.zeros((values.size, values.size, values.size)),
    )


def test_two_zaff_field_interpolation_is_qualified_for_kinetics():
    model = ZAFFBasinInterpolation(
        [DiabaticWell(-1.0), DiabaticWell(1.0)], basin_weights, atoms=("H",)
    )
    path = [np.array([[x, 0.0, 0.0]]) for x in np.linspace(-1.0, 1.0, 9)]
    certificate = certify_zaff_interpolation_for_kinetics(
        model,
        path,
        endpoint_parent_indices=(0, 1),
        stationary_indices=(0, 4, 8),
        expected_negative_curvatures=(0, 1, 0),
    )
    assert certificate.passed
    assert certificate.checks["left_and_right_basin_recovery"]
    assert certificate.checks["stationary_curvature"]
    assert certificate.maximum_partition_error == 0.0


def test_scalar_adiabatic_bridge_recovers_ts_jet_and_basin_asymptotes():
    parents = (DiabaticWell(-1.0), DiabaticWell(1.0))
    weights = TwoBasinQuinticWeights(
        np.array([-1.0, 0.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
        identity_reactive_coordinates,
    )
    baseline = ZAFFBasinInterpolation(parents, weights, atoms=("H",))
    target = ZAFFMultiStateEVB(parents, compact_coupling, atoms=("H",), zaff_level="ZAFF2")
    center = np.zeros((1, 3))
    baseline_center = baseline(center)
    target_center = target(center)
    parameters = fit_compact_quadratic_bridge_from_transition_state(
        baseline_center.energy_hartree,
        baseline_center.gradient_hartree_per_bohr,
        baseline_center.hessian_hartree_per_bohr2,
        target_center.energy_hartree,
        target_center.gradient_hartree_per_bohr,
        target_center.hessian_hartree_per_bohr2,
    )
    bridge = CompactQuadraticBridge(
        parameters,
        np.zeros(3),
        identity_reactive_coordinates,
        MillerCompactSupport(np.eye(3), 0.2, 0.8),
    )
    model = ZAFFBasinInterpolation(
        parents, weights, atoms=("H",), bridge=bridge
    )
    fitted_center = model(center)
    np.testing.assert_allclose(fitted_center.energy_hartree, target_center.energy_hartree)
    np.testing.assert_allclose(
        fitted_center.gradient_hartree_per_bohr,
        target_center.gradient_hartree_per_bohr,
    )
    np.testing.assert_allclose(
        fitted_center.hessian_hartree_per_bohr2,
        target_center.hessian_hartree_per_bohr2,
    )
    for geometry, parent in (
        (np.array([[-1.0, 0.0, 0.0]]), parents[0]),
        (np.array([[1.0, 0.0, 0.0]]), parents[1]),
    ):
        fitted = model(geometry)
        expected = parent(geometry)
        assert fitted.energy_hartree == expected.energy_hartree
        np.testing.assert_array_equal(
            fitted.gradient_hartree_per_bohr,
            expected.gradient_hartree_per_bohr,
        )
        np.testing.assert_array_equal(
            fitted.hessian_hartree_per_bohr2,
            expected.hessian_hartree_per_bohr2,
        )
    path = [np.array([[x, 0.0, 0.0]]) for x in np.linspace(-1.0, 1.0, 9)]
    center_negative = int(
        np.count_nonzero(np.linalg.eigvalsh(fitted_center.hessian_hartree_per_bohr2) < 0.0)
    )
    certificate = certify_zaff_interpolation_for_kinetics(
        model,
        path,
        endpoint_parent_indices=(0, 1),
        stationary_indices=(0, 4, 8),
        expected_negative_curvatures=(0, center_negative, 0),
    )
    assert certificate.passed
    assert certificate.maximum_gradient_error < 2.0e-7
    assert certificate.maximum_hessian_error < 5.0e-6


def test_evb_state_permutation_is_observable_invariant():
    geometry = np.array([[0.21, -0.03, 0.02]])
    forward = ZAFFMultiStateEVB(
        [DiabaticWell(-1.0), DiabaticWell(1.0)], compact_coupling, atoms=("H",), zaff_level="ZAFF2"
    )(geometry)
    reverse = ZAFFMultiStateEVB(
        [DiabaticWell(1.0), DiabaticWell(-1.0)], compact_coupling, atoms=("H",), zaff_level="ZAFF2"
    )(geometry)
    assert forward.energy_hartree == reverse.energy_hartree
    np.testing.assert_allclose(forward.gradient_hartree_per_bohr, reverse.gradient_hartree_per_bohr)
    np.testing.assert_allclose(
        forward.hessian_hartree_per_bohr2,
        reverse.hessian_hartree_per_bohr2,
        atol=1.0e-15,
    )


def test_matrix_evb_has_its_own_kinetics_certificate():
    model = ZAFFMultiStateEVB(
        [DiabaticWell(-1.0), DiabaticWell(1.0)], compact_coupling, atoms=("H",), zaff_level="ZAFF2"
    )
    path = [np.array([[x, 0.0, 0.0]]) for x in np.linspace(-1.0, 1.0, 9)]
    center_eigenvalues = np.linalg.eigvalsh(model(path[4]).hessian_hartree_per_bohr2)
    expected_center_count = int(np.count_nonzero(center_eigenvalues < 0.0))
    certificate = certify_zaff_evb_for_kinetics(
        model,
        path,
        endpoint_parent_indices=(0, 1),
        stationary_indices=(0, 4, 8),
        expected_negative_curvatures=(0, expected_center_count, 0),
    )
    assert certificate.passed
    assert certificate.checks["positive_adiabatic_gap"]
    assert certificate.checks["left_and_right_basin_recovery"]


@pytest.mark.parametrize("level", ("ZAFF1", "ZAFF2"))
def test_evb_records_the_parent_field_resolution(level):
    model = ZAFFMultiStateEVB(
        [DiabaticWell(-1.0), DiabaticWell(1.0)],
        compact_coupling,
        atoms=("H",),
        zaff_level=level,
    )
    evaluation = model(np.zeros((1, 3)))
    assert evaluation.source == f"ARCHITECT/{level}-EVB"


@pytest.mark.parametrize("level", ("ZAFF0", "ZAFF3", "ZAFF4"))
def test_evb_rejects_nonreactive_parent_resolutions(level):
    with pytest.raises(ValueError, match="ZAFF1 or ZAFF2"):
        ZAFFMultiStateEVB(
            [DiabaticWell(-1.0), DiabaticWell(1.0)],
            compact_coupling,
            atoms=("H",),
            zaff_level=level,
        )


def test_miller_gaussian_is_recovered_from_the_transition_state_jet():
    center = np.zeros(3)
    exact_parameters = MillerGaussianParameters(
        amplitude_squared_hartree2=3.6e-5,
        linear=np.array([0.0, 0.12, -0.07]),
        exponent=np.diag([3.0, 2.0, 1.0]),
    )
    exact_coupling = MillerGaussianEVBCoupling(
        exact_parameters, center, identity_reactive_coordinates
    )
    parents = (DiabaticWell(-1.0), DiabaticWell(1.0))
    exact_model = ZAFFMultiStateEVB(parents, exact_coupling, atoms=("H",), zaff_level="ZAFF2")
    transition_geometry = center.reshape(1, 3)
    parent_points = [field(transition_geometry) for field in parents]
    target = exact_model(transition_geometry)
    fitted_parameters = fit_miller_gaussian_from_transition_state(
        [point.energy_hartree for point in parent_points],
        [point.gradient_hartree_per_bohr for point in parent_points],
        [point.hessian_hartree_per_bohr2 for point in parent_points],
        target.energy_hartree,
        target.gradient_hartree_per_bohr,
        target.hessian_hartree_per_bohr2,
    )
    np.testing.assert_allclose(
        fitted_parameters.amplitude_squared_hartree2,
        exact_parameters.amplitude_squared_hartree2,
        rtol=1.0e-12,
    )
    np.testing.assert_allclose(fitted_parameters.linear, exact_parameters.linear)
    np.testing.assert_allclose(
        fitted_parameters.exponent, exact_parameters.exponent, atol=2.0e-15
    )
    fitted_model = ZAFFMultiStateEVB(
        parents,
        MillerGaussianEVBCoupling(
            fitted_parameters, center, identity_reactive_coordinates
        ),
        atoms=("H",), zaff_level="ZAFF2",
    )
    probe = np.array([[0.17, -0.04, 0.09]])
    exact = exact_model(probe)
    fitted = fitted_model(probe)
    np.testing.assert_allclose(fitted.energy_hartree, exact.energy_hartree)
    np.testing.assert_allclose(
        fitted.gradient_hartree_per_bohr, exact.gradient_hartree_per_bohr
    )
    np.testing.assert_allclose(
        fitted.hessian_hartree_per_bohr2, exact.hessian_hartree_per_bohr2
    )


def test_architect_gaussian_evb_matches_smith_two_state_evaluator():
    """ARCHITECT extends, rather than duplicates, SMITH's two-state contract."""

    geometry = np.array([[0.19, -0.06, 0.03]])
    coupling = MillerGaussianEVBCoupling(
        MillerGaussianParameters(
            amplitude_squared_hartree2=2.5e-5,
            linear=np.array([0.08, -0.03, 0.04]),
            exponent=np.diag([2.5, 1.5, 0.8]),
        ),
        np.zeros(3),
        identity_reactive_coordinates,
    )
    parents = (DiabaticWell(-1.0), DiabaticWell(1.0))
    architect = ZAFFMultiStateEVB(parents, coupling, atoms=("H",), zaff_level="ZAFF2")(geometry)
    parent_points = [field(geometry) for field in parents]
    coupling_jet = coupling(geometry)
    smith = evaluate_two_state_evb(
        [point.energy_hartree for point in parent_points],
        [point.gradient_hartree_per_bohr for point in parent_points],
        coupling_jet.matrix_hartree[0, 1],
        coupling_jet.gradient_hartree_per_bohr[0, 1],
    )
    np.testing.assert_allclose(architect.energy_hartree, smith.energy, atol=1.0e-15)
    np.testing.assert_allclose(
        architect.gradient_hartree_per_bohr, smith.gradient, atol=1.0e-15
    )


def test_indefinite_miller_gaussian_requires_and_obeys_compact_support():
    parameters = MillerGaussianParameters(
        amplitude_squared_hartree2=4.0e-5,
        linear=np.zeros(3),
        exponent=np.diag([2.0, 1.0, -0.5]),
    )
    with pytest.raises(ValueError, match="requires compact asymptotic support"):
        MillerGaussianEVBCoupling(
            parameters, np.zeros(3), identity_reactive_coordinates
        )
    coupling = MillerGaussianEVBCoupling(
        parameters,
        np.zeros(3),
        identity_reactive_coordinates,
        compact_support=MillerCompactSupport(np.eye(3), 0.25, 0.75),
    )
    center = coupling(np.zeros((1, 3)))
    assert center.matrix_hartree[0, 1] == pytest.approx(np.sqrt(4.0e-5))
    outside = coupling(np.array([[0.0, 0.0, 1.0]]))
    assert np.count_nonzero(outside.matrix_hartree) == 0
    assert np.count_nonzero(outside.gradient_hartree_per_bohr) == 0
    assert np.count_nonzero(outside.hessian_hartree_per_bohr2) == 0
    probe = np.array([[0.5, 0.0, 0.0]])
    analytic = coupling(probe)
    step = 1.0e-5
    numeric_gradient = np.empty(3)
    numeric_hessian = np.empty((3, 3))
    flat = probe.reshape(-1)
    for index in range(3):
        displacement = np.zeros(3)
        displacement[index] = step
        plus = coupling((flat + displacement).reshape(1, 3))
        minus = coupling((flat - displacement).reshape(1, 3))
        numeric_gradient[index] = (
            plus.matrix_hartree[0, 1] - minus.matrix_hartree[0, 1]
        ) / (2.0 * step)
        numeric_hessian[:, index] = (
            plus.gradient_hartree_per_bohr[0, 1]
            - minus.gradient_hartree_per_bohr[0, 1]
        ) / (2.0 * step)
    np.testing.assert_allclose(
        analytic.gradient_hartree_per_bohr[0, 1], numeric_gradient, atol=2.0e-10
    )
    np.testing.assert_allclose(
        analytic.hessian_hartree_per_bohr2[0, 1], numeric_hessian, atol=2.0e-9
    )

    # The complete lower adiabatic ZAFF/EVB surface must expose the same
    # analytic E/G/H contract used by exploration and refinement consumers.
    model = ZAFFMultiStateEVB(
        (DiabaticWell(-1.0), DiabaticWell(1.0)), coupling, atoms=("H",), zaff_level="ZAFF2"
    )
    analytic_surface = model(probe)
    numeric_surface_gradient = np.empty(3)
    numeric_surface_hessian = np.empty((3, 3))
    for index in range(3):
        displacement = np.zeros(3)
        displacement[index] = step
        plus = model((flat + displacement).reshape(1, 3))
        minus = model((flat - displacement).reshape(1, 3))
        numeric_surface_gradient[index] = (
            plus.energy_hartree - minus.energy_hartree
        ) / (2.0 * step)
        numeric_surface_hessian[:, index] = (
            plus.gradient_hartree_per_bohr
            - minus.gradient_hartree_per_bohr
        ) / (2.0 * step)
    np.testing.assert_allclose(
        analytic_surface.gradient_hartree_per_bohr,
        numeric_surface_gradient,
        atol=2.0e-10,
    )
    np.testing.assert_allclose(
        analytic_surface.hessian_hartree_per_bohr2,
        numeric_surface_hessian,
        atol=2.0e-9,
    )
    assert analytic_surface.properties == ("energy", "gradient", "hessian")
