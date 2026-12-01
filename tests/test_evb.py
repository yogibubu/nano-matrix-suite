import numpy as np


def test_path_conditioned_scalar_derivatives_and_compact_transverse_support():
    from matrix_smith.evb import evaluate_path_conditioned_scalar

    knots = np.asarray(((0.0, 0.0), (0.7, 0.0), (1.5, 0.0), (2.0, 0.0)))
    values = np.asarray((0.0, 0.8, -0.1, 0.3))
    point = np.asarray((0.93, 0.14))
    analytic = evaluate_path_conditioned_scalar(
        point, knots, values, inner_radius=0.05, outer_radius=0.4
    )
    step = 2.0e-6
    numerical_gradient = np.zeros(2)
    numerical_hessian = np.zeros((2, 2))
    for axis in range(2):
        displacement = np.zeros(2)
        displacement[axis] = step
        plus = evaluate_path_conditioned_scalar(
            point + displacement, knots, values, inner_radius=0.05, outer_radius=0.4
        )
        minus = evaluate_path_conditioned_scalar(
            point - displacement, knots, values, inner_radius=0.05, outer_radius=0.4
        )
        numerical_gradient[axis] = (plus.value - minus.value) / (2.0 * step)
        numerical_hessian[:, axis] = (plus.gradient - minus.gradient) / (2.0 * step)
    np.testing.assert_allclose(analytic.gradient, numerical_gradient, atol=2.0e-8)
    np.testing.assert_allclose(analytic.hessian, numerical_hessian, atol=2.0e-7)

    outside = evaluate_path_conditioned_scalar(
        np.asarray((0.93, 0.5)), knots, values, inner_radius=0.05, outer_radius=0.4
    )
    assert outside.value == 0.0
    assert np.count_nonzero(outside.gradient) == 0
    assert np.count_nonzero(outside.hessian) == 0


def test_compact_support_jet_reproduces_local_jet_and_vanishes_smoothly():
    import pytest
    from matrix_smith.evb import EVBCouplingJet, evaluate_compact_support_jet

    jet = EVBCouplingJet(
        0.7,
        np.asarray([0.2, -0.3]),
        np.asarray([[0.5, 0.1], [0.1, -0.4]]),
    )
    origin = evaluate_compact_support_jet(
        np.zeros(2), jet, inner_radius=0.2, outer_radius=0.8
    )
    assert origin.value == pytest.approx(jet.value)
    assert np.allclose(origin.gradient, jet.gradient)
    assert np.allclose(origin.hessian, jet.hessian)

    outside = evaluate_compact_support_jet(
        np.asarray([0.9, 0.0]), jet, inner_radius=0.2, outer_radius=0.8
    )
    assert outside.value == 0.0
    assert np.count_nonzero(outside.gradient) == 0
    assert np.count_nonzero(outside.hessian) == 0

    point = np.asarray([0.35, -0.12])
    step = 1.0e-5
    analytic = evaluate_compact_support_jet(point, jet, inner_radius=0.2, outer_radius=0.8)
    numerical_gradient = np.zeros(2)
    numerical_hessian = np.zeros((2, 2))
    for a in range(2):
        shift = np.zeros(2)
        shift[a] = step
        plus = evaluate_compact_support_jet(
            point + shift, jet, inner_radius=0.2, outer_radius=0.8
        )
        minus = evaluate_compact_support_jet(
            point - shift, jet, inner_radius=0.2, outer_radius=0.8
        )
        numerical_gradient[a] = (plus.value - minus.value) / (2.0 * step)
        numerical_hessian[:, a] = (plus.gradient - minus.gradient) / (2.0 * step)
    assert np.allclose(analytic.gradient, numerical_gradient, atol=2.0e-9)
    assert np.allclose(analytic.hessian, numerical_hessian, atol=2.0e-8)


def test_two_state_evb_returns_lower_surface_and_gradient():
    from matrix_smith import evaluate_two_state_evb

    result = evaluate_two_state_evb(
        (0.0, 1.0),
        np.asarray(((1.0, 0.0), (0.0, 2.0))),
        coupling=0.1,
        coupling_gradient=np.asarray((0.2, -0.1)),
    )
    assert result.energy < 0.0
    assert result.gradient.shape == (2,)
    np.testing.assert_allclose(result.state_weights.sum(), 1.0)
    assert result.gap > 0.0


def test_evb_request_requires_explicit_asymptotic_transition_contract():
    import pytest
    from matrix_smith import (
        BasinTransitionContract,
        RepresentationRequest,
        SurfaceRepresentationRequest,
        evaluate_two_state_evb_request,
    )

    representation = RepresentationRequest(
        mode="PERIODIC_EMBEDDING", purpose="GLOBAL_PES", continuous=True
    )
    request = SurfaceRepresentationRequest(provider="EVB", representation=representation)
    with pytest.raises(ValueError, match="explicit basin transition"):
        evaluate_two_state_evb_request(request, (0.0, 1.0), np.zeros((2, 1)), 0.1)
    request = SurfaceRepresentationRequest(
        provider="EVB", representation=representation,
        transition=BasinTransitionContract(("A", "B")),
    )
    result = evaluate_two_state_evb_request(request, (0.0, 1.0), np.zeros((2, 1)), 0.1)
    assert result.gap > 0.0


def test_multistate_evb_analytic_gradient_and_hessian_match_finite_differences():
    from matrix_smith.evb import evaluate_multistate_evb

    diagonal_offset = np.asarray((0.00, 0.08, 0.17))
    diagonal_linear = np.asarray(((0.10, -0.04), (-0.03, 0.07), (0.02, 0.11)))
    diagonal_hessian = np.asarray(
        (
            ((0.20, 0.03), (0.03, 0.12)),
            ((0.15, -0.02), (-0.02, 0.18)),
            ((0.11, 0.01), (0.01, 0.16)),
        )
    )
    coupling_offset = np.asarray(((0.0, 0.025, 0.0), (0.025, 0.0, 0.018), (0.0, 0.018, 0.0)))
    coupling_linear = np.zeros((3, 3, 2))
    coupling_linear[0, 1] = coupling_linear[1, 0] = (0.012, -0.006)
    coupling_linear[1, 2] = coupling_linear[2, 1] = (-0.004, 0.009)
    coupling_hessian = np.zeros((3, 3, 2, 2))
    coupling_hessian[0, 1] = coupling_hessian[1, 0] = ((0.03, 0.005), (0.005, -0.01))
    coupling_hessian[1, 2] = coupling_hessian[2, 1] = ((-0.02, 0.004), (0.004, 0.025))

    def evaluate(coordinate, with_second=False):
        coordinate = np.asarray(coordinate)
        energies = diagonal_offset + diagonal_linear @ coordinate + 0.5 * np.einsum(
            "iab,a,b->i", diagonal_hessian, coordinate, coordinate
        )
        gradients = diagonal_linear + np.einsum("iab,b->ia", diagonal_hessian, coordinate)
        couplings = coupling_offset + np.einsum("ija,a->ij", coupling_linear, coordinate) + 0.5 * np.einsum(
            "ijab,a,b->ij", coupling_hessian, coordinate, coordinate
        )
        coupling_gradients = coupling_linear + np.einsum(
            "ijab,b->ija", coupling_hessian, coordinate
        )
        return evaluate_multistate_evb(
            energies,
            gradients,
            couplings,
            hessians=diagonal_hessian if with_second else None,
            coupling_gradients=coupling_gradients,
            coupling_hessians=coupling_hessian if with_second else None,
        )

    point = np.asarray((0.13, -0.09))
    result = evaluate(point, with_second=True)
    step = 1.0e-5
    energy_gradient_fd = np.zeros(2)
    gradient_hessian_fd = np.zeros((2, 2))
    for axis in range(2):
        displacement = np.zeros(2)
        displacement[axis] = step
        plus = evaluate(point + displacement)
        minus = evaluate(point - displacement)
        energy_gradient_fd[axis] = (plus.energy - minus.energy) / (2.0 * step)
        gradient_hessian_fd[:, axis] = (plus.gradient - minus.gradient) / (2.0 * step)
    np.testing.assert_allclose(result.gradient, energy_gradient_fd, atol=2.0e-10)
    np.testing.assert_allclose(result.hessian, gradient_hessian_fd, atol=2.0e-9)
    np.testing.assert_allclose(result.state_weights.sum(), 1.0)
    assert result.gap > 0.0


def test_two_state_coupling_jet_reproduces_target_adiabatic_jet():
    from matrix_smith.evb import (
        calibrate_two_state_coupling_jet,
        evaluate_multistate_evb,
    )

    energies = np.asarray((0.18, 0.27))
    gradients = np.asarray(((0.11, -0.03), (-0.07, 0.08)))
    hessians = np.asarray(
        (
            ((0.31, 0.04), (0.04, 0.22)),
            ((0.19, -0.02), (-0.02, 0.28)),
        )
    )
    target_energy = 0.02
    target_gradient = np.asarray((0.0, 0.0))
    target_hessian = np.asarray(((-0.12, 0.015), (0.015, 0.17)))
    jet = calibrate_two_state_coupling_jet(
        energies,
        gradients,
        hessians,
        target_energy=target_energy,
        target_gradient=target_gradient,
        target_hessian=target_hessian,
    )
    coupling = np.asarray(((0.0, jet.value), (jet.value, 0.0)))
    coupling_gradient = np.zeros((2, 2, 2))
    coupling_gradient[0, 1] = coupling_gradient[1, 0] = jet.gradient
    coupling_hessian = np.zeros((2, 2, 2, 2))
    coupling_hessian[0, 1] = coupling_hessian[1, 0] = jet.hessian
    result = evaluate_multistate_evb(
        energies,
        gradients,
        coupling,
        hessians=hessians,
        coupling_gradients=coupling_gradient,
        coupling_hessians=coupling_hessian,
    )
    np.testing.assert_allclose(result.energy, target_energy, atol=1.0e-14)
    np.testing.assert_allclose(result.gradient, target_gradient, atol=1.0e-13)
    np.testing.assert_allclose(result.hessian, target_hessian, atol=1.0e-12)
