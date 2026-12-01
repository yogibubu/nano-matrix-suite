"""Source-first contraction parity against the independent joint recurrence."""
import numpy as np
import pytest
from matrix_trinity.gaussian_partial_trace import GaussianBathKernel
from matrix_trinity.vibronic_variational import FiniteVibrationalStates
from matrix_trinity.vibronic_rates import analytic_bath_nonradiative_rate
from tests.test_native_gaussian_bath import fixture


@pytest.mark.parametrize('active', [(0,), (2, 0)])
@pytest.mark.parametrize('embedding', [False, True])
def test_source_first_preserves_complex_correlations_and_mode_maps(active, embedding):
    model, initial, reference, _, *_ = fixture(active, embedding)
    basis = (np.arange(4)[:, None] if len(active) == 1 else
             np.array([[0, 0], [1, 0], [0, 1], [1, 1]]))
    kernel = GaussianBathKernel(model, initial, basis, active, kind='absorption',
                                embedding=reference.embedding, maximum_integrals=100)
    assert kernel.source_first is not None
    assert not kernel.diagnostics['initial_active_pair_plan_constructed']
    for time in [0., 13., 41., 119.]:
        np.testing.assert_allclose(kernel.evaluate(time), reference.evaluate(time), rtol=3e-11, atol=2e-14)
    assert not kernel.diagnostics['initial_coefficients_pruned']
    assert kernel.diagnostics['active_power_truncation_is_exact']


@pytest.mark.parametrize('degree', [4, 8])
def test_source_polynomial_keeps_every_high_order_initial_coefficient(degree):
    model, original, *_ = fixture()
    rows = np.array([[i, j, 0] for i in range(degree+1) for j in range(degree+1-i)])
    rng = np.random.default_rng(18)
    coefficients = rng.normal(size=len(rows))+1j*rng.normal(size=len(rows))
    coefficients /= np.linalg.norm(coefficients)
    initial = FiniteVibrationalStates(rows, np.array([700.]), coefficients[:, None],
                                     original.frequencies_cm, {})
    basis = np.arange(6)[:, None]
    reference = GaussianBathKernel(model, initial, basis, [0], kind='absorption',
                                    maximum_integrals=300000)
    kernel = GaussianBathKernel(model, initial, basis, [0], kind='absorption',
                                maximum_integrals=7000)
    assert kernel.source_first is not None
    for time in [0., 13., 41., 119.]:
        np.testing.assert_allclose(kernel.evaluate(time), reference.evaluate(time), rtol=2e-10, atol=3e-13)


def test_source_first_fgr_uses_shared_propagator_and_transform():
    model, initial, reference, dynamics, *_ = fixture()
    kernel = GaussianBathKernel(model, initial, np.arange(4)[:, None], [0],
                                kind='absorption', maximum_integrals=100)
    options = dict(source_coordinate_id='qualified-active', gaussian_sigma_cm=100., tolerance=1e-12)
    times = np.arange(0., 4001., 2.)
    actual = analytic_bath_nonradiative_rate(dynamics, kernel, [2e-4], times, **options)
    expected = analytic_bath_nonradiative_rate(dynamics, reference, [2e-4], times, **options)
    np.testing.assert_allclose(actual['rate_s_1'], expected['rate_s_1'], atol=.01, rtol=3e-10)
    assert not actual['correlation']['diagnostics']['initial_active_pair_plan_constructed']
    assert not actual['correlation']['diagnostics']['spectator_sampling_used']
