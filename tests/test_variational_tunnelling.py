"""The adopted harmonic/channel-transport closure and its limiting cases."""
import numpy as np
import pytest

from matrix_kinetics.variational_tunnelling import (
    channel_reweighted_variational_fluxes,
    classical_step_thermal_integrals,
    rescale_variational_fluxes,
)
from matrix_kinetics.rates import HC_OVER_KB_CM_K


def test_channel_transport_harmonic_limit_and_common_anharmonic_shift():
    arc = np.arange(-2., 3.)
    h = np.array([3., -.2, 0., .4, 4.])[:, None, None] + np.log([[2.], [3.]])
    expected = np.exp(-.2)
    for shift in [0., 7.]:
        result = channel_reweighted_variational_fluxes(
            arc, h, h[2] + shift, reference_index=2)
        np.testing.assert_allclose(result['variational_ratio'], expected)
        np.testing.assert_allclose(result['harmonic_ratio'], expected)
        np.testing.assert_array_equal(result['dividing_surface_arc'], [-1.])
        assert not np.any(result['endpoint_minimum'])


def test_channel_sum_is_minimized_after_population_transport():
    # Opposite channels have different individual minima. Their summed flux
    # cannot be replaced by the sum of separately minimized fluxes.
    flux = np.array([[8., 8.], [.1, 2.], [1., 1.], [2., .1], [8., 8.]])
    result = channel_reweighted_variational_fluxes(
        [-2., -1., 0., 1., 2.], np.log(flux)[..., None],
        np.log([[4.], [1.]]), reference_index=2)
    np.testing.assert_allclose(result['variational_ratio'], [2.4 / 5.])
    assert result['dividing_surface_arc'][0] == -1.
    assert result['minimization_after_channel_sum']


def test_variational_rescaling_is_direct_anharmonic_minimization():
    arc = [-2., -1., 0., 1., 2.]
    harmonic = np.array([3., -.3, 0., -.1, 4.])[:, None]
    anharmonic = np.array([4., -.1, 0., -.4, 3.])[:, None] + 7.
    result = rescale_variational_fluxes(arc, harmonic, anharmonic, reference_index=2)
    np.testing.assert_allclose(result['anharmonic_ratio'], [np.exp(-.4)])
    assert result['harmonic_dividing_surface_arc'][0] == -1.
    assert result['anharmonic_dividing_surface_arc'][0] == 1.
    with pytest.raises(ValueError, match='endpoint'):
        rescale_variational_fluxes(arc, harmonic, -np.arange(5.)[:, None], reference_index=2)


def test_classical_integrals_use_physical_threshold_and_finite_upper_limit():
    beta = HC_OVER_KB_CM_K / np.array([300., 600.])
    result = classical_step_thermal_integrals(
        [[200., 400.], [500., 700.]], [300., 450.],
        temperatures_K=[300., 600.], energy_origin_cm=100., energy_upper_cm=600.)
    lower = np.array([[300., 400.], [500., 700.]])
    expected = np.maximum((np.exp(-(lower[..., None] - 100.) * beta)
                           - np.exp(-500. * beta)) / beta, 0.)
    np.testing.assert_allclose(result, expected)
    with pytest.raises(ValueError, match='matching'):
        channel_reweighted_variational_fluxes([0., 0., 1.], np.zeros((3, 2, 1)),
                                             np.zeros((2, 1)), reference_index=1)
