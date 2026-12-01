import numpy as np
import pytest

from matrix_trinity.radiative_cascade import solve_downward_cascade


def test_two_level_analytic_decay():
    times = np.r_[0., np.geomspace(1e-4, 10., 80)]
    result = solve_downward_cascade([0., 1000.], [[0, 1]], [2.], [0., 1.], times_s=times)
    np.testing.assert_allclose(result.mean_energies_cm, 1000*np.exp(-2*times), atol=2e-6)
    assert result.cooling_time_90_s == pytest.approx(np.log(10)/2, rel=1e-8)
    assert result.mean_absorption_time_s == pytest.approx(.5)
    np.testing.assert_allclose(result.integrated_photon_yields, [1.])


def test_branching_residence_and_energy_conservation():
    result = solve_downward_cascade([0., 1000., 2000.], [[2, 1], [0, 2], [1, 0]],
                                    [3., 1., 2.], [0., 0., 1.])
    np.testing.assert_allclose(result.integrated_photon_yields, [.75, .25, .75])
    assert result.mean_absorption_time_s == pytest.approx(.625)
    assert result.diagnostics['emitted_energy_cm'] == pytest.approx(2000.)
    np.testing.assert_allclose(result.terminal_population, [1., 0., 0.])


def test_dark_terminal_state_keeps_its_energy():
    result = solve_downward_cascade([0., 1000., 2000.], [[2, 1]], [3.], [0., 0., 1.])
    assert result.diagnostics['terminal_energy_cm'] == pytest.approx(1000.)
    assert result.diagnostics['emitted_energy_cm'] == pytest.approx(1000.)
    assert result.mean_absorption_time_s == pytest.approx(1/3)
    np.testing.assert_allclose(result.terminal_population, [0., 1., 0.])


def test_zero_gap_emission_is_rejected():
    with pytest.raises(ValueError, match='zero-gap'):
        solve_downward_cascade([1., 1.], [[0, 1]], [2.], [.5, .5])
