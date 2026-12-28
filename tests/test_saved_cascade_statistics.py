"""Exact state and grain rewards on a small branching chain."""
import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location('saved_statistics',
    Path(__file__).resolve().parents[1]/'benchmarks/gvpt2_rates/compare_saved_cascade_statistics.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_branching_rewards_and_singleton_grains():
    rates = np.array([[0., 2., 1.], [0., 0., 3.], [0., 0., 0.]])
    initial = np.array([0., 0., 1.])
    residence, terminal = module.residence_times(rates, initial)
    np.testing.assert_allclose(residence, [0., .375, .25])
    np.testing.assert_allclose(terminal, [1., 0., 0.])
    assert np.isclose(rates.sum(axis=0)@residence, 1.75)
    lower, upper = np.triu_indices(3, 1)
    labels, count, averaged, energy = module.grain_rates(
        np.array([0., 100., 200.]), lower, upper, rates[lower, upper], 25.)
    np.testing.assert_array_equal(averaged, rates)
    np.testing.assert_array_equal(count, 1)
    np.testing.assert_array_equal(labels, np.arange(3))


def test_intragrain_emission_remains_a_reward():
    rates = np.array([[0., 2., 4.], [0., 0., 3.], [0., 0., 0.]])
    lower, upper = np.triu_indices(3, 1)
    labels, count, averaged, _ = module.grain_rates(
        np.array([0., 100., 110.]), lower, upper, rates[lower, upper], 25.)
    np.testing.assert_array_equal(averaged, [[0., 3.], [0., 0.]])
    residence, terminal = module.residence_times(averaged, np.array([0., 1.]))
    flux = rates[lower, upper]*residence[labels[upper]]/count[labels[upper]]
    # One terminal photon plus 0.5 intragrain photons, not just one jump.
    assert np.isclose(flux.sum(), 1.5)
    np.testing.assert_array_equal(terminal, [1., 0.])


def test_resolved_low_states_and_coarse_high_grain():
    energy = np.array([0., 10., 100., 110.])
    lower, upper = np.triu_indices(4, 1)
    rates = np.zeros((4, 4))
    rates[0, 1] = 2.
    rates[1, 2] = 4.
    rates[1, 3] = 6.
    labels, count, averaged, _ = module.grain_rates(
        energy, lower, upper, rates[lower, upper], 25., explicit_below=50.)
    np.testing.assert_array_equal(labels, [0, 1, 2, 2])
    np.testing.assert_array_equal(count, [1, 1, 2])
    np.testing.assert_array_equal(averaged, [[0., 2., 0.], [0., 0., 5.], [0., 0., 0.]])
