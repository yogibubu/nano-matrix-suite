"""Independent controls of the four-model comparison's action kernel."""
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'benchmarks/clary_tunneling'))
from compute_hch4_comparison import uniform_probabilities


def test_parabolic_barrier_uniform_transmission_and_energy_zero():
    x = np.linspace(-6., 6., 1201)
    v = 20.-x*x/2
    energies = np.linspace(3., 37., 101)
    scale = .2
    actual = uniform_probabilities(x, v, energies, scale)
    expected = expit(2*np.pi*scale/np.sqrt(2)*(energies-20.))
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-6)
    shifted = uniform_probabilities(x, v+93., energies+93., scale)
    np.testing.assert_allclose(actual, shifted, rtol=1e-13)


def test_finite_leads_are_closed_and_above_barrier_limit_is_one():
    x = np.linspace(-6., 6., 101)
    v = 20.-x*x/2
    result = uniform_probabilities(x, v, np.array([0., 2., 20., 38., 50.]), .2)
    np.testing.assert_array_equal(result, [0., 0., .5, 1., 1.])


def test_disconnected_forbidden_actions_are_added_without_phase_propagation():
    x = np.linspace(-5., 5., 2001)
    one = 10*np.exp(-(x-2)**2)
    two = one+10*np.exp(-(x+2)**2)
    e = np.array([5.])
    first = uniform_probabilities(x, one, e, 1.)[0]
    both = uniform_probabilities(x, two, e, 1.)[0]
    theta_one = -.5*np.log(first/(1-first))
    theta_two = -.5*np.log(both/(1-both))
    np.testing.assert_allclose(theta_two, 2*theta_one, rtol=.001)
