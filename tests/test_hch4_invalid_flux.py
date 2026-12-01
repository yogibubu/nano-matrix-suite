"""Mathematics of the formal diagnostic, not a negative-frequency repair."""
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import expit
from itertools import permutations

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'benchmarks/clary_tunneling'))
from quantify_hch4_invalid_flux import formal_flux_weights, signed_integral_control


@pytest.mark.parametrize('b', [-2., 0., 2.])
def test_direct_independent_infinite_quadrature_and_tail_enclosure(b):
    a, c, beta = 5., 2., np.array([.2, 1., 3.])
    value, bound = formal_flux_weights([a], [b], [c], beta, origin=0., half_width=1., order=256)
    for i, inverse in enumerate(beta):
        def integrand(action):
            return (2*np.pi*expit(2*np.pi*action)*expit(-2*np.pi*action)
                    * np.exp(-inverse*(a+b*action+c*action*action)))
        full = quad(integrand, -np.inf, np.inf, epsabs=1e-16, epsrel=1e-11)[0]
        assert value[0, i] <= full+1e-15
        assert full <= value[0, i]+bound[0, i]+1e-15


def test_formal_integral_is_even_in_b_and_is_not_a_physical_channel_certificate():
    values, _ = formal_flux_weights([5., 5.], [-2., 2.], [2., 2.], np.array([.5, 1.]), origin=0.)
    np.testing.assert_allclose(values[0], values[1], rtol=2e-15)


def test_common_energy_zero_shift_leaves_every_weight_unchanged():
    first = formal_flux_weights([5.], [-2.], [2.], [.5, 1.], origin=0.)
    second = formal_flux_weights([12.], [-2.], [2.], [.5, 1.], origin=7.)
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize('half_width', [.5, 2., 16.])
def test_signed_derivative_identity_keeps_finite_endpoint_terms(half_width):
    direct, parts = signed_integral_control(5., -2., 2., np.array([.2, 1., 3.]), 0., half_width=half_width)
    np.testing.assert_allclose(direct, parts, rtol=1e-10, atol=1e-16)


@pytest.mark.parametrize('a,b,c', [([5.], [2.], [0.]), ([5.], [2.], [-1.]), ([0.], [2.], [1.])])
def test_nonconfining_or_below_origin_fields_are_rejected(a, b, c):
    with pytest.raises(ValueError):
        formal_flux_weights(a, b, c, [1.], origin=0.)


def test_production_canonical_slope_guard_is_not_bypassed_by_the_diagnostic():
    from matrix_trinity.transition_state import TransitionStateField, solve_transition_state_normal_form
    from matrix_kinetics.canonical_sctst import canonical_sctst_flux
    quartic = np.zeros((2,)*4)
    for key in set(permutations((0, 0, 1, 1))):
        quartic[key] = 4.
    quartic[0, 0, 0, 0] = 1.
    form = solve_transition_state_normal_form(TransitionStateField([-2., 3.], np.zeros((2,)*3), quartic))
    with pytest.raises(ValueError, match='monotonicity'):
        canonical_sctst_flux(form, [[2]], action_interval=(-.1, .1), temperatures_K=[300.])
