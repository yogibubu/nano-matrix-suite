from types import SimpleNamespace

import numpy as np
import pytest

from matrix_architect.stationary_zaff_refit import (
    PairDistanceC4Support, realized_jet, refit_harmonic_jet,
    refit_anharmonic_jet, acquire_model_fourjet,
)
from matrix_chem import BOHR_TO_ANGSTROM as B


REFERENCE = np.array([[-.37, 0., 0.], [.37, 0., 0.]])


class RadialKernel:
    def value(self, xyz):
        d = xyz[1]-xyz[0]
        r = np.linalg.norm(d)
        v = d/r
        j = np.r_[-v, v]
        block = (np.eye(3)-np.outer(v, v))/r
        H = np.block([[block, -block], [-block, block]])
        first, second = .74**2/r**2, -2*.74**2/r**3
        return np.array([.74**2*(1/.74-1/r)]), (first*j)[:, None], (first*H+second*np.outer(j, j))[:, :, None]


class Prior:
    def __call__(self, xyz):
        r = np.linalg.norm(xyz[1]-xyz[0])
        q = r-.74
        v = (xyz[1]-xyz[0])/r
        j = np.r_[-v, v]
        block = (np.eye(3)-np.outer(v, v))/r
        H = np.block([[block, -block], [-block, block]])
        return SimpleNamespace(energy_hartree=2.+.02*q+.3*q*q,
            gradient_hartree_per_bohr=(.02+.6*q)*j*B,
            hessian_hartree_per_bohr2=(.6*np.outer(j, j)+(.02+.6*q)*H)*B**2)


def geometry(q):
    displacement = np.zeros((6, 1))
    displacement[0, 0], displacement[3, 0] = -.5, .5
    return REFERENCE+(displacement@q).reshape(2, 3), displacement, np.zeros((6, 1, 1))


def test_harmonic_refit_matches_stationarity_and_curvature():
    _, field, report = refit_harmonic_jet(Prior(), ('H', 'H'), RadialKernel(), geometry,
        3., np.zeros(1), np.array([[.8]]))
    e, g, h = realized_jet(field, geometry, np.zeros(1))
    assert e == pytest.approx(3.)
    assert np.max(abs(g)) < 1e-12
    assert h[0, 0] == pytest.approx(.8)
    assert report['native_condition_number'] == pytest.approx(1.)


def test_independent_anharmonic_stencil_and_unmodified_asymptote():
    _, field, _ = refit_harmonic_jet(Prior(), ('H', 'H'), RadialKernel(), geometry,
        3., np.zeros(1), np.array([[.8]]))
    cubic, quartic = np.full((1,)*3, -.7), np.full((1,)*4, 1.1)
    # This deliberately stiff synthetic prior needs the finer, model-only
    # stencil; no source observations are added to refine its derivatives.
    prior_jet = acquire_model_fourjet(field, geometry, 1, steps=(.02, .01))
    fitted, _, coverage = refit_anharmonic_jet(field, geometry, cubic, quartic, cache=prior_jet)
    check = acquire_model_fourjet(fitted, geometry, 1, steps=(.024, .012))
    assert check['cubic'].item() == pytest.approx(-.7, abs=2e-5)
    assert check['quartic'].item() == pytest.approx(1.1, abs=2e-4)
    assert not coverage['zaff4_rank_complete']
    distant, _, _ = geometry(np.array([1.2]))
    actual, expected = fitted(distant), Prior()(distant)
    assert actual.energy_hartree == expected.energy_hartree
    assert np.array_equal(actual.gradient_hartree_per_bohr, expected.gradient_hartree_per_bohr)
    assert np.array_equal(actual.hessian_hartree_per_bohr2, expected.hessian_hartree_per_bohr2)


def test_support_analytic_derivatives_and_rigid_invariance():
    support = PairDistanceC4Support(REFERENCE)
    x, _, _ = geometry(np.array([.75]))
    value, gradient, hessian = support(x)
    step = 2e-5
    numeric_g = np.zeros(6)
    numeric_h = np.zeros((6, 6))
    for i, direction in enumerate(np.eye(6)*step):
        plus = support(x+direction.reshape(2, 3))
        minus = support(x-direction.reshape(2, 3))
        numeric_g[i] = (plus[0]-minus[0])/(2*step)*B
        numeric_h[:, i] = (plus[1]-minus[1])/(2*step)*B
    assert np.max(abs(gradient-numeric_g)) < 1e-7
    assert np.max(abs(hessian-numeric_h)) < 2e-6
    rotation = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])
    assert support(x@rotation+np.array([2., 3., 4.]))[0] == pytest.approx(value)


def test_support_is_exactly_flat_at_reference_and_zero_on_separation():
    support = PairDistanceC4Support(REFERENCE)
    for delta, expected in ((0., 1.), (.5, 1.), (1.01, 0.), (10., 0.)):
        x, _, _ = geometry(np.array([delta]))
        value, gradient, hessian = support(x)
        assert value == expected
        assert np.count_nonzero(gradient) == np.count_nonzero(hessian) == 0
