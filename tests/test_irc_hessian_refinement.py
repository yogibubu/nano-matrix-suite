import numpy as np
import pytest
from matrix_architect import (IRCChartJet, ProtectedIRCCurve, IRCTransverseRefinedZAFF,
                             ProtectedIRCCoefficientFunction, NativePicPoint, ReactionCoordinateJet,
                             fit_irc_coefficient_curve)


class Parent:
    atoms = ('H',)

    def __call__(self, x):
        x = np.asarray(x).ravel()
        return NativePicPoint(float(x@x/2), x.copy(), np.eye(3))


def support(x):
    x = np.asarray(x).ravel(); w = np.exp(-.1*x@x)
    return ReactionCoordinateJet(w, -.2*w*x, w*(.04*np.outer(x, x)-.2*np.eye(3)))


def make_model(n):
    def chart(x):
        x = np.asarray(x).ravel(); scale = np.array([.1, .2])[:n]
        q = np.r_[x[0], x[1:1+n]+scale*x[0]**2]
        j = np.eye(3)[:n+1].copy(); j[1:, 0] = 2*scale*x[0]
        h = np.zeros((n+1, 3, 3)); h[1:, 0, 0] = 2*scale
        return IRCChartJet(q, j, h)
    s = np.array([-1., -.5, 0., .5, 1.]); a = np.outer([0., .1, 0., -.2, 0.], np.arange(1, n+1))
    b = np.array([v*(np.eye(n)+.1) for v in [0., .3, 0., -.4, 0.]])
    return IRCTransverseRefinedZAFF(Parent(), chart,
        ProtectedIRCCurve(s, a, protected_indices=[0, 2, 4]),
        ProtectedIRCCurve(s, b, protected_indices=[0, 2, 4]), support, transverse_radius=.8)


@pytest.mark.parametrize('n', [1, 2])
def test_full_chart_window_and_damping_chain_rule(n):
    model = make_model(n); x = np.array([.3, .2, -.1]); p = model(x); eps = 1e-5
    g = []; h = []
    for d in np.eye(3)*eps:
        plus, minus = model(x+d), model(x-d)
        g.append((plus.energy_hartree-minus.energy_hartree)/(2*eps))
        h.append((plus.gradient_hartree_per_bohr-minus.gradient_hartree_per_bohr)/(2*eps))
    np.testing.assert_allclose(g, p.gradient_hartree_per_bohr, atol=1e-8)
    np.testing.assert_allclose(np.array(h).T, p.hessian_hartree_per_bohr2, atol=2e-7)


def test_IRC_energies_and_protected_four_jets_are_unchanged():
    model = make_model(2)
    for s in np.linspace(-1.1, 1.1, 13):
        x = np.array([s, -.1*s*s, -.2*s*s])
        assert model.energy(x) == pytest.approx(model.parent(x).energy_hartree, abs=1e-14)
    for s in [-1., 0., 1.]:
        for d in range(5):
            np.testing.assert_allclose(model.linear.spline(s, nu=d), 0., atol=1e-10)
            np.testing.assert_allclose(model.quadratic.spline(s, nu=d), 0., atol=1e-10)
        x = np.array([s, .1, .2]); p, base = model(x), model.parent(x)
        np.testing.assert_allclose(p.gradient_hartree_per_bohr, base.gradient_hartree_per_bohr)
        np.testing.assert_allclose(p.hessian_hartree_per_bohr2, base.hessian_hartree_per_bohr2)


def test_transverse_regularization_removes_large_displacement_correction():
    model = make_model(2); x = np.array([.3, 100., 10.])
    assert model.energy(x) == model.parent(x).energy_hartree


def test_curve_requires_explicit_zero_protected_anchors():
    with pytest.raises(ValueError, match='zero coefficients'):
        ProtectedIRCCurve([-1., 0., 1.], np.ones((3, 1)), protected_indices=[0, 1, 2])


def test_mixed_hessian_observation_enters_coefficient_derivative():
    curve = ProtectedIRCCurve([-1., -.5, 0., .5, 1.], np.zeros((5, 1)),
        protected_indices=[0, 2, 4], first_derivatives={1:np.array([.7]), 3:np.array([-.2])})
    np.testing.assert_allclose(curve(-.5, 1), [.7])
    np.testing.assert_allclose(curve(.5, 1), [-.2])


def test_frozen_native_coefficient_function_chain_rule():
    model = make_model(1)
    model.linear = ProtectedIRCCoefficientFunction(lambda s:np.array([np.sin(s)]), (1,),
        protected_positions=[-1., 0., 1.], protection_radius=.1)
    model.quadratic = ProtectedIRCCoefficientFunction(lambda s:np.array([[np.cos(s)]]), (1, 1),
        protected_positions=[-1., 0., 1.], protection_radius=.1)
    x = np.array([.3, .2, -.1]); p = model(x); eps = 2e-5
    gradient = []; hessian = []
    for d in np.eye(3)*eps:
        plus, minus = model(x+d), model(x-d)
        gradient.append((plus.energy_hartree-minus.energy_hartree)/(2*eps))
        hessian.append((plus.gradient_hartree_per_bohr-minus.gradient_hartree_per_bohr)/(2*eps))
    np.testing.assert_allclose(gradient, p.gradient_hartree_per_bohr, atol=2e-8)
    np.testing.assert_allclose(np.array(hessian).T, p.hessian_hartree_per_bohr2, atol=2e-7)
    for s in [-1., 0., 1.]:
        for order in range(3):
            np.testing.assert_array_equal(model.linear(s, order), [0.])


def test_physical_curve_fits_Hessian_slopes_without_new_reference_points():
    s = np.linspace(-2., 2., 13)
    values = s**4-.3*s**2+.1*s
    slopes = {i:np.asarray(4*s[i]**3-.6*s[i]+.1) for i in [3, 9]}
    curve, report = fit_irc_coefficient_curve(s, values, first_derivatives=slopes)
    x = np.linspace(-2., 2., 51)
    np.testing.assert_allclose(curve(x), x**4-.3*x**2+.1*x, atol=1e-12)
    for i, slope in slopes.items():
        assert curve(s[i], nu=1) == pytest.approx(slope, abs=1e-12)
    assert report['slope_observations'] == 2
    assert report['continuity_order'] == 4
