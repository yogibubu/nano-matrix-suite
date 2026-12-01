import numpy as np
import pytest

from matrix_architect import (ZAFFMultiStateEVB, IRCZAFFBlend, IRCZAFFWeights,
    ReactionCoordinateJet, EVBCouplingJet, NativePicPoint, two_state_irc_coupling_squared)
from matrix_smith import evaluate_two_state_evb


class Field:
    atoms = ('H',)

    def __init__(self, shift):
        self.shift = shift

    def __call__(self, x):
        z = np.asarray(x).ravel()
        h = np.diag([1., 2., 3.]) + self.shift*.05
        g0 = np.array([.2, -.1, .3])*self.shift
        return NativePicPoint(float(self.shift+g0@z+.5*z@h@z), g0+h@z, h)


def coupling(n):
    def evaluate(x):
        z = np.asarray(x).ravel()
        a = np.ones((n, n)) - np.eye(n)
        g = np.array([.1, -.03, .02])
        h = np.diag([.03, -.02, .01])
        return EVBCouplingJet(a*(.15+g@z+.5*z@h@z),
                             a[:, :, None]*(g+h@z), a[:, :, None, None]*h)
    return evaluate


def check_derivatives(model, x):
    step = 1e-5
    dirs = np.eye(3)*step
    p = model(x)
    g = np.array([(model(x+d).energy_hartree-model(x-d).energy_hartree)/(2*step) for d in dirs])
    h = np.column_stack([(model(x+d).gradient_hartree_per_bohr-model(x-d).gradient_hartree_per_bohr)/(2*step) for d in dirs])
    np.testing.assert_allclose(p.gradient_hartree_per_bohr, g, atol=2e-8, rtol=1e-7)
    np.testing.assert_allclose(p.hessian_hartree_per_bohr2, h, atol=2e-7, rtol=1e-7)


@pytest.mark.parametrize('count', [2, 3, 5])
def test_multistate_evb_full_derivatives(count):
    model = ZAFFMultiStateEVB([Field(i) for i in range(count)], coupling(count))
    check_derivatives(model, np.array([.2, -.3, .1]))


def test_two_state_matches_smith_existing_evaluator():
    x = np.array([.2, -.3, .1])
    fields = [Field(0), Field(1)]
    c = coupling(2)(x)
    p = [f(x) for f in fields]
    smith = evaluate_two_state_evb([a.energy_hartree for a in p],
        [a.gradient_hartree_per_bohr for a in p], c.matrix[0, 1], c.gradient[0, 1])
    result = ZAFFMultiStateEVB(fields, coupling(2))(x)
    assert result.energy_hartree == pytest.approx(smith.energy)
    np.testing.assert_allclose(result.gradient_hartree_per_bohr, smith.gradient)


def test_degenerate_root_is_not_silently_differentiated():
    zero = lambda x: EVBCouplingJet(np.zeros((2, 2)), np.zeros((2, 2, 3)), np.zeros((2, 2, 3, 3)))
    with pytest.raises(ValueError, match='degenerate'):
        ZAFFMultiStateEVB([Field(0), Field(0)], zero)(np.zeros(3))


@pytest.mark.parametrize('n', [2, 3])
def test_irc_constraints_endpoints_and_derivatives(n):
    s = np.linspace(-1., 1., 11)
    e = np.array([s*s+i for i in range(n)]).T
    prior = np.full_like(e, 1/n)
    target = e[:, 0]+.3+.1*s
    weights = IRCZAFFWeights.fit(s, e, target, prior=prior)
    for j, v in enumerate(s):
        assert weights(v)@e[j] == pytest.approx(target[j], abs=1e-12)
        assert sum(weights(v)) == pytest.approx(1., abs=1e-12)
    for v in [-1., 1.]:
        for d in range(1, 5):
            np.testing.assert_array_equal(weights(v, d), np.zeros(n))
            np.testing.assert_allclose(weights.spline(v, nu=d), 0., atol=2e-7)
    def coordinate(x):
        z = np.asarray(x).ravel()
        return ReactionCoordinateJet(z[0]+.2*z[1]**2,
            np.array([1., .4*z[1], 0.]), np.diag([0., .4, 0.]))
    model = IRCZAFFBlend([Field(i) for i in range(n)], weights, coordinate)
    check_derivatives(model, np.array([.2, -.3, .1]))
    restored = IRCZAFFWeights(**{k: weights.to_dict()[k] for k in ('positions', 'knot_weights', 'report')})
    np.testing.assert_allclose(restored(.21), weights(.21))


def test_coincident_fields_and_signed_weights():
    s = np.linspace(0, 1, 3)
    e = np.zeros((3, 2)); prior = np.full((3, 2), .5)
    w = IRCZAFFWeights.fit(s, e, np.zeros(3), prior=prior)
    assert w.report['coincident_parent_knots'] == 3
    with pytest.raises(ValueError, match='coincident'):
        IRCZAFFWeights.fit(s, e, np.ones(3), prior=prior)
    e[:, 1] = 1
    w = IRCZAFFWeights.fit(s, e, np.full(3, 2.), prior=prior)
    np.testing.assert_allclose(w(.5), [-1., 2.])
    assert not w.report['weights_clipped']


def test_coupling_inversion_and_upper_branch_rejection():
    e = np.array([[1., 2.], [3., 4.]])
    np.testing.assert_allclose(two_state_irc_coupling_squared(e, [0., 2.]), [2., 2.])
    with pytest.raises(ValueError, match='lower EVB root'):
        two_state_irc_coupling_squared(e, [1.5, 2.])


def test_atom_order_is_checked():
    other = Field(1); other.atoms = ('O',)
    with pytest.raises(ValueError, match='atom order'):
        ZAFFMultiStateEVB([Field(0), other], coupling(2))


def test_internal_anchor_preserves_full_four_jet():
    s = np.linspace(-1., 1., 9)
    prior = np.column_stack([s*s, 1-s*s])
    e = np.column_stack([s*s, s*s+1])
    weights = IRCZAFFWeights.fit(s, e, np.sum(prior*e, axis=1), prior=prior,
                                protected_indices=[0, 4, 8])
    for anchor in [-1., 0., 1.]:
        for d in range(1, 5):
            np.testing.assert_allclose(weights.spline(anchor, nu=d), 0., atol=2e-8)
    c = lambda x: ReactionCoordinateJet(x[0], np.array([1., 0, 0]), np.zeros((3, 3)))
    parents = [Field(0), Field(1)]
    blend = IRCZAFFBlend(parents, weights, c)
    x = np.array([0., .3, -.2]); p = blend(x); reference = parents[1](x)
    assert p.energy_hartree == pytest.approx(reference.energy_hartree)
    np.testing.assert_allclose(p.gradient_hartree_per_bohr, reference.gradient_hartree_per_bohr)
    np.testing.assert_allclose(p.hessian_hartree_per_bohr2, reference.hessian_hartree_per_bohr2)
    with pytest.raises(ValueError, match='protected parent'):
        IRCZAFFWeights.fit(s, e, np.zeros(9), prior=prior, protected_indices=[4])


def test_derivative_assisted_fit_and_portable_weights():
    s = np.linspace(-1., 1., 13)
    e = np.column_stack([s*s, s*s+1])
    e1 = np.column_stack([2*s, 2*s]); e2 = np.full_like(e, 2.)
    prior = np.full_like(e, .5); zero = np.zeros_like(e)
    target = s*s+.3+.1*s
    w = IRCZAFFWeights.fit(s, e, target, prior=prior,
        parent_first=e1, parent_second=e2, reference_first=2*s+.1,
        reference_second=np.full_like(s, 2.), prior_first=zero, prior_second=zero)
    for value in s[2:-2]:
        np.testing.assert_allclose(w(value, 1), [-.1, .1], atol=1e-10)
        np.testing.assert_allclose(w(value, 2), [0., 0.], atol=1e-10)
    raw = w.to_dict(); raw.pop('schema')
    restored = IRCZAFFWeights(**raw)
    for order in range(5):
        np.testing.assert_allclose(restored(.121, order), w(.121, order))


def test_invalid_coupling_and_geometry_are_rejected():
    def invalid(x):
        c = coupling(2)(x); c.matrix[0, 1] += 1
        return c
    with pytest.raises(ValueError, match='symmetric off-diagonal'):
        ZAFFMultiStateEVB([Field(0), Field(1)], invalid)(np.zeros(3))
    with pytest.raises(ValueError, match='Cartesian geometry'):
        ZAFFMultiStateEVB([Field(0), Field(1)], coupling(2))(np.zeros(6))


def test_evb_state_permutation_changes_no_observable():
    x = np.array([.2, -.3, .1]); parents = [Field(i) for i in range(3)]
    first = ZAFFMultiStateEVB(parents, coupling(3))(x)
    second = ZAFFMultiStateEVB(parents[::-1], coupling(3))(x)
    assert first.energy_hartree == pytest.approx(second.energy_hartree)
    np.testing.assert_allclose(first.gradient_hartree_per_bohr, second.gradient_hartree_per_bohr)
    np.testing.assert_allclose(first.hessian_hartree_per_bohr2, second.hessian_hartree_per_bohr2)


def test_native_batch_and_gradient_surface_interface():
    model = ZAFFMultiStateEVB([Field(0), Field(1)], coupling(2))
    xyz = np.array([[[.2, -.3, .1]], [[.1, .2, .3]]])
    np.testing.assert_allclose(model.energies(xyz, batch_size=1), [model.energy(x) for x in xyz])
    p = model(xyz[0]); e, g = model.energy_gradient_vectorized(xyz[0])
    assert e == p.energy_hartree
    np.testing.assert_array_equal(g, p.gradient_hartree_per_bohr)
    with pytest.raises(ValueError, match='geometry batch'):
        model.energies(xyz, batch_size=0)


def test_branch_pair_mask_omits_unrelated_parent_without_clipping():
    s = np.linspace(-1., 1., 11)
    e = np.tile([0., 1., 3.], (len(s), 1))
    prior = np.array([[.5, .5, 0.] if v <= 0 else [0., .5, .5] for v in s])
    mask = prior > 0
    target = np.array([.75 if v <= 0 else 2.5 for v in s])
    weights = IRCZAFFWeights.fit(s, e, target, prior=prior, active_states=mask)
    np.testing.assert_array_equal(weights.knot_weights[~mask], 0.)
    np.testing.assert_allclose(np.sum(weights.knot_weights*e, axis=1), target)
    with pytest.raises(ValueError, match='active-state mask'):
        IRCZAFFWeights.fit(s, e, target, prior=prior, active_states=np.ones_like(e))
