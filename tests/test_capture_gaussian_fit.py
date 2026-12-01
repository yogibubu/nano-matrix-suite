import numpy as np

from matrix_architect.capture_gaussian_fit import (
    gaussian_interaction_blocks, fit_gaussian_charge_residual,
)
from matrix_smith.fragment_response import rigid_fragment_tangent_frames


def test_gaussian_cross_blocks_equal_total_minus_fragments():
    from matrix_zaff.nonbonded import electrostatic_energy_gradient
    xyz = np.array([[[0., 0., 0.], [1., .2, 0.], [3., .5, .2], [3.3, 1.2, .1]]])
    fragments = ((0, 1), (2, 3))
    frame = rigid_fragment_tangent_frames(xyz, fragments)
    numbers = np.array([8, 1, 8, 1])
    pairs, blocks = gaussian_interaction_blocks(xyz, numbers, fragments, frame)
    q = np.array([-.4, .4, -.3, .3])
    total = electrostatic_energy_gradient(xyz[0]/.529177210903, q, atomic_numbers=numbers)
    e, g = total.energy_hartree, total.gradient_hartree_per_bohr.copy()
    for group in fragments:
        ix = np.array(group)
        value = electrostatic_energy_gradient(xyz[0, ix]/.529177210903, q[ix], atomic_numbers=numbers[ix])
        e -= value.energy_hartree
        g.reshape(-1, 3)[ix] -= value.gradient_hartree_per_bohr.reshape(-1, 3)
    prediction = blocks @ np.array([q[a]*q[b] for a, b in pairs])
    np.testing.assert_allclose(prediction[0], np.r_[e, frame[0]@g], atol=1.e-14)


def test_charge_constraints_and_excluded_targets_are_not_fitted():
    rng = np.random.default_rng(73)
    pairs = ((0, 2), (0, 3), (1, 2), (1, 3))
    kernel = rng.normal(size=(8, 4, 4))
    design = rng.normal(size=(8, 4, 2))
    q = np.array([-.4, .4, -.3, .3])
    y = kernel@np.array([q[a]*q[b] for a, b in pairs])+design@np.array([.002, -.001])
    constraints = np.array([[1., 1., 0., 0.], [0., 0., 1., 1.]])
    args = dict(initial_charges=q, charge_constraint_matrix=constraints,
                charge_constraint_values=np.zeros(2), validation_indices=np.array([6, 7]),
                regularization=1.e-8, charge_prior_weight=.1)
    charges, c, report = fit_gaussian_charge_residual(kernel, pairs, design, y, **args)
    changed = y.copy(); changed[6:] += 100.
    second, cc, second_report = fit_gaussian_charge_residual(kernel, pairs, design, changed, **args)
    np.testing.assert_allclose(constraints@charges, 0., atol=1.e-14)
    np.testing.assert_array_equal(charges, second)
    np.testing.assert_array_equal(c, cc)
    assert report['training'] == second_report['training']
    assert report['validation'] != second_report['validation']
    assert not report['qualified']
    assert report['training']['energy_max_hartree'] < 1.e-7


def test_free_residual_elimination_matches_independent_bounded_solve():
    from scipy.optimize import lsq_linear
    rng = np.random.default_rng(284)
    kernel = rng.normal(size=(7, 3, 4))
    design = rng.normal(size=(7, 3, 5))
    pairs = ((0, 2), (0, 3), (1, 2), (1, 3))
    q = np.array([-.4, .4, -.3, .3])
    target = rng.normal(size=(7, 3))*.01
    lower = np.array([0., 0., -np.inf, -np.inf, -np.inf])
    _, coefficient, _ = fit_gaussian_charge_residual(
        kernel, pairs, design, target, initial_charges=q,
        charge_constraint_matrix=np.eye(4), charge_constraint_values=q,
        validation_indices=np.array([6]), residual_lower_bounds=lower,
        regularization=.01)
    a = design[:6].reshape(-1, 5)
    norm = np.linalg.norm(a, axis=0)
    b = (target[:6]-kernel[:6]@np.array([q[i]*q[j] for i, j in pairs])).ravel()
    reference = lsq_linear(np.vstack([a/norm, .1*np.eye(5)]),
                           np.r_[b, np.zeros(5)], bounds=(lower, np.inf),
                           method='bvls', tol=1.e-13)
    np.testing.assert_allclose(coefficient, reference.x/norm, atol=1.e-12)


def test_training_weights_cannot_hide_failed_training_qualification():
    from matrix_architect.capture_native_fit import fit_single_well_interfragment
    from matrix_zaff.interfragment_inverse_power import InterfragmentInversePower
    xyz = np.array([[[0., 0., 0.], [r, 0., 0.]] for r in np.linspace(2., 5., 8)])
    frames = rigid_fragment_tangent_frames(xyz, ((0,), (1,)))
    source = InterfragmentInversePower.single_well(((0, 1),), (0,), [3.],
        [[.002, .003, .004]], provenance='qualification source')
    energy = source(xyz)
    gradient = np.array([source.cartesian_jet(x)[1] for x in xyz])
    energy[2] += .05
    weights = np.ones(8); weights[2] = 1.e-8
    _, report = fit_single_well_interfragment(xyz, energy, gradient,
        pairs=((0, 1),), pair_groups=(0,), minimum_distances_angstrom=[3.],
        validation_indices=np.array([7]), gradient_directions=frames,
        observation_weights=weights, provenance='training-error qualification',
        energy_tolerance_hartree=1.e-5, gradient_tolerance=1.e-5)
    assert report['validation']['energy_max_hartree'] < 1.e-5
    assert report['training']['energy_max_hartree'] > .04
    assert not report['qualified']
