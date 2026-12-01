import numpy as np
from matrix_zaff.interfragment_inverse_power import InterfragmentInversePower
from matrix_architect.capture_refit import fit_interfragment_inverse_powers


def test_analytic_force_and_hessian_against_independent_energy_differences():
    m = InterfragmentInversePower(((0, 1),), (0,), np.array([[-.001, -.002, .0004, .0005]]),
                                 provenance='synthetic unit test')
    x = np.array([[0., .1, .2], [2.9, .3, -.2]])
    e, g, h = m.cartesian_jet(x)
    step = 1.e-4
    basis = np.eye(6)*step
    energy = lambda dx: m((x.ravel()+dx).reshape(1, 2, 3))[0]
    fdg = np.array([(energy(d)-energy(-d))/(2*step) for d in basis])
    fdh = np.array([[(energy(a+b)-energy(a-b)-energy(-a+b)+energy(-a-b))/(4*step**2)
                     for b in basis] for a in basis])
    np.testing.assert_allclose(g, fdg*.529177210903, atol=2.e-10)
    np.testing.assert_allclose(h, fdh*.529177210903**2, atol=2.e-10)
    np.testing.assert_allclose(g.reshape(2, 3).sum(axis=0), 0., atol=1.e-16)
    np.testing.assert_allclose(e, m(x[None])[0])


def test_excluded_energy_changes_qualification_not_coefficients():
    r = np.linspace(2.6, 8., 40)
    xyz = np.zeros((len(r), 2, 3)); xyz[:, 1, 0] = r
    m = InterfragmentInversePower(((0, 1),), (0,), np.array([[-.001, -.002, .0004, .0005]]),
                                 provenance='synthetic exact fit')
    e = m(xyz)
    kw = dict(pairs=m.pairs, pair_groups=m.pair_groups, validation_indices=[4, 19],
              provenance='synthetic exact fit', tolerance_hartree=1.e-8)
    fit, report = fit_interfragment_inverse_powers(xyz, e, **kw)
    assert report['qualified']
    e[4] += .1
    other, report2 = fit_interfragment_inverse_powers(xyz, e, **kw)
    assert not report2['qualified']
    np.testing.assert_array_equal(other.coefficients_hartree, fit.coefficients_hartree)
    np.testing.assert_allclose(fit.coefficients_hartree, m.coefficients_hartree, atol=1.e-10)


def test_repulsive_core_and_dissociation_zero_without_pair_charges():
    m = InterfragmentInversePower(((0, 1),), (0,), np.array([[-.001, -.002, .0004, .0005]]),
                                 provenance='limits')
    assert m(np.array([[[0., 0., 0.], [.1, 0., 0.]]]))[0] > 1.e10
    assert abs(m(np.array([[[0., 0., 0.], [1.e6, 0., 0.]]]))[0]) < 1.e-22


def test_free_intermediate_powers_preserve_limits_and_excluded_independence():
    r = np.linspace(2.8, 8., 90)
    xyz = np.zeros((len(r), 2, 3)); xyz[:, 1, 0] = r
    powers = (6, 8, 10, 12)
    truth = InterfragmentInversePower(((0, 1),), (0,),
        np.array([[-.002, .001, -.0005, .0008]]), powers=powers,
        provenance='signed finite-range interpolation')
    energies = truth(xyz)
    kw = dict(pairs=truth.pairs, pair_groups=truth.pair_groups,
        validation_indices=[17,38,59], provenance=truth.provenance,
        powers=powers, coefficient_signs=(-1,0,0,1), tolerance_hartree=1e-9)
    model, report = fit_interfragment_inverse_powers(xyz, energies, **kw)
    assert report['qualified']
    np.testing.assert_allclose(model.coefficients_hartree, truth.coefficients_hartree, atol=1e-10)
    energies[17] += .1
    other, failed = fit_interfragment_inverse_powers(xyz, energies, **kw)
    assert not failed['qualified']
    np.testing.assert_array_equal(model.coefficients_hartree, other.coefficients_hartree)
    assert model(np.array([[[0.,0.,0.],[.2,0.,0.]]]))[0] > 1e8
    assert model(np.array([[[0.,0.,0.],[1e4,0.,0.]]]))[0] < 0


def test_serialized_component_retains_analytic_forces_and_identity():
    original=InterfragmentInversePower(((0,1),),(0,),[[-.002,.0001,-.0002,.001]],
        powers=(6,8,10,12),provenance='independent data source')
    other=InterfragmentInversePower.from_dict(original.to_dict())
    x=np.array([[0.,0.,0.],[3.2,.4,.5]])
    assert other.potential_id==original.potential_id
    for a,b in zip(other.cartesian_jet(x),original.cartesian_jet(x)):
        np.testing.assert_array_equal(a,b)


def test_gradients_identify_energy_underdetermined_model_and_remain_excluded():
    import pytest
    x = np.zeros((5, 2, 3)); x[:, 1, 0] = [2.7, 3.1, 3.8, 4.9, 6.2]
    truth = InterfragmentInversePower(((0, 1),), (0,), [[-.001, -.002, .0004, .0005]], provenance='independent E/G control')
    energies = truth(x)
    gradients = np.array([truth.cartesian_jet(q)[1] for q in x])
    kw = dict(pairs=truth.pairs, pair_groups=truth.pair_groups,
              validation_indices=[1, 3], provenance=truth.provenance, tolerance_hartree=1e-9)
    with pytest.raises(ValueError, match='identify'):
        fit_interfragment_inverse_powers(x, energies, **kw)
    model, report = fit_interfragment_inverse_powers(x, energies,
        residual_gradients_hartree_per_bohr=gradients, **kw)
    assert report['qualified']
    np.testing.assert_allclose(model.coefficients_hartree, truth.coefficients_hartree, atol=1e-10)
    gradients[1, 0] += .1
    other, failed = fit_interfragment_inverse_powers(x, energies,
        residual_gradients_hartree_per_bohr=gradients, **kw)
    assert not failed['qualified']
    np.testing.assert_array_equal(model.coefficients_hartree, other.coefficients_hartree)
