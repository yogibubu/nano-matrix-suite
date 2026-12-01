import itertools
import numpy as np
import pytest
from matrix_gf.sampled_mean_field import SampledResidualMeanField, acquire_residual_tables
from matrix_gf.vscf import solve_diagonal_pair_vscf


def test_full_three_mode_operator_matches_exact_product_contraction_and_energy():
    axes = (np.array([-1., 0., 1.]),) * 3
    ids = np.array(list(itertools.product(range(3), repeat=3)))
    proposal = (np.ones(3)/3,) * 3
    def residual(q):
        return .3 * (q[:, 0]**2 + 1) * (q[:, 1]**2 + 1) * (q[:, 2]**2 + 1)
    values, tables = acquire_residual_tables(axes, proposal, ids, residual)
    mf = SampledResidualMeanField(proposal, ids, values, tables)
    rho = (np.array([.2, .6, .2]), np.array([.1, .8, .1]), np.array([.3, .4, .3]))
    fields, energy = mf(rho)
    moments = [r @ (a*a+1) for r, a in zip(rho, axes)]
    assert energy == pytest.approx(.3*np.prod(moments))
    for i in range(3):
        np.testing.assert_allclose(fields[i], .3*(axes[i]**2+1)*np.prod(np.delete(moments, i)))
    h = np.array([[2., -.3, 0.], [-.3, 0., -.3], [0., -.3, 2.]])
    sol = solve_diagonal_pair_vscf([h]*3, {}, retained_modals=3, extra_mean_field=mf)
    density = [u[:, 0]**2 for u in sol.modal_coefficients]
    _, potential = mf(density)
    direct = sum(u[:, 0] @ h @ u[:, 0] for u in sol.modal_coefficients) + potential
    assert sum(e[0] for e in sol.modal_energies)-sol.double_counting_energy == pytest.approx(direct, abs=1e-9)
    assert sol.extra_potential_expectation == pytest.approx(potential)


def test_callback_equals_existing_pair_owner():
    a = np.array([-1., 0., 1.]); pair = .2*a[:, None]**2*a[None, :]**2
    h = np.array([[2., -.3, 0.], [-.3, 0., -.3], [0., -.3, 2.]])
    def mean_field(rho):
        return (pair @ rho[1], pair.T @ rho[0]), float(rho[0] @ pair @ rho[1])
    old = solve_diagonal_pair_vscf([h, h], {(0, 1):pair}, retained_modals=3)
    new = solve_diagonal_pair_vscf([h, h], {}, retained_modals=3, extra_mean_field=mean_field)
    np.testing.assert_allclose(new.modal_energies, old.modal_energies)
    assert new.double_counting_energy == pytest.approx(old.double_counting_energy)


def test_coverage_budget_and_callback_errors_fail_explicitly():
    p = (np.ones(2)/2,)*2; ids = np.array([[0, 0], [0, 0]])
    mf = SampledResidualMeanField(p, ids, np.zeros(2), [np.zeros((2, 2))]*2)
    with pytest.raises(FloatingPointError, match='cover'):
        mf((np.array([0., 1.]),)*2)
    with pytest.raises(MemoryError):
        acquire_residual_tables((np.arange(2),)*2, p, ids, lambda q:q[:, 0], maximum_table_bytes=1)
    with pytest.raises(ValueError, match='conditional'):
        solve_diagonal_pair_vscf([np.eye(2)], {}, retained_modals=1,
                                extra_mean_field=lambda r:([np.array([1j, 0])], 0.))


def test_real_inputs_and_effective_sample_size_are_enforced():
    proposal = (np.ones(2)/2,)
    with pytest.raises(ValueError, match='real'):
        SampledResidualMeanField(proposal, np.array([[0], [1]]), np.array([1j, 0]), [np.zeros((2, 2))])
    ids = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    mf = SampledResidualMeanField(proposal*2, ids, np.zeros(4), [np.zeros((2, 4))]*2,
                                 minimum_effective_fraction=.75)
    with pytest.raises(FloatingPointError, match='effective'):
        mf((np.array([1., 0.]),)*2)


def test_finite_sample_conditional_scalar_gauges_preserve_energy_identity():
    axes = (np.array([-1., 0., 1.]),)*2
    ids = np.array([[0, 0], [0, 1], [1, 0], [1, 1], [1, 2], [2, 2]])
    p = (np.ones(3)/3,)*2
    values, tables = acquire_residual_tables(axes, p, ids, lambda q:.1*(q[:, 0]+1)**2*(q[:, 1]+1)**2)
    mf = SampledResidualMeanField(p, ids, values, tables)
    rho = (np.array([.2, .6, .2]), np.array([.1, .8, .1]))
    fields, value = mf(rho)
    for r, f in zip(rho, fields):
        assert r @ f == pytest.approx(value)
    h = np.array([[2., -.3, 0.], [-.3, 0., -.3], [0., -.3, 2.]])
    sol = solve_diagonal_pair_vscf([h, h], {}, retained_modals=3, extra_mean_field=mf)
    densities = [u[:, 0]**2 for u in sol.modal_coefficients]
    _, potential = mf(densities)
    direct = sum(u[:, 0] @ h @ u[:, 0] for u in sol.modal_coefficients) + potential
    assert sum(e[0] for e in sol.modal_energies)-sol.double_counting_energy == pytest.approx(direct, abs=1e-9)


def test_pair_controls_reuse_tables_and_preserve_full_potential():
    from matrix_gf.sampled_mean_field import subtract_pair_controls
    axes=(np.array([-1.,0.,1.]),)*3
    ids=np.array(list(itertools.product(range(3),repeat=3)))
    p=(np.ones(3)/3,)*3
    def full(q):return .2*q[:,0]**2*q[:,1]**2+.1*q[:,1]*q[:,2]+.3*np.prod(q*q,axis=1)
    def rest(q):return .3*np.prod(q*q,axis=1)
    raw,tables=acquire_residual_tables(axes,p,ids,full)
    expected,expected_tables=acquire_residual_tables(axes,p,ids,rest)
    a=axes[0]
    pair={(0,1):.2*a[:,None]**2*a[None,:]**2,(1,2):.1*a[:,None]*a[None,:]}
    residual,conditional=subtract_pair_controls(ids,raw,tables,pair)
    np.testing.assert_allclose(residual,expected,atol=1e-15)
    np.testing.assert_allclose(conditional,expected_tables,atol=1e-15)
    h=np.array([[2.,-.3,0.],[-.3,0.,-.3],[0.,-.3,2.]])
    plain=solve_diagonal_pair_vscf([h]*3,{},retained_modals=3,
        extra_mean_field=SampledResidualMeanField(p,ids,raw,tables))
    controlled=solve_diagonal_pair_vscf([h]*3,pair,retained_modals=3,
        extra_mean_field=SampledResidualMeanField(p,ids,residual,conditional))
    a=np.asarray(plain.modal_energies);b=np.asarray(controlled.modal_energies)
    # Full conditionals include constant pair expectations even for modes not
    # participating in that pair; modal zeros differ, excitation gaps do not.
    np.testing.assert_allclose(a-a[:,0,None],b-b[:,0,None],atol=1e-12)
    np.testing.assert_allclose(abs(np.asarray(plain.modal_coefficients)),
                               abs(np.asarray(controlled.modal_coefficients)),atol=1e-12)
    assert a[:,0].sum()-plain.double_counting_energy==pytest.approx(b[:,0].sum()-controlled.double_counting_energy)
