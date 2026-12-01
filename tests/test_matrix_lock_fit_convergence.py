"""Statistical stationarity is general and independent of coefficient units."""
import numpy as np
import pytest

from matrix_rovib.fit_convergence import assess_statistical_convergence


def assess(r, j, x=None, lower=None, upper=None, **options):
    j = np.asarray(j, dtype=float)
    n = j.shape[1]
    return assess_statistical_convergence(
        r, j, np.zeros(n) if x is None else x,
        np.full(n, -np.inf) if lower is None else lower,
        np.full(n, np.inf) if upper is None else upper,
        data_count=options.pop('data_count', len(r)), **options,
    )


def test_small_raw_gradient_is_not_convergence():
    d = assess([1.], [[1.e-12]])
    assert not d['converged']
    assert d['joint_correction_norm'] == pytest.approx(1.)
    assert d['parameter_step'] == pytest.approx([-1.e12])


def test_stationarity_allows_nonzero_orthogonal_residuals():
    d = assess([2., -2.], [[1.], [1.]])
    assert d['converged']
    assert d['joint_correction_norm'] < 1.e-12


def test_parameter_units_do_not_change_decision():
    rng = np.random.default_rng(71)
    j = rng.normal(size=(20, 4))
    r = rng.normal(size=20)
    units = np.array([1.e-13, 1.e8, 3.e-4, 5.e5])
    a = assess(r, j)
    b = assess(r, j * units)
    assert a['rank'] == b['rank'] == 4
    assert a['joint_correction_norm'] == pytest.approx(b['joint_correction_norm'])
    assert a['maximum_data_correction_sigma'] == pytest.approx(b['maximum_data_correction_sigma'])
    np.testing.assert_allclose(np.array(b['parameter_step']) * units, a['parameter_step'])


def test_bounds_certify_constrained_optimum_but_not_interior_point():
    a = assess([-1.], [[1.]], upper=[0.])
    assert a['bounds_applied'] and a['converged']
    b = assess([-1.], [[1.]], upper=[2.])
    assert not b['converged']


def test_rank_deficiency_is_not_certified():
    d = assess([0., 0.], [[1., 1.], [2., 2.]])
    assert not d['converged']
    assert d['classification'] == 'rank_deficient'


def test_zero_sensitivity_is_not_certified():
    d = assess([1.], [[0.]])
    assert d['rank'] == 0 and not d['converged']


def test_predicate_rows_enter_joint_check_without_becoming_data():
    d = assess([0., 1.], [[0.], [1.]], data_count=1)
    assert d['maximum_data_correction_sigma'] == 0.
    assert d['joint_correction_norm'] == 1.
    assert not d['converged']


def test_line_and_joint_budgets_are_independent():
    d = assess([.05], [[1.]], joint_tolerance=.1, line_tolerance=.01)
    assert d['joint_correction_norm'] < .1
    assert not d['converged']


@pytest.mark.parametrize('options', [dict(joint_tolerance=-1), dict(line_tolerance=float('nan')), dict(rank_rcond=0)])
def test_invalid_tolerances_are_rejected(options):
    with pytest.raises(ValueError):
        assess([0.], [[1.]], **options)


def _fit_problem():
    from matrix_rovib import LAMRotationSurface, solve_lam_rotation
    q = np.arange(9) * (2*np.pi/9)
    surface = LAMRotationSurface(
        coordinates=(q,), potential_MHz=20*(1-np.cos(q)),
        F_MHz=np.full((9,1,1), 100.), rho=np.zeros((9,3,1)),
        R_MHz=np.broadcast_to(np.diag([1000.,700.,500.]), (9,3,3)),
        periodic=(True,),
    )
    truth = solve_lam_rotation(surface, j_values=(0,1), lam_state_count=3)
    observations = [dict(label=str(k), frequency_MHz=float(truth.blocks[1].energies_MHz[k]-truth.blocks[0].energies_MHz[0]),
                         uncertainty_MHz=.01, lower=dict(J=0,reference_index=0), upper=dict(J=1,reference_index=k)) for k in (3,6)]
    request = dict(schema='matrix.lock.lam_spectral_fit.v1', lam_states=3,
                   variables=[dict(path='R.offset.0.0', initial=5.,scale=10.)],
                   observations=observations,
                   options=dict(jacobian_scheme='analytic', convergence=dict(mode='statistical')))
    return surface, request


@pytest.mark.parametrize("method", ["trf", "gauss_newton", "trust_region"])
def test_statistical_stop_and_linearization_export(tmp_path, method):
    from matrix_rovib import fit_lam_assigned_spectrum
    surface, request = _fit_problem()
    request['options']['method'] = method
    request['options']['linearization_path'] = str(tmp_path/'linearization.npz')
    result = fit_lam_assigned_spectrum(surface,request).to_dict()
    assert result['success']
    assert result['optimizer']['status'] == 5
    assert result['convergence']['converged']
    with np.load(result['linearization']['path']) as d:
        again = assess_statistical_convergence(d['residual'],d['jacobian'],d['values'],d['lower'],d['upper'],data_count=int(d['data_count']))
    assert again['classification'] == 'converged'


def test_evaluation_limit_is_not_convergence():
    from matrix_rovib import fit_lam_assigned_spectrum
    surface, request = _fit_problem()
    request['options']['max_nfev'] = 1
    result = fit_lam_assigned_spectrum(surface,request).to_dict()
    assert not result['success']
    assert result['convergence']['termination'] == 'evaluation_limit'
    assert not result['convergence']['converged']


def test_small_solver_step_with_large_statistical_step_is_stalled():
    from matrix_rovib import fit_lam_assigned_spectrum
    surface, request = _fit_problem()
    request['variables'][0].update(lower=-10.,upper=10.)
    request['options'].update(convergence=dict(mode='audit'),xtol=100.)
    result = fit_lam_assigned_spectrum(surface,request).to_dict()
    assert result['optimizer']['status'] == 3
    assert not result['success']
    assert result['convergence']['termination'] == 'stalled'


def test_bounded_gauss_newton_backtracks_on_curved_residual():
    from matrix_rovib.fit_convergence import bounded_gauss_newton
    # An unrestricted Newton step from x=.1 would overshoot strongly.
    evaluated = []
    def fun(x):
        evaluated.append(float(x[0]))
        return np.array([x[0]**2-1.])
    result = bounded_gauss_newton(fun, lambda x: np.array([[2*x[0]]]),
                                  [.1], [.001], [10.], data_count=1, max_nfev=20)
    assert abs(result.x[0]-1.) < 1.e-8
    assert len(evaluated) <= 20
    assert all(.001 <= x <= 10. for x in evaluated)


def test_robust_loss_does_not_claim_quadratic_statistical_convergence():
    from matrix_rovib import fit_lam_assigned_spectrum
    surface, request = _fit_problem()
    request['options'].update(loss='huber')
    with pytest.raises(ValueError, match='requires linear loss'):
        fit_lam_assigned_spectrum(surface, request)


def test_periodic_quadrature_refinement_preserves_constant_tensors():
    from pathlib import Path
    from dataclasses import replace
    import runpy
    module = runpy.run_path(str(Path(__file__).resolve().parents[1]/'examples/lock/qualify_lam_checkpoint.py'))
    surface, _ = _fit_problem()
    surface = replace(surface, pi2_rotation_MHz=np.array([.1,.2,.3]))
    refined = module['periodic_refinement'](surface,[15])
    np.testing.assert_array_equal(refined.pi2_rotation_MHz, surface.pi2_rotation_MHz)
    np.testing.assert_allclose(refined.potential_MHz,20*(1-np.cos(refined.coordinates[0])),atol=1.e-12)


def test_lm_checkpoint_restores_metric_bounds_radius_and_damping(tmp_path):
    import copy
    import json
    from matrix_rovib import fit_lam_assigned_spectrum
    surface,request=_fit_problem()
    path=tmp_path/'fit.checkpoint.json'
    request['options'].update(method='trust_region',max_nfev=2,
                              initial_trust_radius=.01,checkpoint_path=str(path))
    first=fit_lam_assigned_spectrum(surface,request).to_dict()
    checkpoint=json.loads(path.read_text());state=checkpoint['optimizer_state']
    assert state==first['optimizer']['state']
    assert state['values']==[r['value'] for r in checkpoint['variables']]
    request['variables'][0]['initial']=state['values'][0]
    request['options']['optimizer_state']=state
    request['options']['max_nfev']=1
    resumed=fit_lam_assigned_spectrum(surface,request).to_dict()
    assert resumed['optimizer']['state']==state
    bad=copy.deepcopy(request);bad['variables'][0]['scale']*=2
    with pytest.raises(ValueError,match='optimizer state differs'):
        fit_lam_assigned_spectrum(surface,bad)
    bad=copy.deepcopy(request);bad['variables'][0]['upper']=100.
    with pytest.raises(ValueError,match='optimizer state differs'):
        fit_lam_assigned_spectrum(surface,bad)


def test_postfit_diagnostic_preserves_baseline_checkpoint(tmp_path):
    import json
    from matrix_rovib import fit_lam_assigned_spectrum
    surface,request=_fit_problem();path=tmp_path/'baseline.checkpoint.json'
    request['options'].update(method='trust_region',checkpoint_path=str(path))
    def diagnostic(fun,jac,point,lower,upper,scales,**kwargs):
        before=path.read_bytes();fun(point+scales*.001);jac(point)
        assert path.read_bytes()==before
        return dict(checked=True,data_count=kwargs['data_count'])
    result=fit_lam_assigned_spectrum(surface,request,postfit_diagnostic=diagnostic).to_dict()
    assert result['success'] and result['postfit_analysis']['checked']
    assert [v['value'] for v in json.loads(path.read_text())['variables']]==[v['value'] for v in result['variables']]
