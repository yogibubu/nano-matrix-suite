import numpy as np
import pytest

from matrix_gf.potential_stability import audit_nmode_polynomial
from matrix_rovib import observable_qualification_policy


def audit(coefficients,powers,frequencies,pairs=(),**kwargs):
    return audit_nmode_polynomial(coefficients,powers,frequencies,contracted_pairs=pairs,**kwargs)


def test_harmonic_and_unequal_even_degrees_are_confining():
    r=audit([np.empty((2,0)),np.ones((2,1))],[[],[(4,)]],np.full((2,2),100.))
    assert r['certified'] and r['checked_points']==2


@pytest.mark.parametrize('power,coefficient',[(4,-.001),(3,.01)])
def test_nonconfining_axis_is_detected_before_a_finite_basis_can_hide_it(power,coefficient):
    r=audit([np.full((3,1),coefficient)],[[(power,)]],np.full((3,1),100.))
    assert not r['certified']
    assert all(row['status']=='nonconfining_axis' for row in r['failures'])


def test_mixed_instability_is_not_missed_by_axis_checks():
    pair=(0,1,np.array([[-3.]]),((2,2),),0)
    r=audit([np.ones((1,1))]*2,[[(4,)]]*2,[[100.,100.]],pairs=[pair])
    assert not r['certified'] and r['failures'][0]['status']=='mixed_coercivity_not_certified'
    stable=(0,1,np.array([[-1.]]),((2,2),),0)
    assert audit([np.ones((1,1))]*2,[[(4,)]]*2,[[100.,100.]],pairs=[stable])['certified']


def test_certificate_is_invariant_under_coordinate_rescaling():
    pair=(0,1,np.array([[-15.]]),((2,2),),0)
    first=audit([np.array([[1.]]),np.array([[100.]])],[[(4,)]]*2,[[100.,100.]],pairs=[pair])
    scaled=(0,1,np.array([[-15.*4.]]),((2,2),),0)
    second=audit([np.array([[16.]]),np.array([[100.]])],[[(4,)]]*2,[[400.,100.]],pairs=[scaled])
    assert first['certified'] and second['certified']
    assert first['minimum_normalized_margin']==pytest.approx(second['minimum_normalized_margin'])


def test_active_couplings_and_repeated_terms_are_combined_before_checking():
    one=[np.zeros((1,1))];words=[[(4,)]]
    active=[(0,np.array([[-2.]]),((2,2),),0,0)]
    bad=audit_nmode_polynomial(one,words,[[1.]],active,active_dimension=1,active_grid=[-1.,0.,1.])
    assert not bad['certified'] and len(bad['failures'])==2
    good=audit_nmode_polynomial(one,words,[[1.]],active+[(0,np.array([[2.]]),((2,2),),0,0)],
                               active_dimension=1,active_grid=[-1.,0.,1.])
    assert good['certified']


def test_positive_superquadratic_mixed_term_is_safe_but_odd_one_is_uncertain():
    base=[np.empty((1,0))]*2;words=[[],[]]
    assert audit(base,words,[[100.,100.]],pairs=[(0,1,np.array([[1.]]),((2,2),),0)])['certified']
    assert not audit(base,words,[[100.,100.]],pairs=[(0,1,np.array([[1.]]),((3,1),),0)])['certified']


def test_observable_budgets_separate_exploration_from_refinement():
    explore=observable_qualification_policy([300.,5000.],purpose='explore',relative_accuracy=.25)
    assert explore['observable_budget_MHz']==[15.,250.]
    refine=observable_qualification_policy([300.,5000.],purpose='refine',experimental_sigma_MHz=[.003,.002])
    assert refine['frequency_tolerance_MHz']==pytest.approx(.0004)
    with pytest.raises(ValueError,match='instead of'):
        observable_qualification_policy([300.],purpose='refine',relative_accuracy=.25,experimental_sigma_MHz=[.003])
    with pytest.raises(ValueError,match='absolute'):
        observable_qualification_policy([0.],purpose='explore',relative_accuracy=.25)


def test_unstable_model_is_rejected_before_contraction(monkeypatch):
    from runpy import run_path
    from pathlib import Path
    problem=run_path(str(Path(__file__).with_name('test_matrix_lock_adaptive_couplings.py')))['problem']
    from matrix_rovib.adaptive_couplings import build_nmode_lam_surface
    import matrix_gf.reduced_anharmonic as engine
    surface,spec,blocks,_=problem()
    spec['one_mode_coefficients_cm'][0][:]=-1.
    monkeypatch.setattr(engine,'contract_nmode_vscf_to_active_surface',lambda *a,**k:pytest.fail('expensive contraction must not run'))
    with pytest.raises(ValueError,match='confinement'):
        build_nmode_lam_surface(surface,spec,blocks)


def test_exploratory_budget_reaches_the_production_qualifier():
    from runpy import run_path
    from pathlib import Path
    from matrix_rovib import qualify_lam_accuracy
    factory=run_path(str(Path(__file__).with_name('test_matrix_lock_fit_convergence.py')))['_fit_problem']
    surface,request=factory()
    count=len(request['observations'])
    policy=observable_qualification_policy([300.]*count,purpose='explore',relative_accuracy=.25)
    result=qualify_lam_accuracy(surface,request,dict(policy,axes=['lam_states']))
    assert result.report['converged'] and result.report['purpose']=='explore'
    np.testing.assert_allclose(result.report['line_budget_MHz'],15.)


def test_uncertainty_uses_only_stable_sides_at_a_confinement_boundary():
    from runpy import run_path
    from pathlib import Path
    from matrix_rovib import propagate_nmode_qm_uncertainty
    factory=run_path(str(Path(__file__).with_name('test_matrix_lock_vscf_tensors.py')))['uncertainty_problem']
    surface,spec,blocks,request,_,outputs=factory()
    parameters=[dict(name='quartic',units='cm-1',step=.001,targets=[
        dict(path=['specification','one_mode_coefficients_cm',0,p,0]) for p in range(5)])]
    report=propagate_nmode_qm_uncertainty(surface,request,spec,blocks,parameters,[[.01]],contracted_outputs=outputs)
    assert report['qualified'] and report['derivative_stencils']==['forward']
    assert report['rejected_stability_probes']
