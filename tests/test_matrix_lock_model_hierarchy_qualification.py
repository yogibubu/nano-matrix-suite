"""Selection uses numerical qualification, scaled information and QM predicates."""
from dataclasses import replace
import numpy as np
import pytest
from matrix_rovib.model_selection import ModelCandidateEvaluation, select_model_hierarchy


def candidate(name='small',k=1,validation=(1.,),**kw):
    return ModelCandidateEvaluation(name,tuple(f'p{i}' for i in range(k)),(1.,-1.,1.,-1.),
        np.eye(4,k),validation_residuals=validation,**kw)


def test_production_selection_requires_fit_and_numerical_certification():
    unknown=candidate()
    qualified=replace(unknown,name='qualified',fit_converged=True,numerical_error_ratio=.2)
    bad=replace(qualified,name='bad',numerical_error_ratio=2.)
    report=select_model_hierarchy([unknown,qualified,bad],require_qualification=True)
    assert report['selected']=='qualified'
    assert report['candidates'][0]['rejection_reasons']
    assert report['candidates'][2]['rejection_reasons']


def test_smallest_adequate_model_and_no_prospective_leakage():
    a=candidate(validation=(1.01,),prospective_residuals=(1000.,))
    b=candidate('large',2,validation=(1.,),prospective_residuals=(0.,))
    r=select_model_hierarchy([a,b],validation_tolerance=.02)
    assert r['selected']=='small' and not r['prospective_used_for_selection']
    # Exact validation ties must also ignore prospective outcomes.
    r=select_model_hierarchy([replace(a,validation_residuals=(1.,)),b])
    assert r['selected']=='small'


def test_qm_predicates_identify_without_becoming_measurements():
    a=candidate(k=2)
    j=np.column_stack((np.ones(4),np.zeros(4)))
    a=replace(a,jacobian=j,predicate_jacobian=np.array([[0.,2.]]))
    assert select_model_hierarchy([a])['selected'] is None
    row=select_model_hierarchy([a],allow_predicate_supported=True)['candidates'][0]
    assert row['rank']==1 and row['augmented_rank']==2
    assert not row['experimentally_identifiable']
    assert row['parameter_information'][1]['status']=='predicate-supported'
    assert row['observation_count']==4
    ordinary=select_model_hierarchy([candidate(k=2)])['candidates'][0]
    assert row['bic']==ordinary['bic']


def test_information_is_invariant_to_parameter_units():
    rng=np.random.default_rng(44);j=rng.normal(size=(30,3))
    a=ModelCandidateEvaluation('a',('x','y','z'),tuple(rng.normal(size=30)),j)
    units=np.array([1e-12,1e9,2e-4])
    b=replace(a,jacobian=j*units,parameter_scales=tuple(1/units))
    x=select_model_hierarchy([a])['candidates'][0]
    y=select_model_hierarchy([b])['candidates'][0]
    assert x['rank']==y['rank']==3
    assert x['maximum_absolute_correlation']==pytest.approx(y['maximum_absolute_correlation'])


@pytest.mark.parametrize('kw',[dict(parameter_scales=(0.,)),dict(numerical_error_ratio=-1),
    dict(predicate_jacobian=np.ones((2,2))),dict(fit_converged='yes')])
def test_bad_candidate_metadata_rejected(kw):
    with pytest.raises(ValueError):candidate(**kw)


def test_mismatched_observation_counts_rejected():
    with pytest.raises(ValueError):select_model_hierarchy([candidate(),candidate('b',validation=(1.,2.))])


def test_nonlinear_hierarchy_runs_existing_basis_and_fit_qualification():
    import runpy
    from pathlib import Path
    from copy import deepcopy
    from matrix_rovib.api import LAMModelCandidate,fit_lam_model_hierarchy
    surface,request=runpy.run_path(str(Path(__file__).with_name('test_matrix_lock_fit_convergence.py')))['_fit_problem']()
    request['options']['basis_convergence']=dict(axes=['lam_states','grid'],maximum_rounds=3)
    result=fit_lam_model_hierarchy([LAMModelCandidate('baseline',surface,request),
        LAMModelCandidate('same-physics',surface,deepcopy(request))])
    assert result.selection['selected']=='baseline'
    assert result.selected_result.payload['success']
    assert all(row['qualification_passed'] for row in result.selection['candidates'])
    assert result.to_dict()['schema']=='matrix.lock.lam_model_hierarchy.v1'


def test_nonlinear_hierarchy_rejects_mismatched_data_before_calculation():
    import runpy
    from pathlib import Path
    from copy import deepcopy
    from matrix_rovib.api import LAMModelCandidate,fit_lam_model_hierarchy
    surface,request=runpy.run_path(str(Path(__file__).with_name('test_matrix_lock_fit_convergence.py')))['_fit_problem']()
    request['options']['basis_convergence']=dict(axes=['lam_states'])
    other=deepcopy(request);other['observations'][0]['role']='validation'
    with pytest.raises(ValueError,match='identical labeled observations'):
        fit_lam_model_hierarchy([LAMModelCandidate('a',surface,request),LAMModelCandidate('b',surface,other)])
