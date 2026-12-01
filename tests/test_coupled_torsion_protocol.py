import json
import numpy as np
import pytest
from matrix_dvr.periodic_hermite import (PeriodicHermiteSurface,
    derivative_orders, fit_periodic_hermite_surface)
from matrix_dvr.analytic_surface import run_analytic_surface_request


def test_design_detects_joint_information_missing_from_a_rectangular_plan():
    from matrix_dvr.periodic_hermite import audit_periodic_design
    axis=[0,60,150,180,240,300]
    q=np.deg2rad([(a,0) for a in axis]+[(0,a) for a in axis]
        +[(a,b) for a in [60,240] for b in [60,240]])
    powers=np.array([(a,1) for a in range(2,7)]+[(1,a) for a in range(2,7)]
        +[(a,b) for a in range(2,5) for b in range(2,5)])
    observed=np.zeros((6,len(q)),bool);observed[:3]=True
    candidate=np.deg2rad([[60,60],[160,160]])
    audit=audit_periodic_design(q,powers,[1.,1.],observation_mask=observed,
        candidate_coordinates=candidate)
    assert audit['rank']==18 and audit['unobserved_directions']==1
    assert audit['selected_candidate_index']==1
    assert audit['selected_energy_rank_gain']==1
    assert audit['candidate_energy_scores'][0]<1e-10
    assert audit['acquisition_authorized'] is False
    assert audit['independent_energy_accuracy_assessed'] is False
    augmented=np.vstack([q,candidate[1:]])
    mask=np.zeros((6,len(augmented)),bool);mask[:,:-1]=observed;mask[0,-1]=True
    completed=audit_periodic_design(augmented,powers,[1.,1.],observation_mask=mask,
        candidate_coordinates=candidate)
    assert completed['rank']==19 and completed['unobserved_directions']==0
    assert completed['selected_candidate_index'] is None


def test_design_retains_all_null_directions_with_more_features_than_observations():
    from matrix_dvr.periodic_hermite import audit_periodic_design
    audit=audit_periodic_design([[1.]],[[3],[4],[5],[6]],[1.],
        observation_mask=np.array([[True],[False],[False]]),
        candidate_coordinates=[[2.]])
    assert audit['rank']==1 and audit['unobserved_directions']==3
    assert np.array(audit['unobserved_coefficient_directions']).shape==(4,3)
    assert audit['selected_energy_rank_gain']==1


def test_design_rejects_invalid_observations():
    from matrix_dvr.periodic_hermite import audit_periodic_design
    with pytest.raises(ValueError,match='Boolean'):
        audit_periodic_design([[1.]],[[3]],[1.],observation_mask=np.ones((3,1)))


def data():
    q=np.array([[0.,0.],[1.,0.],[0.,1.],[-1.,-1.],[1.,1.],[.5,-.5]])
    h=np.array([[20.,3.],[3.,10.]])
    model=PeriodicHermiteSurface(h,np.array([[2,2]]),np.array([2.]),np.ones(2),np.ones(2),False)
    y=np.array([model.evaluate(q,o) for o in derivative_orders(2)])
    observed=np.zeros(y.shape,bool);observed[:3]=True;observed[:,0]=True
    return q,h,y,observed


def test_partial_derivatives():
    q,h,y,observed=data();y[~observed]=np.nan
    model,audit=fit_periodic_hermite_surface(q,y,h,powers=[[2,2]],feature_scales=[1.,1.],sample_budget=6,global_reflection_even=False,observation_mask=observed)
    np.testing.assert_allclose(model.coefficients,[2.],atol=1e-12)
    assert audit['observed_counts']==[6,6,6,1,1,1]
    with pytest.raises(ValueError):
        fit_periodic_hermite_surface(q,y,h,powers=[[2,2]],feature_scales=[1.,1.],sample_budget=6,global_reflection_even=False)


def test_keymaker_dispatch(tmp_path):
    q,h,y,observed=data()
    # Missing entries can contain null; no imputed curvature enters the fit.
    values=y.astype(object);values[~observed]=None
    request=dict(schema='matrix.dvr.analytic_surface_request.v1',family='periodic_hermite',workflow_id='coupled-local-torsions.v1',phase_labels=['torsion_a','torsion_b'],coordinate_unit='radian',energy_unit='cm^-1',coordinates_radian=q.tolist(),observations_E_G_H=values.tolist(),observation_mask=observed.tolist(),reference_hessian_cm_per_rad2=h.tolist(),sample_budget=6,validation_indices=[5],feature_scales_radian=[1.,1.],max_validation_error_cm=1e-8,global_reflection_even=False,candidates=[dict(name='frozen_mixed_quartic',powers=[[2,2]])])
    path=tmp_path/'request.json';path.write_text(json.dumps(request))
    result=json.loads(run_analytic_surface_request(path).read_text())
    assert result['status']=='fit_validated'
    assert result['workflow_id']=='coupled-local-torsions.v1'
    assert result['nuclear_motion_status']=='not_computed'
    assert result['QM_evaluations_for_generated_grid']==0
    assert result['selected']['design_audit']['unobserved_directions']==0
    assert result['selected']['design_audit']['acquisition_authorized'] is False
    request['candidates']*=2;path.write_text(json.dumps(request))
    with pytest.raises(ValueError,match='Freeze one'):
        run_analytic_surface_request(path)


def test_untyped_request_rejected(tmp_path):
    from matrix_dvr.coupled_torsions import run_coupled_torsions_request
    path=tmp_path/'request.json';path.write_text('{}')
    with pytest.raises(ValueError,match='Typed'):
        run_coupled_torsions_request(path)


def test_complete_observations_unchanged():
    q,h,y,_=data()
    options=dict(powers=[[2,2]],feature_scales=[1.,1.],sample_budget=6,global_reflection_even=False)
    implicit,_=fit_periodic_hermite_surface(q,y,h,**options)
    explicit,_=fit_periodic_hermite_surface(q,y,h,observation_mask=np.ones(y.shape,bool),**options)
    np.testing.assert_allclose(implicit.coefficients,explicit.coefficients,atol=0,rtol=0)
    np.testing.assert_allclose(implicit.coefficients,[2.],atol=1e-12)


@pytest.mark.parametrize('bad_mask',[np.zeros((6,6),bool),np.ones((6,6),int),np.ones((2,2),bool)])
def test_bad_observation_masks(bad_mask):
    q,h,y,_=data()
    with pytest.raises(ValueError,match='mask'):
        fit_periodic_hermite_surface(q,y,h,powers=[[2,2]],feature_scales=[1.,1.],sample_budget=6,global_reflection_even=False,observation_mask=bad_mask)


def test_coupled_workflow_rejects_unidentified_coefficients(tmp_path):
    test_keymaker_dispatch(tmp_path)
    path=tmp_path/'request.json';r=json.loads(path.read_text())
    r['candidates']=[dict(name='unidentified_duplicate',powers=[[2,2],[2,2]])]
    path.write_text(json.dumps(r))
    with pytest.raises(ValueError,match='No declared periodic model'):
        run_analytic_surface_request(path)
    result=json.loads((tmp_path/'periodic_surface/analytic_surface_result.json').read_text())
    assert result['status']=='fit_not_qualified'
    assert result['candidates'][0]['identified_coefficients'] is False
    assert result['candidates'][0]['validation_energy_max_cm']<1e-8
    assert result['candidates'][0]['design_audit']['unobserved_directions']==1
