"""Shared More--Hebden kernel, bounded KKT checks and MORPHEUS parity."""
import json
from pathlib import Path
import numpy as np
import pytest
from matrix_numerics.trust_region import (svd_trust_region_lm_step,
                                          bounded_svd_trust_region_lm_step)


def test_frozen_morpheus_kernel_results_are_preserved():
    fixture=json.loads((Path(__file__).parent/'fixtures/morpheus_trust_region_parity.json').read_text())
    from matrix_morpheus.solver import _svd_trust_region_lm_step
    for row in fixture['cases']:
        rng=np.random.default_rng(row['seed']);j=rng.normal(size=(20,6));r=rng.normal(size=20)
        if row['rank_deficient']:j[:,-1]=j[:,0]+j[:,1]
        result=svd_trust_region_lm_step(j,r,1.e-8,row['radius'])
        legacy=_svd_trust_region_lm_step(j,r,1.e-8,row['radius'])
        np.testing.assert_allclose(result.step,row['step'],rtol=1.e-12,atol=1.e-13)
        np.testing.assert_array_equal(result.step,legacy.step)
        assert result.shift==pytest.approx(row['shift'],rel=1.e-12,abs=1.e-13)
        assert result.on_boundary==row['on_boundary']


def test_bounded_subproblem_matches_independent_kkt_solution():
    j=np.array([[1.,.9],[.9,1.],[0.,1.]])
    r=np.array([10.,-5.,1.]);lower=np.array([-.1,-.4]);upper=np.array([.15,.5]);radius=.3
    result=bounded_svd_trust_region_lm_step(j,r,0.,radius,lower,upper)
    f=lambda x:.5*np.sum((r-j@x)**2)
    # Independent KKT solution: the first upper bound and the sphere are active.
    expected=np.array([upper[0],np.sqrt(radius**2-upper[0]**2)])
    gradient=j.T@(j@expected-r)
    multiplier=-gradient[1]/(2*expected[1])
    assert multiplier>0 and -gradient[0]-2*multiplier*expected[0]>0
    assert np.linalg.norm(result.step)<=radius*(1+1.e-9)
    assert np.all(result.step>=lower) and np.all(result.step<=upper)
    np.testing.assert_allclose(result.step,expected,atol=1.e-9)
    assert f(result.step)==pytest.approx(f(expected),abs=1.e-8)



def test_unbounded_step_is_not_changed_by_inactive_bounds():
    j=np.array([[2.,1.],[0.,3.]])
    a=svd_trust_region_lm_step(j,np.ones(2),0.,.1)
    b=bounded_svd_trust_region_lm_step(j,np.ones(2),0.,.1,[-10.,-10.],[10.,10.])
    np.testing.assert_array_equal(a.step,b.step)


def test_lm_driver_handles_curvature_without_line_search():
    from matrix_rovib.fit_convergence import statistical_trust_region
    fun=lambda x:np.array([10*(x[1]-x[0]**2),1-x[0]])
    jac=lambda x:np.array([[-20*x[0],10.],[-1.,0.]])
    trace=[]
    result=statistical_trust_region(fun,jac,[-1.2,1.],[-3.,-3.],[3.,3.],[1.,1.],max_nfev=100,trace=trace)
    assert np.linalg.norm(fun(result.x))<1.e-7
    assert any(not row['accepted'] for row in trace)
    assert all(row['actual_reduction']>0 for row in trace if row['accepted'])
    assert result.nfev<=100


def test_lm_driver_is_covariant_under_parameter_unit_changes():
    from matrix_rovib.fit_convergence import statistical_trust_region
    j=np.array([[1.,1.],[2.,2.0001],[1.,-1.]])
    target=j@np.array([.8,-.6]);units=np.array([1.e8,1.e-8])
    a=statistical_trust_region(lambda x:j@x-target,lambda x:j,[0.,0.],[-2.,-2.],[2.,2.],[1.,1.],max_nfev=20)
    b=statistical_trust_region(lambda x:j@(x/units)-target,lambda x:j/units,[0.,0.],-2*units,2*units,units,max_nfev=20)
    np.testing.assert_allclose(a.x,b.x/units,atol=1.e-10)


def test_invalid_step_bounds_are_rejected():
    with pytest.raises(ValueError):
        bounded_svd_trust_region_lm_step(np.eye(2),np.ones(2),0.,1.,[.1,-1.],[1.,1.])


def test_lm_resume_preserves_steps_including_rejected_trials():
    from matrix_rovib.fit_convergence import statistical_trust_region
    fun=lambda x:np.array([10*(x[1]-x[0]**2),1-x[0]])
    jac=lambda x:np.array([[-20*x[0],10.],[-1.,0.]])
    options=dict(lower=[-3.,-3.],upper=[3.,3.],scales=[1.,1.])
    full_trace=[];full=statistical_trust_region(fun,jac,[-1.2,1.],max_nfev=15,trace=full_trace,**options)
    saved=[];first_trace=[]
    statistical_trust_region(fun,jac,[-1.2,1.],max_nfev=5,trace=first_trace,state_callback=saved.append,**options)
    state=saved[-1];second_trace=[]
    resumed=statistical_trust_region(fun,jac,state['values'],max_nfev=11,
        initial_radius=state['trust_radius'],initial_damping=state['damping'],trace=second_trace,**options)
    np.testing.assert_array_equal(full.x,resumed.x)
    combined=first_trace+second_trace
    assert len(combined)==len(full_trace)
    for a,b in zip(full_trace,combined,strict=True):
        assert {k:v for k,v in a.items() if k!='evaluation'} == {k:v for k,v in b.items() if k!='evaluation'}
