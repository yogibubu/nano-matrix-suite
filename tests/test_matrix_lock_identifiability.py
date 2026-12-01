"""Profiles use analytic nuisance optimization and declared QM rows only."""
import numpy as np
import pytest
from matrix_rovib.fit_identifiability import profile_and_predicate_sensitivity


def test_profiles_and_qm_width_changes_match_independent_linear_solutions():
    j=np.array([[1.,1.],[1.,1.01],[.1,0.]])
    y=np.array([1.,1.1,.05]);x=np.linalg.lstsq(j,y,rcond=None)[0]
    fun=lambda p:j@p-y
    result=profile_and_predicate_sensitivity(fun,lambda p:j,x,[-100.,-100.],[100.,100.],[1.,1.],
        data_count=2,predicate_count=1,parameter_names=['a','b'],profile_count=1,max_nfev=20)
    assert result['complete']
    assert result['parameter_dependence'][0]['data_to_augmented_error_ratio']>1
    for row in result['profiles']:
        assert row['values'][0]==row['target']
        assert row['delta_chi_square']==pytest.approx(1.,abs=1.e-8)
    for row in result['qm_width_sensitivity']:
        weights=np.array([1.,1.,1/row['qm_sigma_factor']])
        expected=np.linalg.lstsq(j*weights[:,None],y*weights,rcond=None)[0]
        np.testing.assert_allclose(row['values'],expected,atol=1.e-8)


def test_single_parameter_profile_needs_no_nuisance_optimizer():
    result=profile_and_predicate_sensitivity(lambda p:np.array([p[0]-1.,p[0]-1.]),
        lambda p:np.ones((2,1)),[1.],[-10.],[10.],[1.],data_count=1,predicate_count=1,
        parameter_names=['x'],profile_count=1)
    assert result['complete']
    assert all(r['termination']=='statistical_stationarity' or r['termination']=='no_nuisance_parameters'
               for r in result['qm_width_sensitivity'])
    assert all(r['converged'] for r in result['profiles'])


def test_saved_completed_profiles_are_reused():
    j=np.array([[1.,1.],[1.,1.01],[.1,0.]])
    y=np.array([1.,1.1,.05]);x=np.linalg.lstsq(j,y,rcond=None)[0];calls=[]
    def fun(p):calls.append(1);return j@p-y
    options=dict(data_count=2,predicate_count=1,parameter_names=['a','b'],profile_count=1,max_nfev=20)
    first=profile_and_predicate_sensitivity(fun,lambda p:j,x,[-100.,-100.],[100.,100.],[1.,1.],**options)
    calls.clear()
    again=profile_and_predicate_sensitivity(fun,lambda p:j,x,[-100.,-100.],[100.,100.],[1.,1.],resume=first,**options)
    assert again['complete'] and again['profiles']==first['profiles']
    assert len(calls)==1


@pytest.mark.parametrize('axis',['a','b','c'])
def test_factorized_unit_dipole_matches_explicit_product_operator(axis):
    from pathlib import Path
    import runpy
    from matrix_rovib.native_rotor import dipole_transition_matrix
    function=runpy.run_path(str(Path(__file__).resolve().parents[1]/'examples/lock/freeze_lam_predictions.py'))['unit_axis_amplitudes']
    rng=np.random.default_rng(719);lo=rng.normal(size=(9,4))+1j*rng.normal(size=(9,4))
    up=rng.normal(size=(15,5))+1j*rng.normal(size=(15,5))
    rotation=dipole_transition_matrix(1,2,axis,'Ir')
    expected=lo.conj().T@np.kron(np.eye(3),rotation)@up
    np.testing.assert_allclose(function(lo,up,3,1,2,axis,'Ir'),expected,rtol=1.e-13,atol=1.e-13)
