import numpy as np
import pytest
from matrix_rovib.qm_subspace_fit import fit_identifiable_qm_subspaces


def fit(j,y,**kwargs):
    return fit_identifiable_qm_subspaces(lambda x:j@x-y,lambda x:j,
        kwargs.pop('values',np.zeros(j.shape[1])),kwargs.pop('lower',np.full(j.shape[1],-np.inf)),
        kwargs.pop('upper',np.full(j.shape[1],np.inf)),kwargs.pop('scales',np.ones(j.shape[1])),**kwargs)


def test_data_combination_refined_and_weak_direction_keeps_correlated_qm_predicates():
    j=np.array([[1.,1.],[2.,2.],[.2,-.1],[.3,.4]])
    y=np.array([3.,6.,.1,.2])
    result=fit(j,y,data_count=2,max_nfev=30,joint_tolerance=1e-7,line_tolerance=1e-7)
    expected=np.linalg.lstsq(j,y,rcond=None)[0]
    assert result.success
    np.testing.assert_allclose(result.x,expected,atol=1e-7)
    assert result.subspace_report['experimental_rank']==1
    assert result.subspace_report['weak_dimension']==1
    assert not result.subspace_report['objective_changed']


def test_rotated_coordinates_preserve_original_physical_bounds():
    j=np.array([[1.,1.],[1.,-1.]])
    result=fit(j,np.array([4.,0.]),data_count=1,lower=np.array([-1.,-3.]),upper=np.array([1.,3.]),max_nfev=100)
    assert result.success
    assert -1<=result.x[0]<=1 and -3<=result.x[1]<=3
    assert result.x[0] > .99


def test_no_qm_support_for_experimental_null_direction_is_rejected():
    with pytest.raises(ValueError,match='QM predicates'):
        fit(np.ones((2,2)),np.ones(2),data_count=2)


def test_parameter_unit_changes_do_not_change_solution():
    j=np.array([[1.,1.],[2.,2.],[.2,-.1],[.3,.4]]);y=np.array([3.,6.,.1,.2])
    units=np.array([1e-8,1e7])
    a=fit(j,y,data_count=2,max_nfev=30)
    b=fit(j*units,y,data_count=2,max_nfev=30,scales=1/units)
    assert a.success and b.success
    np.testing.assert_allclose(a.x,b.x*units,atol=1e-7)


def test_evaluation_budget_does_not_report_stationarity_or_make_hidden_final_calls():
    calls=[]
    def fun(x):calls.append(1);return np.array([x[0]-10.])
    result=fit_identifiable_qm_subspaces(fun,lambda x:np.ones((1,1)),[0.],[-np.inf],[np.inf],[1.],data_count=1,max_nfev=1)
    assert not result.success and result.nfev==len(calls)==1


def test_native_lam_method_and_accepted_restart(tmp_path):
    import runpy
    from pathlib import Path
    from matrix_rovib import fit_lam_assigned_spectrum
    surface,request=runpy.run_path(str(Path(__file__).with_name('test_matrix_lock_fit_convergence.py')))['_fit_problem']()
    request['options'].update(method='qm_subspace',workspace_checkpoint_path=str(tmp_path/'state.npz'))
    result=fit_lam_assigned_spectrum(surface,request).payload
    assert result['success']
    assert result['optimizer']['identifiable_subspaces']['all_physical_parameters_refined']
    request['options']['resume_workspace']=request['options']['workspace_checkpoint_path']
    again=fit_lam_assigned_spectrum(surface,request).payload
    assert again['success'] and again['metrics']['hamiltonian_solves']==0


def test_nonlinear_data_combination_is_refined_without_freezing_weak_constants():
    def fun(x):return np.array([np.exp(x.sum())-2.,x[0]-x[1]])
    def jac(x):return np.array([[np.exp(x.sum()),np.exp(x.sum())],[1.,-1.]])
    result=fit_identifiable_qm_subspaces(fun,jac,[0.,0.],[-2.,-2.],[2.,2.],[1.,1.],
        data_count=1,max_nfev=50,joint_tolerance=1e-6,line_tolerance=1e-6)
    assert result.success
    np.testing.assert_allclose(result.x,np.full(2,np.log(2)/2),atol=1e-6)


def test_native_weak_qm_direction_is_fitted_as_a_combination():
    import runpy
    from pathlib import Path
    from matrix_rovib import fit_lam_assigned_spectrum, solve_lam_rotation
    surface,request=runpy.run_path(str(Path(__file__).with_name('test_matrix_lock_fit_convergence.py')))['_fit_problem']()
    # These lines include excited LAM states. Pure ground-LAM rotational
    # transitions cancel F and cannot identify its combinations.
    truth=solve_lam_rotation(surface,j_values=(0,1),lam_state_count=3)
    request['observations']=[dict(label=str(k),lower=dict(J=0,reference_index=0),
        upper=dict(J=1,reference_index=k),uncertainty_MHz=.01,
        frequency_MHz=float(truth.blocks[1].energies_MHz[k]-truth.blocks[0].energies_MHz[0])) for k in (1,2)]
    request['variables']=[dict(path=path,initial=value,scale=.1) for path,value in
        [('F.scale',1.05),('F.0.0.scale',.95)]]
    request['predicates']=[dict(path=v['path'],value=1.,sigma=.2) for v in request['variables']]
    request['options'].update(method='qm_subspace',max_nfev=100,
        convergence=dict(mode='statistical',joint_tolerance=1e-6,line_tolerance=1e-6))
    result=fit_lam_assigned_spectrum(surface,request).payload
    assert result['success']
    assert result['metrics']['data_rank']==1 and result['metrics']['augmented_rank']==2
    assert result['optimizer']['identifiable_subspaces']['weak_dimension']==1
    np.testing.assert_allclose([v['value'] for v in result['variables']],[1.,1.],atol=.002)


def test_roundoff_sensitivity_is_not_experimental_information_by_default():
    j=np.array([[1e-13,2e-13],[1.,0.],[0.,1.]])
    with pytest.raises(ValueError,match='no experimentally supported'):
        fit(j,np.ones(3),data_count=1)
