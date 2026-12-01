from dataclasses import replace
import numpy as np
import pytest
from pathlib import Path
from runpy import run_path
problem=run_path(str(Path(__file__).with_name('test_matrix_lock_adaptive_couplings.py')))['problem']
from matrix_rovib import build_nmode_lam_surface,select_nmode_couplings,propagate_nmode_qm_uncertainty


def expansion(coefficients,powers,reference='absolute'):
    return dict(coefficients=np.asarray(coefficients),active_powers=[[0] for _ in powers],
        contracted_powers=powers,coefficient_frame='reference',reference=reference)


def tensor_problem():
    surface,spec,blocks,request=problem()
    coeff=np.broadcast_to([[1.,2.,3.],[2.,4.,6.]],(5,2,3)).copy()
    spec['tensor_surfaces']={'dipole_au':expansion(coeff,[[0,0],[2,0]])}
    return surface,spec,blocks,request


def test_moments_include_higher_powers_and_tensor_components():
    surface,spec,_,_=tensor_problem()
    spec['tensor_surfaces']['spin_tensor_surfaces_MHz.electron.fermi_contact_MHz']=expansion(
        np.broadcast_to([1.,4.],(5,2)),[[0,0],[4,0]])
    contracted=build_nmode_lam_surface(surface,spec,[])
    np.testing.assert_allclose(contracted.dipole_au,np.broadcast_to([2.,4.,6.],surface.grid_shape+(3,)),atol=1e-12)
    np.testing.assert_allclose(contracted.spin_tensor_surfaces_MHz['electron.fermi_contact_MHz'],4.,atol=1e-12)
    assert contracted.F_MHz is surface.F_MHz


def test_tensor_uses_the_actual_coupled_vscf_density():
    surface,spec,blocks,_=tensor_problem()
    coupled=build_nmode_lam_surface(surface,spec,blocks)
    bare=build_nmode_lam_surface(surface,spec,[])
    assert np.max(abs(coupled.dipole_au-bare.dipole_au))>1e-4
    # At the active origin the supplied q_active^2 Q^2 coupling vanishes.
    np.testing.assert_allclose(coupled.dipole_au[:,1],bare.dipole_au[:,1],atol=1e-12)


def test_complete_kinetic_form_retains_rho_fluctuations():
    surface,spec,_,_=problem()
    f=np.diag([5.,7.]);r=np.diag([10.,8.,6.]);rho=np.zeros((3,2));rho[0,0]=.1
    slope=np.zeros((3,2));slope[0,0]=.2
    spec['tensor_surfaces']={
        'F_MHz':expansion(np.broadcast_to(f,(5,1,2,2)),[[0,0]]),
        'rho':expansion(np.broadcast_to(np.stack([rho,slope]),(5,2,3,2)),[[0,0],[1,0]]),
        'R_MHz':expansion(np.broadcast_to(r,(5,1,3,3)),[[0,0]])}
    contracted=build_nmode_lam_surface(surface,spec,[])
    np.testing.assert_allclose(contracted.F_MHz,np.broadcast_to(f,contracted.F_MHz.shape))
    np.testing.assert_allclose(contracted.rho,np.broadcast_to(rho,contracted.rho.shape),atol=1e-14)
    expected=r+.5*slope@f@slope.T
    np.testing.assert_allclose(contracted.R_MHz,np.broadcast_to(expected,contracted.R_MHz.shape),atol=1e-12)
    assert contracted.R_MHz[0,0,0,0]>r[0,0]


@pytest.mark.parametrize('change',['frame','incomplete','negative','empty'])
def test_unphysical_or_ambiguous_tensor_inputs_rejected(change):
    surface,spec,_,_=tensor_problem()
    if change=='frame':spec['tensor_surfaces']['dipole_au']['coefficient_frame']='local'
    elif change=='incomplete':spec['tensor_surfaces']['rho']=expansion(np.zeros((5,1,3,2)),[[0,0]])
    elif change=='empty':spec['tensor_surfaces']['dipole_au']=expansion(np.zeros((5,0,3)),[])
    else:
        matrix=np.eye(5);matrix[0,0]=-1
        spec['tensor_surfaces']['quadratic_kinetic_MHz']=expansion(np.broadcast_to(matrix,(5,1,5,5)),[[0,0]])
    with pytest.raises(ValueError):build_nmode_lam_surface(surface,spec,[])


def test_increment_requires_reference_and_is_added_once():
    surface,spec,_,_=tensor_problem()
    spec['tensor_surfaces']['dipole_au']['reference']='increment'
    with pytest.raises(ValueError,match='reference'):build_nmode_lam_surface(surface,spec,[])
    surface=replace(surface,dipole_au=np.ones(surface.grid_shape+(3,)))
    result=build_nmode_lam_surface(surface,spec,[])
    np.testing.assert_allclose(result.dipole_au,np.broadcast_to([3.,5.,7.],result.dipole_au.shape))


def test_joint_physical_and_numerical_selection_with_vscf_probe():
    surface,spec,blocks,request=problem()
    result=select_nmode_couplings(surface,request,spec,blocks,frequency_budget_MHz=.01,
        numerical_policy=dict(maximum_vscf_quanta=8,native=dict(axes=['lam_states'])))
    report=result.report
    assert report['qualified'] and report['basis_convergence_certified']
    assert report['selected_blocks']==['important']
    np.testing.assert_allclose(report['combined_error_estimate_MHz'],
        abs(np.asarray(report['selected_minus_full_MHz']))+report['numerical_envelope_MHz'])
    assert all(np.asarray(report['combined_error_estimate_MHz'])<=.01)
    assert report['numerical_checks'][0]['history'][0]['vscf_probe_quanta']==6


def test_exhausted_native_accuracy_cannot_certify_physical_selection():
    surface,spec,blocks,request=problem()
    result=select_nmode_couplings(surface,request,spec,blocks,frequency_budget_MHz=.01,
        numerical_policy=dict(maximum_vscf_quanta=8,native=dict(axes=['grid'],maximum_grid_sizes=[5,3])))
    assert not result.report['qualified'] and not result.report['basis_convergence_certified']


def uncertainty_problem():
    surface,spec,blocks,request=tensor_problem()
    # No dipole in this spectral calculation: strengths are not requested.
    # The native evaluator computes strengths if present, so provide nonzero components.
    parameters=[dict(name=f'c{i}',units='au',step=1e-3,targets=[dict(
        path=['specification','tensor_surfaces','dipole_au','coefficients',p,i,0]) for p in range(5)]) for i in range(2)]
    weights=np.zeros(surface.grid_shape+(3,));weights[...,0]=1/np.prod(surface.grid_shape)
    outputs=[dict(name='mean dipole x',field='dipole_au',weights=weights)]
    return surface,spec,blocks,request,parameters,outputs


def test_correlated_qm_covariance_survives_contraction_and_predicate_export():
    surface,spec,_,request,parameters,outputs=uncertainty_problem()
    c=np.array([[.04,-.018],[-.018,.01]])
    report=propagate_nmode_qm_uncertainty(surface,request,spec,[],parameters,c,contracted_outputs=outputs)
    assert report['qualified']
    expected=np.array([1.,.5])@c@np.array([1.,.5])
    np.testing.assert_allclose(report['contracted_values'],[2.],atol=1e-12)
    np.testing.assert_allclose(report['contracted_covariance'],[[expected]],rtol=1e-9)
    np.testing.assert_allclose(np.asarray(report['jacobian'])[0],[1.,.5],atol=1e-9)
    np.testing.assert_allclose(report['frequency_covariance_MHz2'],0.,atol=1e-20)
    assert report['evaluation_count']==9 and not report['predicates']


def test_pes_uncertainty_recontracts_modal_states_and_changes_native_frequencies():
    surface,spec,blocks,request,_,outputs=uncertainty_problem()
    # A common physical quartic perturbation to mode zero at every path point.
    parameters=[dict(name='quartic',units='cm-1',step=.001,targets=[dict(
        path=['specification','one_mode_coefficients_cm',0,p,0]) for p in range(5)])]
    report=propagate_nmode_qm_uncertainty(surface,request,spec,blocks,parameters,[[.01]],contracted_outputs=outputs)
    j=np.asarray(report['jacobian'])[:,0]
    assert report['qualified'] and abs(j[0])>1e-3 and np.max(abs(j[1:]))>1e-2
    np.testing.assert_allclose(report['joint_covariance'],.01*np.outer(j,j),atol=1e-10)


@pytest.mark.parametrize('fault',['covariance','target','step','weights'])
def test_uncertainty_rejects_invalid_physical_registry(fault):
    surface,spec,_,request,parameters,outputs=uncertainty_problem();c=np.eye(2)
    if fault=='covariance':c[0,1]=3
    if fault=='target':parameters[0]['targets'][0]['path']=['specification','maximum_quanta']
    if fault=='step':parameters[0]['step']=0
    if fault=='weights':outputs[0]['weights']=[1.]
    with pytest.raises(ValueError):propagate_nmode_qm_uncertainty(surface,request,spec,[],parameters,c,contracted_outputs=outputs)


def test_quartic_basis_exhaustion_is_not_reported_as_convergence():
    surface,spec,blocks,request=problem()
    spec['one_mode_coefficients_cm'][0][:]=8.
    result=select_nmode_couplings(surface,request,spec,blocks,frequency_budget_MHz=1e-8,
        numerical_policy=dict(maximum_vscf_quanta=6,native=dict(axes=['lam_states'])))
    assert not result.report['qualified']
    assert not result.report['basis_convergence_certified']
    assert any(check['reason']=='VSCF representation budget exhausted' for check in result.report['numerical_checks'])


def test_native_refinement_preserves_tracking_from_promoted_full_reference():
    surface,spec,blocks,request=problem()
    request['lam_states']=13
    request['observations']=request['observations'][:2]
    result=select_nmode_couplings(surface,request,spec,blocks,frequency_budget_MHz=.01,
        numerical_policy=dict(maximum_vscf_quanta=8,native=dict(axes=['lam_states'])))
    assert result.report['qualified'] and result.report['basis_convergence_certified']


def test_harmonic_frequency_uncertainty_moves_the_zpe_reference():
    surface,spec,_,request=problem()
    # Spatial variation prevents a pure additive energy shift cancelling in lines.
    parameter=dict(name='frequency curvature',units='cm-1',step=1e-3,
        targets=[dict(path=['specification','frequencies_cm',p,0],factor=float(q*q))
            for p,q in enumerate(surface.coordinates[0]) if q!=0])
    weights=np.full(surface.grid_shape,1/np.prod(surface.grid_shape))
    report=propagate_nmode_qm_uncertainty(surface,request,spec,[],[parameter],[[.01]],
        contracted_outputs=[dict(name='PES mean',field='potential_MHz',weights=weights)])
    expected=.5*np.mean(surface.coordinates[0]**2)*29979.2458
    assert report['qualified']
    np.testing.assert_allclose(np.asarray(report['jacobian'])[0,0],expected,rtol=1e-7)
    assert np.max(abs(np.asarray(report['jacobian'])[1:]))>1


def test_kinetic_predicate_and_spectral_cross_covariance():
    surface,spec,_,request=problem()
    request['observations']=[dict(row,upper=dict(J=1,reference_index=k))
        for row,k in zip(request['observations'],(1,2,4),strict=True)]
    r=np.broadcast_to(np.diag([1000.,700.,500.]),(5,1,3,3)).copy()
    spec['tensor_surfaces']={'R_MHz':expansion(r,[[0,0]])}
    parameters=[dict(name='A',units='MHz',step=.01,targets=[dict(
        path=['specification','tensor_surfaces','R_MHz','coefficients',p,0,0,0]) for p in range(5)])]
    weights=np.zeros(surface.grid_shape+(3,3));weights[...,0,0]=1/np.prod(surface.grid_shape)
    outputs=[dict(name='mean A offset',field='R_MHz',weights=weights,offset=-1000.,fit_path='R.offset.0.0')]
    report=propagate_nmode_qm_uncertainty(surface,request,spec,[],parameters,[[4.]],contracted_outputs=outputs)
    assert report['qualified']
    j=np.asarray(report['jacobian'])[:,0]
    np.testing.assert_allclose(j[0],1.,atol=1e-8)
    assert max(abs(j[1:]))>.1
    assert report['predicates'][0]['path']=='R.offset.0.0'
    assert abs(report['predicates'][0]['value'])<1e-10
    np.testing.assert_allclose(report['predicate_covariance'],[[4.]],rtol=1e-8)
    from matrix_rovib import fit_lam_assigned_spectrum
    for row,value in zip(request['observations'],report['frequencies_MHz'],strict=True):row['frequency_MHz']=value
    request.update(variables=[dict(path='R.offset.0.0',initial=0.,scale=1.)],
        predicates=report['predicates'],predicate_covariance=report['predicate_covariance'])
    fitted=fit_lam_assigned_spectrum(build_nmode_lam_surface(surface,spec,[]),request).payload
    assert fitted['success'] and fitted['whitening']['qm_correlations']
    np.testing.assert_allclose(report['contracted_frequency_cross_covariance'],4.*j[None,1:],atol=1e-7)


def test_two_active_coordinates_and_packed_spin_tensor():
    surface,spec,_,_=problem()
    shape=(5,3,3)
    surface=replace(surface,coordinates=(*surface.coordinates,surface.coordinates[1]),
        potential_MHz=np.repeat(surface.potential_MHz[:,:,None],3,axis=2),
        F_MHz=np.broadcast_to(np.eye(3)*50000.,shape+(3,3)),rho=np.zeros(shape+(3,3)),
        R_MHz=np.broadcast_to(np.diag([1000.,700.,500.]),shape+(3,3)),periodic=(False,False,False))
    spec['active_dimension']=2
    coefficients=np.broadcast_to([1.,2.,3.,0.,0.,0.],(5,1,6))
    spec['tensor_surfaces']={'spin_tensor_surfaces_MHz.electron.anisotropic_spin_rotation_tensor_MHz':dict(
        coefficients=coefficients,active_powers=[[2,0]],contracted_powers=[[2,0]],
        coefficient_frame='reference',reference='absolute')}
    result=build_nmode_lam_surface(surface,spec,[])
    values=result.spin_tensor_surfaces_MHz['electron.anisotropic_spin_rotation_tensor_MHz']
    np.testing.assert_allclose(values[:,0,:,0],.5)
    np.testing.assert_allclose(values[:,1,:,0],0.)
    assert values.shape==shape+(6,)


def test_qualification_preserves_the_production_vscf_default():
    surface,spec,blocks,request=problem()
    spec.pop('maximum_quanta')
    # Production defaults to 16: a maximum of 10 must not silently lower it.
    with pytest.raises(ValueError,match='independent enlargement'):
        select_nmode_couplings(surface,request,spec,blocks,frequency_budget_MHz=.01,
            numerical_policy=dict(maximum_vscf_quanta=10,native=dict(axes=['lam_states'])))
