"""Independent checks of the explicitly selected local final-curvature policy."""
from copy import deepcopy
import numpy as np
import pytest
from matrix_trinity.correlated_thermal_workflow import assemble_correlated_operators


def fields():
    initial=dict(frequencies_cm=[700.],linear_cm=[0.],dvr_hamiltonian_cm=[[0.]],
        dvr_mixed_potential_cm=[[[0.]]],dvr_mixed_momentum_imag_cm=[[[0.]]])
    final=dict(potential_cm=[[[-140.]]],kinetic_cm=[[[700.]]],
        linear_couplings_cm=[[[0.]]],dvr_hamiltonian_cm=[[10000.]],
        dvr_mixed_potential_cm=[[[0.]]],dvr_mixed_momentum_imag_cm=[[[0.]]])
    optical=dict(dvr_dipoles_au=[[[[1.]],[[0.]],[[0.]]]],
        sam_derivatives_au=[[[0.,0.,0.]]],representation='diabatic')
    return initial,final,optical


def assemble(initial,final,optical,**kwargs):
    return assemble_correlated_operators(initial,final,optical,0.,[1,1],6,
        dict(maximum_states=10000,maximum_bytes=10**8),**kwargs)


def test_negative_final_curvature_requires_explicit_opt_in():
    initial,final,optical=fields()
    with pytest.raises(ValueError,match='bounded complete SAM'):
        assemble(initial,final,optical)
    with pytest.raises(ValueError,match='explicit Boolean'):
        assemble(initial,final,optical,allow_local_unstable_final='yes')


def test_opt_in_retains_signed_curvature_and_matches_independent_fock_projection():
    initial,final,optical=fields()
    prep,operator,*_=assemble(initial,final,optical,allow_local_unstable_final=True)
    # Independent ladder algebra: P_N Q^2 P_N includes intermediate states
    # outside the retained space. No absolute value or frequency replacement.
    occupation=[(n,m) for n in range(7) for m in range(7-n)]
    expected=np.zeros(operator.shape)
    for i,(n,m) in enumerate(occupation):
        expected[i,i]=10000.+700.*(n-m)+(-140.-700.)/2*(n+.5)
        for j,(nn,mm) in enumerate(occupation):
            if mm==m and nn==n+2:
                expected[i,j]=expected[j,i]=(-140.-700.)/4*np.sqrt((n+1)*(n+2))
    actual=operator@np.eye(operator.shape[0])
    np.testing.assert_allclose(actual,expected,atol=2e-11)
    np.testing.assert_allclose(actual,actual.T,atol=1e-12)
    assert final['potential_cm'][0][0][0]==-140.
    # Initial Gibbs generator is identical in either final-curvature policy.
    positive=deepcopy(final);positive['potential_cm']=[[[700.]]]
    stable_prep=assemble(initial,positive,optical)[0]
    np.testing.assert_array_equal(prep@np.eye(prep.shape[0]),stable_prep@np.eye(prep.shape[0]))


@pytest.mark.parametrize('which',['initial','kinetic','nonfinite','asymmetric'])
def test_opt_in_preserves_initial_stability_and_operator_guards(which):
    initial,final,optical=fields()
    if which=='initial':initial['frequencies_cm']=[-700.]
    elif which=='kinetic':final['kinetic_cm']=[[[-700.]]]
    elif which=='nonfinite':final['potential_cm']=[[[float('nan')]]]
    else:final['dvr_hamiltonian_cm']=[[10000.,1.],[0.,10000.]]
    with pytest.raises(ValueError):
        assemble(initial,final,optical,allow_local_unstable_final=True)


def test_v5_local_response_matches_dense_spectral_sum_and_keeps_v4_gate():
    from matrix_trinity.correlated_thermal_workflow import run_correlated_thermal_workflow
    initial,final,optical=fields()
    r=dict(schema='matrix.trinity.coupled_thermal_request.v5',
        final_curvature_policy='retain_in_local_response',pes_model='VH',temperature_K=300.,
        reference=dict(coordinate_basis_id='q',geometry_id='g',electronic_gauge_id='e',
            electronic_state_labels=['s1'],source_sha256={'fixture':'0'*64},electronic_origins_cm=[10000.]),
        initial=initial,final=final,optical=optical,
        motion_partition=dict(all_quantum_modes=['sam','lam'],harmonic_bath_modes=['sam'],dvr_modes=['lam']),
        qualifications={k:'PASS' for k in ['fit','kinetic','dvr_basis','dvr_domain',
            'joint_transport','joint_electronic_phase','single_counted_partition']},
        controls=dict(grid_cm=list(np.arange(7000.,12001.,10.)),sigma_cm=50.,weights=[1,1],budgets=[6,8],
            maximum_states=10000,maximum_bytes=10**8,maximum_steps=100,checkpoint_steps=4,
            relative_l1_tolerance=1e-10,basis_relative_l1_tolerance=1e-12,partition_relative_tolerance=1e-9,
            purification_steps=40,purification_check_steps=4,purification_tolerance=1e-12))
    default=deepcopy(r);default['schema']='matrix.trinity.coupled_thermal_request.v4'
    del default['final_curvature_policy']
    with pytest.raises(ValueError,match='bounded complete SAM'):
        run_correlated_thermal_workflow(default)
    invalid=deepcopy(r);invalid['final_curvature_policy']='anything'
    with pytest.raises(ValueError,match='unknown final-curvature'):
        run_correlated_thermal_workflow(invalid)
    result=run_correlated_thermal_workflow(r)
    assert result['final_curvature_policy']=='retain_in_local_response'
    assert result['minimum_final_SAM_curvatures_cm']==[-140.]
    assert result['global_excited_state_stability_asserted'] is False
    assert result['status']=='numerical_controls_pending'
    limits=dict(maximum_states=10000,maximum_bytes=10**8)
    operator=assemble_correlated_operators(initial,final,optical,300.,[1,1],8,limits,
        allow_local_unstable_final=True)[1]
    eigen,u=np.linalg.eigh(operator@np.eye(operator.shape[0]))
    grid=np.array(r['controls']['grid_cm'])
    expected=np.exp(-.5*((grid[:,None]-eigen)/50.)**2)@abs(u[0])**2/(np.sqrt(2*np.pi)*50.)
    np.testing.assert_allclose(result['density_au2_per_cm'],expected,atol=2e-12)
