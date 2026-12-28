"""A stopped SATI propagation resumes without repeating completed actions."""
import numpy as np


def test_initial_checkpoint_reuse_accepts_changed_final_fields_only(tmp_path):
    from copy import deepcopy
    import pytest
    from matrix_trinity.thermal_checkpoint import (initial_request_checkpoint_identity,
        reuse_initial_thermal_checkpoint,save_checkpoint,load_checkpoint)
    source=dict(schema='matrix.trinity.coupled_thermal_request.v6',temperature_K=300.,
        reference=dict(coordinate_basis_id='q',geometry_id='g'),
        initial=dict(frequencies_cm=[600.],linear_cm=[0.],dvr_hamiltonian_cm=[[0.]],
            dvr_mixed_potential_cm=[[[0.]]],dvr_mixed_momentum_imag_cm=[[[0.]]]),
        final={'energy':25000.},controls=dict(weights=[1,2],budgets=[2],purification_steps=240,
            purification_check_steps=8,purification_tolerance=1e-10))
    target=deepcopy(source);target['schema']='matrix.trinity.coupled_thermal_request.v13';target['final']['energy']=26000.
    identity=initial_request_checkpoint_identity(source,2)
    save_checkpoint(tmp_path/'old','initial_packet',identity,{'packet':np.array([1.,0.,0.,0.])},
        dict(converged=True,relative_action_change=0.,steps=0))
    result=reuse_initial_thermal_checkpoint(source,target,2,tmp_path/'old',tmp_path/'new')
    assert result['status']=='REUSED_IDENTICAL_INITIAL_CHECKPOINT'
    arrays,metadata=load_checkpoint(tmp_path/'new','initial_packet',initial_request_checkpoint_identity(target,2))
    np.testing.assert_array_equal(arrays['packet'],[1.,0.,0.,0.])
    assert metadata['initial_reference_reuse']['identical_initial_hamiltonian']
    target['initial']['linear_cm']=[.001]
    with pytest.raises(ValueError,match='identical Hamiltonian'):
        reuse_initial_thermal_checkpoint(source,target,2,tmp_path/'old',tmp_path/'wrong')
import pytest
from scipy.sparse.linalg import LinearOperator
from matrix_trinity.thermofield_lvc import gaussian_lanczos_profile


def test_exact_mid_recurrence_resume_and_completed_channel_reuse(tmp_path):
    n=48;h=np.diag(np.linspace(9000.,11000.,n))
    h+=np.diag(np.full(n-1,240.),1)+np.diag(np.full(n-1,240.),-1)
    calls=[]
    op=LinearOperator((n,n),matvec=lambda x:(calls.append(1) or h@x),dtype=float)
    grid=np.arange(8000.,12001.,10.);mu=np.array([[1.,0.,0.]])
    controls=dict(sigma_cm=50.,maximum_steps=160,checkpoint_steps=4,
        relative_l1_tolerance=1e-10,reduce_components=False)
    reference,audit=gaussian_lanczos_profile(op,mu,grid,**controls);reference_calls=len(calls)
    identity='a'*64
    def interrupt(value):
        if value['steps']==4:raise InterruptedError('planned interruption')
    calls.clear()
    with pytest.raises(InterruptedError):
        gaussian_lanczos_profile(op,mu,grid,checkpoint_directory=tmp_path,
            checkpoint_operator_sha256=identity,status_callback=interrupt,**controls)
    assert len(calls)==4
    calls.clear()
    resumed,result=gaussian_lanczos_profile(op,mu,grid,checkpoint_directory=tmp_path,
        checkpoint_operator_sha256=identity,**controls)
    np.testing.assert_array_equal(resumed,reference)
    assert len(calls)==reference_calls-4
    assert result==audit
    calls.clear()
    reused,_=gaussian_lanczos_profile(op,mu,grid,checkpoint_directory=tmp_path,
        checkpoint_operator_sha256=identity,**controls)
    np.testing.assert_array_equal(reused,reference);assert not calls
    with pytest.raises(ValueError,match='checkpoint or input differs'):
        gaussian_lanczos_profile(op,mu,grid,checkpoint_directory=tmp_path,
            checkpoint_operator_sha256='b'*64,**controls)


def test_checkpoint_corruption_is_detected_before_reuse(tmp_path):
    from matrix_trinity.thermal_checkpoint import save_checkpoint,load_checkpoint
    save_checkpoint(tmp_path,'test','a'*64,dict(x=np.arange(4.)),dict(status='PASS'))
    path=tmp_path/'test.npz';path.write_bytes(path.read_bytes()+b'corruption')
    with pytest.raises(ValueError,match='checkpoint or input differs'):
        load_checkpoint(tmp_path,'test','a'*64)


def test_correlated_initial_packet_and_completed_channels_are_both_reused(tmp_path,monkeypatch):
    from scipy.sparse import csr_matrix
    from matrix_trinity.coupled_dvr_thermal import CoupledDVRThermalOperator
    import matrix_trinity.correlated_dvr_thermal as thermal
    h0=np.array([[0.,30.],[30.,450.]]);hf=np.array([[10000.,70.],[70.,10400.]])
    reference=np.diag([0.,400.]);eye=np.eye(2);bath=csr_matrix((1,1))
    limits=dict(maximum_states=10000,maximum_bytes=10**8)
    prep=CoupledDVRThermalOperator(bath,np.kron(h0,eye)-np.kron(eye,reference),1,**limits)
    final=CoupledDVRThermalOperator(bath,np.kron(hf,eye)-np.kron(eye,h0),1,**limits)
    mu=np.zeros((1,3,4,4));mu[0,0]=np.eye(4);sam=[[csr_matrix((1,1)) for _ in range(3)]]
    controls=dict(temperature_K=300.,sigma_cm=50.,maximum_steps=80,checkpoint_steps=4,
        relative_l1_tolerance=1e-10,purification_steps=20,purification_check_steps=2,
        purification_tolerance=1e-12,maximum_bytes=10**8,checkpoint_directory=tmp_path,
        checkpoint_operator_sha256='c'*64)
    first,audit=thermal.correlated_dvr_thermal_profile(final,prep,reference,mu,sam,
        np.arange(9000.,11501.,10.),**controls)
    def no_action(*args,**kwargs):raise AssertionError('completed numerical work was recomputed')
    monkeypatch.setattr(thermal,'imaginary_time_action',no_action)
    monkeypatch.setattr(final,'_matvec',no_action)
    second,reused=thermal.correlated_dvr_thermal_profile(final,prep,reference,mu,sam,
        np.arange(9000.,11501.,10.),**controls)
    np.testing.assert_array_equal(second,first)
    assert reused['partition_ratio']==audit['partition_ratio']


def test_compiled_gaussian_grid_matches_dense_sum_and_retains_subnormal_tails():
    from matrix_trinity.thermofield_lvc import _gaussian_spectral_grid
    nodes=np.array([-1000.,0.,500.,9000.]);strength=np.array([.3,.8,.5,.1])
    grid=np.arange(-4000.,11001.,5.);sigma=50.
    exact=np.exp(-.5*((grid[:,None]-nodes)/sigma)**2)@strength/(np.sqrt(2*np.pi)*sigma)
    np.testing.assert_allclose(_gaussian_spectral_grid(nodes,strength,grid,sigma),exact,rtol=2e-14,atol=1e-300)
    tails=_gaussian_spectral_grid(np.array([0.]),np.array([1.]),np.array([1500.,1900.,2000.]),50.)
    assert tails[0]>0 and tails[1]>0 and tails[2]==0.
