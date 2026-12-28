"""Independent additivity and checkpoint interoperability of channel tasks."""
import numpy as np
import pytest
from scipy.sparse import csr_matrix,csc_matrix
from matrix_trinity.thermofield_lvc import gaussian_lanczos_profile


def test_channel_tasks_reproduce_the_full_dense_spectrum_and_share_cache(tmp_path):
    rng=np.random.default_rng(59);a=rng.normal(size=(24,24));h=csr_matrix((a+a.T)*50+np.diag(np.arange(24)*90+10000.))
    sources=rng.normal(size=(24,3));grid=np.arange(9000.,13000.,5.)
    options=dict(sigma_cm=50.,maximum_steps=64,checkpoint_steps=4,relative_l1_tolerance=1e-8,
        source_vectors=csc_matrix(sources),reduce_components=False,
        checkpoint_directory=tmp_path,checkpoint_operator_sha256='1'*64)
    partials=[]
    for c in (2,0,1):
        y,reports=gaussian_lanczos_profile(h,np.zeros((1,3)),grid,channel_indices=[c],**options)
        partials.append(y);assert [r['channel'] for r in reports]==[c]
    class NoRepeatedAction:
        shape=h.shape
        def __matmul__(self,vector):raise AssertionError('completed polarization was restarted')
    status=[]
    full,reports=gaussian_lanczos_profile(NoRepeatedAction(),np.zeros((1,3)),grid,status_callback=status.append,**options)
    np.testing.assert_allclose(full,sum(partials),atol=2e-15,rtol=2e-14)
    assert all(r['checkpoint_reused'] for r in status)
    e,u=np.linalg.eigh(h.toarray());strength=np.sum(abs(u.T@sources)**2,axis=1)
    exact=np.exp(-.5*((grid[:,None]-e)/50.)**2)@strength/(np.sqrt(2*np.pi)*50.)
    assert np.trapezoid(abs(full-exact),grid)/strength.sum()<1e-8


@pytest.mark.parametrize('channels',[[],[0,0],[-1],[3],[True],[1.5]])
def test_invalid_channel_tasks_are_rejected(channels):
    with pytest.raises(ValueError,match='channel'):
        gaussian_lanczos_profile(csr_matrix(np.eye(3)),np.ones((1,3)),np.arange(5.),
            channel_indices=channels,reduce_components=False)


def test_frozen_channel_protocol_has_the_standard_owner():
    from matrix_core import resolve_keymaker_protocol
    from matrix_trinity.correlated_thermal_workflow import run_thermal_channel_task
    p=resolve_keymaker_protocol('sati-thermal-channel-tasks.v1')
    assert (p.owner_api,p.action)==('matrix_trinity.correlated_thermal_workflow','run_thermal_channel_task')
    assert callable(run_thermal_channel_task)


def test_keymaker_channel_task_is_partial_and_full_owner_reuses_it(tmp_path):
    import json
    from matrix_gui.keymaker_cli import run
    from matrix_trinity.correlated_thermal_workflow import run_correlated_thermal_workflow
    h0=np.diag([0.,400.]);hf=np.diag([25000.,25400.,26000.,26400.]);hf[0,3]=hf[3,0]=70.
    mu=np.zeros((2,3,2,2));mu[0,0]=np.eye(2);mu[1,1]=.5*np.eye(2)
    request=dict(schema='matrix.trinity.coupled_thermal_request.v5',pes_model='VH',temperature_K=300.,
        final_curvature_policy='retain_in_local_response',
        reference=dict(coordinate_basis_id='q',geometry_id='g',electronic_gauge_id='e',electronic_state_labels=['s1','s2'],
            source_sha256={'fixture':'0'*64},electronic_origins_cm=[25000.,26000.]),
        initial=dict(frequencies_cm=[],linear_cm=[],dvr_hamiltonian_cm=h0.tolist(),dvr_mixed_potential_cm=[],dvr_mixed_momentum_imag_cm=[]),
        final=dict(potential_cm=[[],[]],kinetic_cm=[[],[]],linear_couplings_cm=[],dvr_hamiltonian_cm=hf.tolist(),dvr_mixed_potential_cm=[],dvr_mixed_momentum_imag_cm=[]),
        optical=dict(dvr_dipoles_au=mu.tolist(),sam_derivatives_au=[],representation='diabatic'),
        motion_partition=dict(all_quantum_modes=['lam'],harmonic_bath_modes=[],dvr_modes=['lam']),
        qualifications={k:'PASS' for k in ['fit','kinetic','dvr_basis','dvr_domain','joint_transport','joint_electronic_phase','single_counted_partition']},
        controls=dict(grid_cm=list(np.arange(24000.,27501.,10.)),sigma_cm=50.,weights=[],budgets=[0,1],
            maximum_states=10000,maximum_bytes=10**8,maximum_steps=80,checkpoint_steps=4,relative_l1_tolerance=1e-10,
            basis_relative_l1_tolerance=1e-9,partition_relative_tolerance=1e-9,purification_steps=40,purification_check_steps=4,purification_tolerance=1e-12))
    task=dict(schema='matrix.trinity.thermal_channel_task.v1',configuration=request,execution=dict(channels=[1],budgets=[0,1]))
    inp=tmp_path/'task.json';out=tmp_path/'partial.json';inp.write_text(json.dumps(task));cache=tmp_path/'cache'
    assert run(['--coupled-thermal-vibronic',str(inp),'--coupled-thermal-output',str(out),'--coupled-thermal-checkpoints',str(cache)])==0
    partial=json.loads(out.read_text());assert partial['status']=='partial_optical_channels_only'
    assert partial['selected_optical_channels']==[1] and not partial['full_spectrum_qualified']
    assert partial['reference']==request['reference']
    updates=[];full=run_correlated_thermal_workflow(request,checkpoint_directory=cache,status_callback=updates.append)
    assert full['status']=='basis_quadrature_and_thermal_checks_passed'
    assert sum(bool(v.get('checkpoint_reused')) and v.get('channel')==1 for v in updates)==2
    independent=run_correlated_thermal_workflow(request)
    np.testing.assert_array_equal(full['density_au2_per_cm'],independent['density_au2_per_cm'])
    assert len(list(cache.glob('*/budget_*_channels_1.json')))==2
    assert len(list(cache.glob('*/budget_?.json')))==2


def test_channel_handoff_requires_original_identity_and_matching_label(tmp_path):
    from matrix_trinity.thermal_checkpoint import save_checkpoint,load_checkpoint,publish_completed_channel
    source=tmp_path/'source';target=tmp_path/'target';identity='a'*64
    save_checkpoint(source,'channel_1_complete',identity,dict(density=np.arange(4.)),
        dict(channel=1,numerical_convergence_observed=True,checks=[dict(relative_l1_change=1e-10)]))
    with pytest.raises(ValueError,match='differs'):
        publish_completed_channel(source,target,1,'b'*64)
    assert publish_completed_channel(source,target,1,identity)['status']=='PUBLISHED_COMPLETED_CHANNEL'
    np.testing.assert_array_equal(load_checkpoint(target,'channel_1_complete',identity)[0]['density'],np.arange(4.))
    assert publish_completed_channel(source,target,1,identity)['status']=='REUSED_EXISTING_COMPLETED_CHANNEL'
    save_checkpoint(source,'channel_2_complete',identity,dict(density=np.arange(4.)),
        dict(channel=1,numerical_convergence_observed=True))
    with pytest.raises(ValueError,match='label'):
        publish_completed_channel(source,target,2,identity)
