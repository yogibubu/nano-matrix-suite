"""Independent checks of the unchanged, checkpointed initial thermal state."""
import numpy as np
import pytest
from matrix_trinity.thermal_tensor_source import weighted_thermal_packet_to_mps,initial_packet_thermal_mps,weighted_packet_source_strengths
from matrix_trinity.thermofield_lvc import _counts,_occupations


def fixture():
    weights=np.array([1,2,2,3],np.int64);budget=4
    words=_occupations(weights,budget,_counts(weights,budget));rng=np.random.default_rng(59)
    packet=rng.normal(size=len(words)*4);packet/=np.linalg.norm(packet)
    return weights,budget,words,packet,[6,4],[4,3]


def test_saved_weighted_packet_maps_to_the_identical_interleaved_tensor_vector():
    pytest.importorskip('quimb.tensor')
    w,b,words,packet,physical,auxiliary=fixture()
    cores,audit=weighted_thermal_packet_to_mps(packet,w,b,2,physical,auxiliary,absolute_error=1e-10,maximum_bytes=256*1024**2)
    state=initial_packet_thermal_mps(cores,2);expected=np.zeros((2,2,2,6,4,4,3))
    values=packet.reshape(len(words),2,2)
    for row,word in enumerate(words):expected[0,:,:,word[0],word[2],word[1],word[3]]=values[row]
    actual=state.to_dense().ravel();error=np.linalg.norm(actual-expected.ravel())
    assert error<=audit['coefficient_error_bound']+5e-14
    assert audit['coefficient_error_bound']<=1e-10
    assert np.linalg.norm(actual)==pytest.approx(1.,abs=1e-10)
    assert not audit['normalization_changed']
    with pytest.raises(ValueError,match='complete qualified initial packet'):
        weighted_thermal_packet_to_mps(packet,w,b,2,[2,4],auxiliary,absolute_error=1e-10,maximum_bytes=256*1024**2)


def test_weighted_optical_closure_counts_HT_outside_the_old_weighted_cone():
    pytest.importorskip('quimb.tensor')
    from matrix_trinity.thermal_tensor_response import thermal_product_fields
    from matrix_trinity.vibrational_dmrg import exact_product_sum_mpo
    w,b,words,packet,physical,auxiliary=fixture();rng=np.random.default_rng(615)
    f=np.array([700.,1300.]);h0=np.diag([0.,400.])
    initial=dict(frequencies_cm=f,linear_cm=np.array([20.,-10.]),dvr_hamiltonian_cm=h0,
        dvr_mixed_potential_cm=np.zeros((2,2,2)),dvr_mixed_momentum_imag_cm=np.zeros((2,2,2)))
    final=dict(potential_cm=np.tile(np.diag(f),(2,1,1)),kinetic_cm=np.tile(np.diag(f),(2,1,1)),
        linear_couplings_cm=np.zeros((2,2,2)),dvr_hamiltonian_cm=np.kron(np.diag([10000.,11000.]),np.eye(2))+np.kron(np.eye(2),h0),
        dvr_mixed_potential_cm=np.zeros((2,4,4)),dvr_mixed_momentum_imag_cm=np.zeros((2,4,4)))
    mu=rng.normal(size=(2,3,2,2));mu=mu+mu.swapaxes(2,3)
    optical=dict(dvr_dipoles_au=mu,sam_derivatives_au=rng.normal(size=(2,2,3)))
    expected=weighted_packet_source_strengths(packet,initial,optical,300.,w,b,maximum_states=10000,maximum_bytes=256*1024**2)
    cores,_=weighted_thermal_packet_to_mps(packet,w,b,2,physical,auxiliary,absolute_error=1e-12,maximum_bytes=256*1024**2)
    state=initial_packet_thermal_mps(cores,2);fields=thermal_product_fields(initial,final,optical,300.,physical,auxiliary)
    for axis,terms in enumerate(fields['optical']):
        operator,_=exact_product_sum_mpo(terms)
        actual=operator.apply(state).to_dense().reshape(2,-1)
        np.testing.assert_allclose(np.sum(abs(actual)**2,axis=1),expected[:,axis],atol=2e-10,rtol=2e-12)


def make_checkpoint_request(tmp_path):
    import json,hashlib
    from copy import deepcopy
    from matrix_trinity.correlated_thermal_workflow import assemble_correlated_operators
    from matrix_trinity.correlated_dvr_thermal import imaginary_time_action
    from matrix_trinity.thermal_checkpoint import checkpoint_identity,save_checkpoint
    from matrix_trinity.thermofield_lvc import KB_CM_K
    initial=dict(frequencies_cm=[1000.],linear_cm=[20.],dvr_hamiltonian_cm=[[0.,5.],[5.,500.]],
        dvr_mixed_potential_cm=[[[0.,3.],[3.,0.]]],dvr_mixed_momentum_imag_cm=[[[0.,1.],[-1.,0.]]])
    final=dict(potential_cm=[[[1200.]],[[1100.]]],kinetic_cm=[[[900.]],[[1000.]]],
        linear_couplings_cm=[[[400.,0.],[0.,-300.]]],
        dvr_hamiltonian_cm=np.kron(np.diag([10000.,11000.]),np.eye(2)).tolist(),
        dvr_mixed_potential_cm=np.zeros((1,4,4)).tolist(),dvr_mixed_momentum_imag_cm=np.zeros((1,4,4)).tolist())
    optical=dict(dvr_dipoles_au=np.array([[np.eye(2),np.zeros((2,2)),np.zeros((2,2))],
        [np.zeros((2,2)),.5*np.eye(2),np.zeros((2,2))]]).tolist(),sam_derivatives_au=[[[.03,.01,0.],[.02,.04,0.]]],representation='diabatic')
    control=dict(grid_cm=list(np.arange(4000.,14001.,20.)),sigma_cm=70.,weights=[1,1],budgets=[3,4],maximum_states=10000,
        maximum_bytes=256*1024**2,maximum_steps=2400,checkpoint_steps=8,relative_l1_tolerance=1e-5,
        basis_relative_l1_tolerance=.005,partition_relative_tolerance=.005,purification_steps=80,purification_check_steps=4,purification_tolerance=1e-10)
    parent=dict(schema='matrix.trinity.coupled_thermal_request.v6',pes_model='VH',temperature_K=300.,initial=initial,final=final,optical=optical,
        reference=dict(coordinate_basis_id='q',geometry_id='g',electronic_gauge_id='e',electronic_state_labels=['s1','s2'],
            electronic_origins_cm=[10000.,11000.],source_sha256={'fixture':'0'*64}),controls=control,
        motion_partition=dict(all_quantum_modes=[0,1],harmonic_bath_modes=[0],dvr_modes=[1]),
        qualifications={k:'PASS' for k in ('fit','kinetic','dvr_basis','dvr_domain','joint_transport','joint_electronic_phase','single_counted_partition')})
    parent_path=tmp_path/'parent.json';parent_path.write_text(json.dumps(parent,indent=2)+'\n')
    canonical=json.dumps(parent,sort_keys=True,separators=(',',':'),allow_nan=False)
    identity=hashlib.sha256(canonical.encode()).hexdigest();paths=[]
    for budget in (3,4):
        prep,_,h0,*_=assemble_correlated_operators(initial,final,optical,300.,[1,1],budget,
            dict(maximum_states=10000,maximum_bytes=256*1024**2))
        e,u=np.linalg.eigh(h0);prob=np.exp(-(e-e[0])/(KB_CM_K*300.));prob/=prob.sum()
        seed=np.zeros(prep.shape[0]);seed[:4]=((u*np.sqrt(prob))@u.T).ravel()
        packet,report=imaginary_time_action(prep,seed,1/(2*KB_CM_K*300.),maximum_steps=80,checkpoint_steps=4,
            relative_tolerance=1e-10,maximum_bytes=256*1024**2)
        operator_identity=hashlib.sha256((identity+f':{budget}').encode()).hexdigest()
        bound=checkpoint_identity(operator_identity,dict(shape=prep.shape,temperature_K=300.,purification_steps=80,
            purification_check_steps=4,purification_tolerance=1e-10),[seed])
        folder=tmp_path/f'budget_{budget}';save_checkpoint(folder,'initial_packet',bound,dict(packet=packet),report)
        paths.append(str(folder/'initial_packet'))
    request=deepcopy(parent);request['schema']='matrix.trinity.coupled_thermal_request.v10'
    request['initial_source']=dict(request_path=str(parent_path),request_sha256=hashlib.sha256(parent_path.read_bytes()).hexdigest(),
        lower_checkpoint=paths[0],upper_checkpoint=paths[1],lower_budget=3,upper_budget=4,cache_directory=str(tmp_path/'initial_cache'))
    request['tensor_basis']=dict(physical_sizes=[6],auxiliary_sizes=[6],operator_error_cm=1e-8,source_error=1e-12,
        action_vector_error_cm=1e-10,time_step_fs=.5,time_points=2049,block_fs=32.,maximum_local_steps=64,full_reorthogonalization=False)
    return request


def test_qualified_gibbs_checkpoint_is_identified_reused_and_not_recomputed(tmp_path,monkeypatch):
    pytest.importorskip('quimb.tensor')
    import matrix_trinity.thermal_tensor_source as owner
    request=make_checkpoint_request(tmp_path)
    state,audit,moments=owner.load_correlated_tensor_source(request,maximum_bytes=256*1024**2)
    assert audit['all_initial_DVR_bath_cross_terms_retained']
    assert audit['successive_purification_trace_distance']<.005
    assert audit['relative_partition_change']<.005
    assert float((state.H@state).real)==pytest.approx(audit['norm_squared'],abs=1e-11)
    def forbid(*args,**kwargs):raise AssertionError('qualified initial source was recomputed')
    monkeypatch.setattr(owner,'weighted_thermal_packet_to_mps',forbid)
    second,reused,again=owner.load_correlated_tensor_source(request,maximum_bytes=256*1024**2)
    np.testing.assert_array_equal(moments,again)
    np.testing.assert_array_equal(state.to_dense(),second.to_dense())
    request['temperature_K']=301.
    with pytest.raises(ValueError,match='Hamiltonian or temperature'):owner.load_correlated_tensor_source(request,maximum_bytes=256*1024**2)


@pytest.mark.parametrize('prepare_only',[False,True])
def test_keymaker_full_gibbs_tensor_route_retains_initial_cross_operators(tmp_path,prepare_only):
    pytest.importorskip('quimb.tensor')
    import json
    from matrix_gui.keymaker_cli import run
    request=make_checkpoint_request(tmp_path);path=tmp_path/'request.json';out=tmp_path/'result.json'
    request['tensor_basis']['prepare_initial_source_only']=prepare_only
    path.write_text(json.dumps(request))
    assert run(['--coupled-thermal-vibronic',str(path),'--coupled-thermal-output',str(out),
        '--coupled-thermal-checkpoints',str(tmp_path/'response')])==0
    result=json.loads(out.read_text());audit=result['initial_source_qualification']
    assert result['schema']=='matrix.trinity.coupled_thermal_result.v10'
    assert audit['all_initial_DVR_bath_cross_terms_retained']
    assert result['partition_ratio']==pytest.approx(audit['norm_squared'],abs=1e-12)
    assert result['status']==('CORRELATED_INITIAL_SOURCE_QUALIFIED' if prepare_only else 'TENSOR_BASIS_REFINEMENT_REQUIRED')
