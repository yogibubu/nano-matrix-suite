import numpy as np
import pytest
from matrix_trinity.vibrational_dmrg import TensorProductTerm,exact_product_sum_mpo
from matrix_trinity.tensor_projector_response import enrich_packet_basis,projector_splitting_step,_effective_pair,_effective_site,local_unitary_action
from matrix_trinity.vibronic_harmonic import PHASE_PER_CM_FS


def fixture(length=4):
    qtn=pytest.importorskip('quimb.tensor');rng=np.random.default_rng(98)
    x=np.array([[0.,1.],[1.,0.]]);z=np.diag([1.,-1.]);terms=[]
    for i in range(length):
        factors=[np.eye(2) for _ in range(length)];factors[i]=z
        terms.append(TensorProductTerm(400.+70*i,tuple(factors)))
    factors=[np.eye(2) for _ in range(length)];factors[0]=x;factors[-1]=x
    terms.append(TensorProductTerm(130.,tuple(factors)))
    operator,_=exact_product_sum_mpo(terms)
    vectors=[]
    for _ in range(length):
        v=rng.normal(size=2)+1j*rng.normal(size=2);vectors.append(v/np.linalg.norm(v))
    return operator,qtn.MPS_product_state(vectors)


def test_basis_enrichment_leaves_the_packet_identical():
    operator,state=fixture();image=operator.apply(state)
    before=state.to_dense().ravel();result=enrich_packet_basis(state,image,maximum_bytes=256*1024**2)
    np.testing.assert_allclose(result.to_dense().ravel(),before,atol=2e-14,rtol=2e-14)
    np.testing.assert_array_equal(state.to_dense().ravel(),before)
    assert result.max_bond()>=state.max_bond()


def test_inline_preanalysis_restores_optical_strength_and_carrier():
    from matrix_trinity.tensor_projector_response import projector_time_correlation
    operator,source=fixture(2);source=source*2.7
    h=operator.to_dense();v=source.to_dense().ravel();carrier=32000.
    _,audit=projector_time_correlation(operator,source,np.array([0.,.1,.2]),
        local_tolerance=1e-12,maximum_local_steps=64,truncation_error=1e-12,
        maximum_bytes=256*1024**2,energy_offset_cm=carrier)
    report=audit['records'][0]['trial_subspace_enrichment']['spectral_preanalysis']
    image=(h+carrier*np.eye(len(h)))@v
    assert report['moments']['moment0']==pytest.approx(np.vdot(v,v).real)
    assert report['moments']['moment1']==pytest.approx(np.vdot(v,image).real)
    assert report['moments']['moment2']==pytest.approx(np.vdot(image,image).real)
    assert 'spectral_preanalysis' not in audit['records'][1]['trial_subspace_enrichment']


def test_sparse_environments_and_site_actions_keep_complex_and_tiny_entries():
    from matrix_trinity.tensor_projector_response import _left_environment,_right_environment,_environment_operator
    rng=np.random.default_rng(907)
    core=rng.normal(size=(3,4,2))+1j*rng.normal(size=(3,4,2))
    w=rng.normal(size=(5,6,4,4))+1j*rng.normal(size=(5,6,4,4))
    w[rng.random(w.shape)<.8]=0.;w[0,0,0,0]=1e-25
    packed=_environment_operator(w)
    assert packed.nnz==np.count_nonzero(w)
    left=rng.normal(size=(3,5,3))+1j*rng.normal(size=(3,5,3))
    right=rng.normal(size=(2,6,2))+1j*rng.normal(size=(2,6,2))
    expected=np.einsum('awb,apc,wxpq,bqd->cxd',left,core.conj(),w,core,optimize=True)
    np.testing.assert_allclose(_left_environment(left,core,w,packed),expected,atol=2e-12,rtol=2e-14)
    expected=np.einsum('apc,wxpq,bqd,cxd->awb',core.conj(),w,core,right,optimize=True)
    np.testing.assert_allclose(_right_environment(right,core,w,packed),expected,atol=2e-12,rtol=2e-14)
    x=rng.normal(size=core.shape)+1j*rng.normal(size=core.shape)
    expected=np.einsum('awb,wxpd,cxk,bdk->apc',left,w,right,x,optimize=True)
    np.testing.assert_allclose((_effective_site(left,w,right,core.shape,packed)@x.ravel()).reshape(core.shape),
        expected,atol=2e-12,rtol=2e-14)


def test_sparse_two_site_action_matches_independent_full_contraction():
    pytest.importorskip('quimb.tensor');rng=np.random.default_rng(539)
    left=rng.normal(size=(2,5,2));right=rng.normal(size=(3,6,3))
    first=rng.normal(size=(5,7,4,4));second=rng.normal(size=(7,6,2,2))
    first[rng.random(first.shape)<.95]=0.;second[rng.random(second.shape)<.95]=0.
    first[0,0,0,0]=1e-25
    vector=rng.normal(size=(2,4,2,3))+1j*rng.normal(size=(2,4,2,3))
    expected=np.einsum('awb,wvpd,vzqe,czk,bdek->apqc',left,first,second,right,vector,optimize=True)
    operator=_effective_pair(left,first,second,right,vector.shape,256*1024**2)
    assert operator.sati_contraction=='exact_sparse_MPO'
    np.testing.assert_allclose((operator@vector.ravel()).reshape(vector.shape),expected,atol=2e-12,rtol=2e-14)


@pytest.mark.parametrize('one_site',[False,True])
def test_two_site_projector_step_is_exact_and_reversible(one_site):
    from matrix_trinity.tensor_projector_response import one_site_projector_step
    step=one_site_projector_step if one_site else projector_splitting_step
    operator,state=fixture(2);h=operator.to_dense();e,u=np.linalg.eigh(h);v=state.to_dense().ravel()
    expected=u@(np.exp(-1j*e*PHASE_PER_CM_FS*1.3)*(u.T.conj()@v))
    options=dict(local_tolerance=1e-12,maximum_local_steps=64,truncation_error=1e-12,maximum_bytes=256*1024**2)
    result,audit=step(operator,state,1.3,**options)
    np.testing.assert_allclose(result.to_dense().ravel(),expected,atol=2e-12,rtol=2e-12)
    back,_=step(operator,result,-1.3,**options)
    np.testing.assert_allclose(back.to_dense().ravel(),v,atol=3e-12,rtol=3e-12)
    assert not audit['propagated_packet_renormalized']


def test_certified_trial_operator_never_replaces_the_physical_time_generator():
    operator,state=fixture(2);trial=operator*0.999
    error=float(np.linalg.norm(operator.to_dense()-trial.to_dense(),2))
    h=operator.to_dense();e,u=np.linalg.eigh(h);v=state.to_dense().ravel()
    expected=u@(np.exp(-1j*e*PHASE_PER_CM_FS*1.3)*(u.T.conj()@v))
    result,audit=projector_splitting_step(operator,state,1.3,
        local_tolerance=1e-12,maximum_local_steps=64,truncation_error=1e-12,
        maximum_bytes=256*1024**2,basis_enrichment_error_cm=error+1e-8,
        enrichment_operator=trial,enrichment_operator_error_cm=error)
    np.testing.assert_allclose(result.to_dense().ravel(),expected,atol=2e-12,rtol=2e-12)
    report=audit['trial_subspace_enrichment']
    assert report['original_operator_used_for_local_exponentials']
    assert report['total_direction_error_bound_cm']<=error+1e-8
    with pytest.raises(ValueError,match='remaining trial'):
        projector_splitting_step(operator,state,.1,local_tolerance=1e-12,
            maximum_local_steps=64,truncation_error=1e-12,maximum_bytes=256*1024**2,
            basis_enrichment_error_cm=error,enrichment_operator=trial,enrichment_operator_error_cm=error)


@pytest.mark.parametrize('one_site',[False,True])
def test_long_range_projector_propagation_matches_dense_with_empty_initial_bonds(one_site):
    from matrix_trinity.tensor_projector_response import one_site_projector_step
    step=one_site_projector_step if one_site else projector_splitting_step
    operator,state=fixture(4);h=operator.to_dense();e,u=np.linalg.eigh(h);v=state.to_dense().ravel()
    options=dict(local_tolerance=1e-12,maximum_local_steps=64,truncation_error=1e-12,maximum_bytes=256*1024**2)
    errors=[]
    for steps in (4,8):
        current=state.copy()
        for _ in range(steps):current,audit=step(operator,current,2./steps,**options)
        exact=u@(np.exp(-1j*e*PHASE_PER_CM_FS*2.)*(u.T.conj()@v))
        error=np.linalg.norm(current.to_dense().ravel()-exact);errors.append(error)
        assert abs(audit['norm_after']-1)<1e-10
    assert errors[-1]<1e-8
    assert errors[-1]<=errors[0]+1e-12


def test_local_correlation_checkpoint_reuses_completed_steps(tmp_path):
    from matrix_trinity.tensor_projector_response import projector_time_correlation
    operator,source=fixture(2);times=np.arange(4)*.2
    options=dict(local_tolerance=1e-12,maximum_local_steps=64,truncation_error=1e-12,
        maximum_bytes=256*1024**2,checkpoint_directory=tmp_path,operator_sha256=__import__('hashlib').sha256(operator.to_dense().tobytes()).hexdigest())
    result,audit=projector_time_correlation(operator,source,times,**options)
    status=[];again,reused=projector_time_correlation(operator,source,times,status_callback=status.append,**options)
    np.testing.assert_array_equal(result,again)
    assert status[0]['status']=='REUSED_PROJECTOR_PACKET'
    assert len(status)==1
    assert audit['relative_packet_norm_drift']<1e-12
    assert audit['full_H_packet_actions']==3
    e,u=np.linalg.eigh(operator.to_dense());v=source.to_dense().ravel()
    exact=np.array([np.vdot(v,u@(np.exp(-1j*e*PHASE_PER_CM_FS*t)*(u.T.conj()@v))) for t in times])
    np.testing.assert_allclose(result,exact,atol=2e-12,rtol=2e-12)


@pytest.mark.parametrize('enrichment_error',[None,1e-10])
@pytest.mark.parametrize('packet_error',[1e-12,2.5e-11])
@pytest.mark.parametrize('one_site',[False,True])
def test_coupled_ht_dvr_response_against_the_original_dense_hamiltonian(enrichment_error,packet_error,one_site):
    qtn=pytest.importorskip('quimb.tensor')
    from test_state_displaced_oscillators import _fields
    from matrix_trinity.thermal_tensor_response import thermal_product_fields,product_thermal_seed,quadratic_product_mpo
    from test_thermal_tensor_response import dense
    from matrix_trinity.tensor_projector_response import projector_time_correlation
    initial,final,optical=_fields(forces=(900.,-500.))
    initial['dvr_hamiltonian_cm']=np.array([[0.,7.],[7.,450.]])
    initial['dvr_mixed_potential_cm']=np.zeros((1,2,2))
    initial['dvr_mixed_momentum_imag_cm']=np.zeros((1,2,2))
    h=np.kron(np.diag([10000.,11000.]),np.eye(2))+np.kron(np.eye(2),initial['dvr_hamiltonian_cm'])
    h[0,3]=h[3,0]=350.;final['dvr_hamiltonian_cm']=h
    rng=np.random.default_rng(42);q=rng.normal(size=(4,4));p=rng.normal(size=(4,4))
    final['dvr_mixed_potential_cm']=(q+q.T)[None]*80.
    final['dvr_mixed_momentum_imag_cm']=(p-p.T)[None]*35.
    optical['dvr_dipoles_au']=np.array([[np.eye(2),np.zeros((2,2)),np.zeros((2,2))],
        [np.zeros((2,2)),.4*np.eye(2),np.zeros((2,2))]])
    fields=thermal_product_fields(initial,final,optical,300.,[3],[3]);exact_h=dense(fields['response'])
    operator,_=quadratic_product_mpo(fields,operator_error_tolerance=1e-8,maximum_workspace_bytes=256*1024**2)
    seed=product_thermal_seed(fields);v=dense(fields['optical'][0])@seed.to_dense().ravel()
    source=qtn.MatrixProductState.from_dense(v,dims=fields['dimensions'],cutoff=0.)
    e,u=np.linalg.eigh(exact_h);times=np.arange(9)*.125
    result,audit=projector_time_correlation(operator,source,times,local_tolerance=1e-12,
        maximum_local_steps=64,truncation_error=packet_error,maximum_bytes=256*1024**2,
        enrichment_first_order_packet_error=enrichment_error,status_callback=lambda record:None,one_site=one_site)
    exact=np.array([np.vdot(v,u@(np.exp(-1j*e*PHASE_PER_CM_FS*t)*(u.T.conj()@v))) for t in times])
    np.testing.assert_allclose(result,exact,atol=2e-8,rtol=2e-8)
    assert audit['relative_packet_norm_drift']<1e-10


def test_trial_recompression_spends_only_unused_direction_error_and_preserves_packet(monkeypatch):
    qtn=pytest.importorskip('quimb.tensor')
    import matrix_trinity.tensor_projector_response as owner
    values=np.r_[1.,.01,np.full(6,1e-11)]
    image=qtn.MatrixProductState.from_dense(np.diag(values).ravel(),dims=(8,8),cutoff=0.)
    monkeypatch.setattr(owner,'_tensor_apply',lambda *args:(image,dict(discarded_vector_norm_bound=1e-8)))
    # Use a rank-one packet so image-only suffix directions can be counted
    # independently, and inspect its exact protected component after QR.
    unit=np.eye(8)[0]
    source=qtn.MatrixProductState([unit[:,None],unit[None,:]],shape='lpr')
    enriched,audit=owner._projector_trial_state(None,source,maximum_bytes=16*1024**2,
        enrich=True,action_vector_error_cm=1e-7)
    np.testing.assert_allclose(enriched.to_dense(),source.to_dense(),atol=2e-15)
    assert audit['global_trial_recompression']['maximum_bond']==2
    assert audit['discarded_vector_norm_bound']<=1e-7
    assert audit['total_direction_error_bound_cm']<=1e-7
    assert enriched.max_bond()<=3
    right=owner._cores(enriched)[1][:,:,0]
    matrix=np.diag(values)
    residual=np.linalg.norm(matrix-(matrix@right.conj().T)@right)
    assert residual<=1e-7
