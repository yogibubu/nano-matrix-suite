"""Independent product-space checks of the SATI tensor thermal fields."""
import numpy as np
import pytest
from test_state_displaced_oscillators import _fields
from matrix_trinity.thermal_tensor_response import thermal_product_fields,product_thermal_seed,oscillator_factors
from matrix_trinity.vibrational_dmrg import compressed_product_sum_mpo,exact_product_sum_mpo,TensorProductTerm


def dense(terms):
    from functools import reduce
    return sum(t.coefficient*reduce(np.kron,t.factors) for t in terms)


def test_tensor_vg_fields_recover_physical_thermal_matrix_and_exact_ht_source():
    pytest.importorskip('quimb.tensor')
    from matrix_trinity.quadratic_thermofield import quadratic_thermofield_parameters
    initial,final,optical=_fields(forces=(900.,-500.))
    n=7;fields=thermal_product_fields(initial,final,optical,300.,[n],[n]);H=dense(fields['response'])
    f=np.array(initial['frequencies_cm']);g0=np.array(initial['linear_cm']);g=np.array(final['linear_couplings_cm'])
    ft,e,gt,q,p,nb=quadratic_thermofield_parameters(f,final['dvr_hamiltonian_cm'],g,
        final['potential_cm'],final['kinetic_cm'],g0,300.)
    x,r,x2,p2,num=oscillator_factors(n);I=np.eye(n)
    Q=[np.kron(x,I),np.kron(I,x)];R=[np.kron(r,I),np.kron(I,r)]
    Q2=[np.kron(x2,I),np.kron(I,x2)];P2=[np.kron(p2,I),np.kron(I,p2)]
    free=np.kron(num,I)*ft[0]+np.kron(I,num)*ft[1]
    expected=np.zeros_like(H)
    for s in range(2):
        for t in range(2):
            block=e[s,t]*np.eye(n*n)+sum(gt[k,s,t]*Q[k] for k in range(2))
            if s==t:
                block+=free+sum(.5*q[s,k,k]*Q2[k]+.5*p[s,k,k]*P2[k] for k in range(2))
                block+=q[s,0,1]*Q[0]@Q[1]-p[s,0,1]*R[0]@R[1]
            expected[s*n*n:(s+1)*n*n,t*n*n:(t+1)*n*n]=block
    np.testing.assert_allclose(H,expected,atol=2e-12,rtol=1e-14)
    np.testing.assert_allclose(H,H.T,atol=1e-12)
    seed=product_thermal_seed(fields).to_dense().ravel()
    assert np.linalg.norm(seed)==pytest.approx(1.,abs=1e-14)
    sources=np.column_stack([dense(t)@seed if t else np.zeros(len(seed)) for t in fields['optical']])
    mu=optical['dvr_dipoles_au'].reshape(2,3)-np.einsum('kea,k->ea',optical['sam_derivatives_au'],g0/f)
    expected_norm=np.sum(mu*mu)+np.einsum('kea,kea,k->',optical['sam_derivatives_au'],optical['sam_derivatives_au'],nb+.5)
    assert np.sum(sources*sources).real==pytest.approx(expected_norm,abs=1e-14)
    # Boundary diagonal verifies projection before truncation explicitly.
    assert x2[-1,-1]-(x@x)[-1,-1]==pytest.approx(n/2)


def test_spectral_suffix_operator_certificate_bounds_dense_error():
    pytest.importorskip('quimb.tensor')
    rng=np.random.default_rng(413);terms=[]
    for _ in range(12):
        factors=[]
        for n in (2,3,2,2):
            a=rng.normal(size=(n,n));factors.append(a+a.T)
        terms.append(TensorProductTerm(rng.normal(),tuple(factors)))
    operator,report=compressed_product_sum_mpo(terms,operator_error_tolerance=1e-7,suffix_norm='spectral')
    error=np.linalg.norm(operator.to_dense()-dense(terms),2)
    assert report['qualified']
    assert error<=report['operator_error_bound']+5e-13
    assert report['suffix_norm']=='spectral'


def test_full_DVR_tensor_fields_match_the_existing_correlated_operator():
    pytest.importorskip('quimb.tensor')
    from matrix_trinity.correlated_thermal_workflow import assemble_correlated_operators
    from matrix_trinity.thermofield_lvc import _counts,_occupations
    initial,final,optical=_fields();n=4
    initial['dvr_hamiltonian_cm']=np.array([[0.,7.],[7.,450.]])
    initial['dvr_mixed_potential_cm']=np.array([[[0.,20.],[20.,0.]]])
    initial['dvr_mixed_momentum_imag_cm']=np.array([[[0.,5.],[-5.,0.]]])
    hf=np.kron(np.diag([10000.,11000.]),np.eye(2))+np.kron(np.eye(2),initial['dvr_hamiltonian_cm'])
    hf[0,3]=hf[3,0]=30.;final['dvr_hamiltonian_cm']=hf
    rng=np.random.default_rng(72);q=rng.normal(size=(4,4));p=rng.normal(size=(4,4))
    final['dvr_mixed_potential_cm']=(q+q.T)[None]
    final['dvr_mixed_momentum_imag_cm']=(p-p.T)[None]
    optical['dvr_dipoles_au']=np.array([[np.eye(2),np.zeros((2,2)),np.zeros((2,2))],
        [np.zeros((2,2)),.4*np.eye(2),np.zeros((2,2))]])
    limits=dict(maximum_states=20000,maximum_bytes=256*1024**2)
    prep,reference,*_=assemble_correlated_operators(initial,final,optical,300.,[1,1],2*(n-1),limits,allow_local_unstable_final=True)
    fields=thermal_product_fields(initial,final,optical,300.,[n],[n]);actual=dense(fields['response'])
    words=_occupations(np.ones(2,np.int64),2*(n-1),_counts(np.ones(2,np.int64),2*(n-1)))
    lookup={tuple(row):j for j,row in enumerate(words)}
    selected=np.array([s*len(words)*4+lookup[b,a]*4+i*2+j
        for s in range(2) for i in range(2) for j in range(2) for b in range(n) for a in range(n)])
    eye=np.eye(reference.shape[0]);expected=(reference@eye[:,selected])[selected]
    np.testing.assert_allclose(actual,expected,atol=5e-12,rtol=2e-14)
    selected0=selected[:4*n*n];initial_expected=(prep@np.eye(prep.shape[0])[:,selected0])[selected0]
    actual_prep=dense(fields['preparation'])[:4*n*n,:4*n*n]
    np.testing.assert_allclose(actual_prep,initial_expected,atol=5e-12,rtol=2e-14)


def test_tensor_rounding_has_an_independent_vector_error_bound_without_rescaling():
    qtn=pytest.importorskip('quimb.tensor')
    from matrix_trinity.thermal_tensor_response import round_thermal_tensor
    rng=np.random.default_rng(815);psi=np.kron(np.arange(1.,7.),np.arange(1.,5.))
    psi=psi/np.linalg.norm(psi)+1e-8*rng.normal(size=len(psi))
    state=qtn.MatrixProductState.from_dense(psi,dims=(2,3,2,2),cutoff=0.)
    result,audit=round_thermal_tensor(state,1e-7,256*1024**2)
    difference=np.linalg.norm(result.to_dense().ravel()-psi)
    assert difference<=audit['discarded_vector_norm_bound']+5e-15
    assert audit['discarded_vector_norm_bound']<=1e-7
    assert not audit['norm_renormalized']


def test_compressed_tensor_spectral_measure_matches_dense_diagonalization():
    pytest.importorskip('quimb.tensor')
    from matrix_trinity.thermal_tensor_response import tensor_lanczos_profile,_tensor_apply
    initial,final,optical=_fields(forces=(900.,-500.));fields=thermal_product_fields(initial,final,optical,300.,[4],[4])
    H=dense(fields['response']);e,u=np.linalg.eigh(H);seed=product_thermal_seed(fields)
    operator,certificate=compressed_product_sum_mpo(fields['response'],operator_error_tolerance=1e-9,suffix_norm='spectral')
    assert certificate['qualified'];sources=[];expected=np.zeros(501);grid=np.linspace(4000.,14000.,501)
    for terms in fields['optical']:
        if not terms:sources.append(None);continue
        mu,cert=compressed_product_sum_mpo(terms,operator_error_tolerance=1e-12,suffix_norm='spectral')
        assert cert['qualified']
        packet,_=_tensor_apply(mu,seed,1e-12,256*1024**2);sources.append(packet)
        strength=abs(u.T.conj()@dense(terms)@seed.to_dense().ravel())**2
        expected+=np.exp(-.5*((grid[:,None]-e)/70.)**2)@strength/(np.sqrt(2*np.pi)*70.)
    actual,audit=tensor_lanczos_profile(operator,sources,grid,sigma_cm=70.,maximum_steps=200,
        checkpoint_steps=8,relative_l1_tolerance=1e-10,vector_error_tolerance=1e-11,maximum_bytes=256*1024**2)
    assert np.trapezoid(abs(actual-expected),grid)<2e-9
    assert audit[0]['checks'][-1]['relative_l1_change']<1e-10


@pytest.mark.parametrize('reorthogonalize',[False,True])
def test_short_tensor_time_response_and_restart_match_exact_dense_propagation(tmp_path,monkeypatch,reorthogonalize):
    pytest.importorskip('quimb.tensor')
    import matrix_trinity.thermal_tensor_response as owner
    from matrix_trinity.vibronic_harmonic import PHASE_PER_CM_FS
    initial,final,optical=_fields(forces=(900.,-500.));fields=thermal_product_fields(initial,final,optical,300.,[4],[4])
    operator,cert=compressed_product_sum_mpo(fields['response'],operator_error_tolerance=1e-9,suffix_norm='spectral')
    mu,mc=compressed_product_sum_mpo(fields['optical'][0],operator_error_tolerance=1e-12,suffix_norm='spectral')
    assert cert['qualified'] and mc['qualified']
    seed=product_thermal_seed(fields);source,_=owner._tensor_apply(mu,seed,1e-12,256*1024**2)
    times=np.arange(0.,1024.01,.5);carrier=10500.
    options=dict(block_fs=32.,maximum_actions=2400,maximum_local_steps=48,action_tolerance=1e-10,
        vector_error_tolerance=1e-10,maximum_bytes=256*1024**2,carrier_cm=carrier,
        checkpoint_directory=tmp_path,operator_sha256='0'*64,reorthogonalize=reorthogonalize)
    actual,audit=owner.tensor_time_correlation(operator,source,times,**options)
    h=dense(fields['response']);e,u=np.linalg.eigh(h);v=source.to_dense().ravel();strength=abs(u.T.conj()@v)**2
    expected=strength@np.exp(-1j*(e[:,None]-carrier)*PHASE_PER_CM_FS*times)
    np.testing.assert_allclose(actual,expected,atol=2e-8,rtol=2e-8)
    assert audit['relative_packet_norm_drift']<1e-8
    grid=np.linspace(4000.,14000.,501)
    profile,report=owner.tensor_correlation_profile(times,actual,grid,sigma_cm=70.,carrier_cm=carrier)
    exact=np.exp(-.5*((grid[:,None]-e)/70.)**2)@strength/(np.sqrt(2*np.pi)*70.)
    assert np.trapezoid(abs(profile-exact),grid)<5e-8
    def forbid(*args,**kwargs):raise AssertionError('completed tensor propagation restarted')
    monkeypatch.setattr(owner,'_tensor_apply',forbid)
    reused,_=owner.tensor_time_correlation(operator,source,times,**options)
    np.testing.assert_array_equal(reused,actual)


@pytest.mark.parametrize('split',[False,True])
@pytest.mark.parametrize('version',['v9','v11','v12','v14'])
def test_keymaker_tensor_route_retains_the_vertical_reference_and_source(tmp_path,split,version):
    pytest.importorskip('quimb.tensor')
    import json
    from matrix_gui.keymaker_cli import run
    r=dict(schema='matrix.trinity.coupled_thermal_request.v9',pes_model='VG',temperature_K=300.,
        final_curvature_policy='retain_in_local_response',
        reference=dict(coordinate_basis_id='q',geometry_id='g',electronic_gauge_id='e',
            electronic_state_labels=['s1','s2'],source_sha256={'fixture':'0'*64},electronic_origins_cm=[25000.,26000.]),
        initial=dict(frequencies_cm=[],linear_cm=[],dvr_hamiltonian_cm=[[0.]],dvr_mixed_potential_cm=[],dvr_mixed_momentum_imag_cm=[]),
        final=dict(potential_cm=[[],[]],kinetic_cm=[[],[]],linear_couplings_cm=[],
            dvr_hamiltonian_cm=[[25000.,70.],[70.,26000.]],dvr_mixed_potential_cm=[],dvr_mixed_momentum_imag_cm=[]),
        optical=dict(dvr_dipoles_au=[[[[1.]],[[0.]],[[0.]]],[[[0.]],[[.5]],[[0.]]]],sam_derivatives_au=[],representation='diabatic'),
        motion_partition=dict(all_quantum_modes=[],harmonic_bath_modes=[],dvr_modes=[]),
        qualifications={k:'PASS' for k in ['fit','kinetic','dvr_basis','dvr_domain','joint_transport','joint_electronic_phase','single_counted_partition']},
        controls=dict(grid_cm=list(np.arange(24000.,27501.,10.)),sigma_cm=50.,maximum_states=10000,maximum_bytes=10**8,
            maximum_steps=2400,purification_tolerance=1e-10,relative_l1_tolerance=1e-5),
        tensor_basis=dict(physical_sizes=[],auxiliary_sizes=[],operator_error_cm=1e-8,source_error=1e-12,
            action_vector_error_cm=1e-10,time_step_fs=.125,time_points=8193,block_fs=32.,maximum_local_steps=64,
            full_reorthogonalization=False))
    r['schema']='matrix.trinity.coupled_thermal_request.'+version
    if version in ('v11','v12','v14'):
        r['tensor_basis']['time_step_fs']=1.
        r['tensor_basis']['time_points']=1025
    r['qualifications'].update({k:'NOT_APPLICABLE' for k in ('fit','dvr_basis','dvr_domain')})
    if split:
        r['final']['dvr_hamiltonian_cm']=[[25000.,0.],[0.,26000.]]
        r['tensor_basis']['split_uncoupled_electronic_blocks']=True
        r['tensor_basis']['electronic_block_workers']=2
    inp=tmp_path/'request.json';out=tmp_path/'result.json';inp.write_text(json.dumps(r))
    assert run(['--coupled-thermal-vibronic',str(inp),'--coupled-thermal-output',str(out),
        '--coupled-thermal-checkpoints',str(tmp_path/'cache')])==0
    result=json.loads(out.read_text());assert result['reference']==r['reference']
    assert result['status']=='TENSOR_BASIS_REFINEMENT_REQUIRED'
    assert len(result['checks'])==2
    if version=='v14':
        blocks=result.get('electronic_block_results',[result])
        assert all(block['time_packet_truncation_error']==r['tensor_basis']['source_error'] for block in blocks)
    assert sum(c['source_strength'] for c in result['checks'])==pytest.approx(1.25,abs=1e-12)
    grid=np.array(result['wavenumbers_cm']);h=np.array(r['final']['dvr_hamiltonian_cm']);e,u=np.linalg.eigh(h)
    strengths=u[0]**2+.25*u[1]**2
    exact=np.exp(-.5*((grid[:,None]-e)/50.)**2)@strengths/(np.sqrt(2*np.pi)*50.)
    assert np.trapezoid(abs(np.array(result['density_au2_per_cm'])-exact),grid)/1.25<1e-5


def test_exact_product_factorization_dense_and_checkpoint(tmp_path):
    pytest.importorskip('quimb.tensor')
    from matrix_trinity.vibrational_dmrg import exact_product_sum_mpo
    rng=np.random.default_rng(42);terms=[]
    for _ in range(24):
        terms.append(TensorProductTerm(rng.normal(),tuple(rng.normal(size=(n,n)) for n in (2,3,2,2))))
    terms.append(TensorProductTerm(1e-14,tuple(np.eye(n) for n in (2,3,2,2))))
    path=tmp_path/'operator.pkl'
    operator,report=exact_product_sum_mpo(terms,checkpoint=path)
    np.testing.assert_allclose(operator.to_dense(),dense(terms),atol=2e-13,rtol=2e-13)
    assert report['operator_truncation_error_bound']==0
    assert not report['coefficient_pruning_used']
    reused,again=exact_product_sum_mpo(terms,checkpoint=path)
    np.testing.assert_array_equal(reused.to_dense(),operator.to_dense())
    assert report==again


def test_exact_long_identity_strings_retain_independent_product_expectations():
    qtn=pytest.importorskip('quimb.tensor')
    from matrix_trinity.vibrational_dmrg import exact_product_sum_mpo
    rng=np.random.default_rng(73);dims=[3]*60;terms=[];states=[]
    for k in range(60):
        vector=rng.normal(size=3);states.append(vector/np.linalg.norm(vector))
        factors=[np.eye(3) for _ in dims];a=rng.normal(size=(3,3));factors[k]=a+a.T
        terms.append(TensorProductTerm(float(k+1),tuple(factors)))
    operator,report=exact_product_sum_mpo(terms)
    state=qtn.MPS_product_state(states)
    expected=sum(t.coefficient*np.prod([v@a@v for v,a in zip(states,t.factors)]) for t in terms)
    assert complex(state.H@operator.apply(state)).real==pytest.approx(expected,abs=1e-10)
    assert report['maximum_bond']<=2


@pytest.mark.parametrize('seed',[9,31,104])
def test_multicut_tensor_rounding_bounds_the_actual_global_error(seed):
    qtn=pytest.importorskip('quimb.tensor')
    from matrix_trinity.thermal_tensor_response import round_thermal_tensor
    rng=np.random.default_rng(seed);dims=(3,3,3,3,3)
    vector=rng.normal(size=np.prod(dims))+1j*rng.normal(size=np.prod(dims))
    vector/=np.linalg.norm(vector)
    state=qtn.MatrixProductState.from_dense(vector,dims=dims,cutoff=0.)
    result,record=round_thermal_tensor(state,.40,256*1024**2)
    actual=np.linalg.norm(result.to_dense().ravel()-vector)
    assert 0<actual<=record['discarded_vector_norm_bound']+5e-14
    assert record['discarded_vector_norm_bound']<=.40
    assert not record['norm_renormalized']



@pytest.mark.parametrize('block_limit',[1,256*1024**2])
def test_streamed_product_action_matches_dense_without_product_state_allocation(block_limit):
    pytest.importorskip('quimb.tensor')
    from matrix_trinity.thermal_tensor_response import _tensor_apply_streamed
    from matrix_trinity.vibrational_dmrg import exact_product_sum_mpo
    initial,final,optical=_fields(forces=(900.,-500.))
    fields=thermal_product_fields(initial,final,optical,300.,[5],[4])
    operator,report=exact_product_sum_mpo(fields['response'])
    seed=product_thermal_seed(fields)
    mu,_=exact_product_sum_mpo(fields['optical'][0])
    source=mu.apply(seed)
    result,audit=_tensor_apply_streamed(operator,source,1e-9,256*1024**2,block_limit_bytes=block_limit)
    expected=dense(fields['response'])@source.to_dense().ravel()
    error=np.linalg.norm(result.to_dense().ravel()-expected)
    assert error<=audit['discarded_vector_norm_bound']+5e-11
    assert audit['discarded_vector_norm_bound']<=1e-9
    assert not audit['norm_renormalized']



def test_exact_electronic_sector_reduction_retains_all_operators_and_rejects_mixing():
    from matrix_trinity.thermal_tensor_response import uncoupled_tensor_requests
    initial,final,optical=_fields(forces=(900.,-500.))
    request=dict(initial=initial,final=final,optical=optical,tensor_basis={},
        reference=dict(electronic_origins_cm=[10000.,11000.],electronic_state_labels=['s1','s2']))
    final['dvr_hamiltonian_cm']=np.diag([10000.,11000.])
    final['linear_couplings_cm'][:,0,1]=0.;final['linear_couplings_cm'][:,1,0]=0.
    blocks=uncoupled_tensor_requests(request)
    assert len(blocks)==2
    for k,b in enumerate(blocks):
        whole=thermal_product_fields(initial,final,optical,300.,[4],[4])
        part=thermal_product_fields(b['initial'],b['final'],b['optical'],300.,[4],[4])
        np.testing.assert_allclose(dense(part['response']),dense(whole['response'])[k*16:(k+1)*16,k*16:(k+1)*16],atol=2e-12)
    final['dvr_hamiltonian_cm'][0,1]=1e-14
    with pytest.raises(ValueError,match='exactly zero'):uncoupled_tensor_requests(request)



def test_filtered_tail_bound_controls_spectral_error_without_a_long_time_packet():
    pytest.importorskip('quimb.tensor')
    import matrix_trinity.thermal_tensor_response as owner
    initial,final,optical=_fields(forces=(900.,-500.))
    fields=thermal_product_fields(initial,final,optical,300.,[3],[3])
    operator,_=exact_product_sum_mpo(fields['response'])
    mu,_=exact_product_sum_mpo(fields['optical'][0])
    seed=product_thermal_seed(fields);source=mu.apply(seed)
    times=np.arange(0.,1024.01,.5);grid=np.linspace(4000.,14000.,501)
    correlation,audit=owner.tensor_time_correlation(operator,source,times,block_fs=32.,maximum_actions=2400,
        maximum_local_steps=48,action_tolerance=1e-10,vector_error_tolerance=1e-10,maximum_bytes=256*1024**2,
        carrier_cm=10500.,reorthogonalize=False,spectral_window_cm=10000.,sigma_cm=70.,filtered_tail_relative_L1=1e-7)
    e,u=np.linalg.eigh(dense(fields['response']));strength=abs(u.T@source.to_dense().ravel())**2
    exact=np.exp(-.5*((grid[:,None]-e)/70.)**2)@strength/(np.sqrt(2*np.pi)*70.)
    profile,_=owner.tensor_correlation_profile(times,correlation,grid,sigma_cm=70.,carrier_cm=10500.)
    error=np.trapezoid(abs(profile-exact),grid)/strength.sum()
    assert audit['zero_padding_after_certified_tail']
    assert audit['propagated_time_fs']<1024.
    assert audit['Gaussian_filtered_tail_relative_L1_bound']<=1e-7
    assert error<audit['Gaussian_filtered_tail_relative_L1_bound']+5e-8



def test_quadratic_matrix_compression_bounds_dense_error_and_retains_exterior_products():
    pytest.importorskip('quimb.tensor')
    from matrix_trinity.thermal_tensor_response import quadratic_product_mpo
    initial,final,optical=_fields(forces=(900.,-500.))
    fields=thermal_product_fields(initial,final,optical,300.,[5],[4])
    operator,certificate=quadratic_product_mpo(fields,operator_error_tolerance=1e-8,maximum_workspace_bytes=256*1024**2)
    assert certificate['qualified']
    error=np.linalg.norm(operator.to_dense()-dense(fields['response']),2)
    assert error<=certificate['operator_error_bound']+5e-11
    assert certificate['operator_products_projected_before_truncation']
    assert not certificate['coefficient_pruning_used']
    f=np.array(initial['frequencies_cm'])
    final['potential_cm']=np.tile(np.diag(f),(2,1,1))+1e-12
    final['kinetic_cm']=np.tile(np.diag(f),(2,1,1))-1e-12
    fields=thermal_product_fields(initial,final,optical,300.,[5],[4])
    operator,certificate=quadratic_product_mpo(fields,operator_error_tolerance=1e-8,maximum_workspace_bytes=256*1024**2)
    error=np.linalg.norm(operator.to_dense()-dense(fields['response']),2)
    assert certificate['qualified']
    assert all(c['retained_collective_squares']==0 for c in certificate['quadratic_blocks'])
    assert error<=certificate['operator_error_bound']+5e-11


def test_shared_correlation_qualification_matches_independent_gaussian_lines():
    from matrix_trinity.thermal_tensor_response import qualify_thermal_correlation_profile
    from matrix_trinity.vibronic_harmonic import PHASE_PER_CM_FS
    times=np.arange(1281,dtype=float);carrier=40000.;line=np.array([39000.,41500.]);strength=np.array([.3,.7]);grid=np.arange(38000.,43001.,5.)
    correlation=np.exp(-1j*PHASE_PER_CM_FS*times[:,None]*(line-carrier))@strength
    density,audit=qualify_thermal_correlation_profile(times,correlation,grid,sigma_cm=50.,carrier_cm=carrier)
    exact=np.exp(-.5*((grid[:,None]-line)/50.)**2)@strength/(np.sqrt(2*np.pi)*50.)
    assert audit['qualified']
    assert np.trapezoid(abs(density-exact),grid)<1e-7
    _,failed=qualify_thermal_correlation_profile(times,correlation,grid,sigma_cm=50.,carrier_cm=carrier,packet_norm_drift=2e-5)
    assert not failed['qualified']


def test_quadratic_certificate_includes_exterior_ladder_and_cannot_underestimate():
    from matrix_trinity.thermal_tensor_response import quadratic_collective_selection,oscillator_factors
    local=[oscillator_factors(2)];matrix=np.array([[4e-9]])
    _,_,retained,audit=quadratic_collective_selection(matrix,local,0,2e-9)
    assert len(retained)==1  # Dropping it would incur 3e-9, not 1e-9.
    _,_,retained,audit=quadratic_collective_selection(matrix,local,0,4e-9)
    assert len(retained)==0
    exact=float(np.linalg.norm(.5*matrix[0,0]*local[0][2],2))
    assert exact==pytest.approx(3e-9,abs=1e-22)
    assert audit['operator_error_bound_cm']>=exact-1e-22
    assert audit['exterior_ladder_in_error_certificate']


def test_collective_certificate_discards_weak_local_squares_without_loosening_bound():
    from matrix_trinity.thermal_tensor_response import quadratic_collective_selection,oscillator_factors
    local=[oscillator_factors(2) for _ in range(8)];matrix=np.diag([4e-9]+[0.]*7)
    _,_,retained,audit=quadratic_collective_selection(matrix,local,0,5e-9)
    assert len(retained)==0
    assert audit['operator_error_bound_cm']==pytest.approx(3e-9,abs=1e-22)
    assert audit['spectral_error_bound_cm']>5e-9
    assert audit['collective_error_bound_cm']<=5e-9


@pytest.mark.parametrize('complex_values',[False,True])
@pytest.mark.parametrize('error_budget',[1e-9,.03])
def test_streamed_action_is_independent_of_large_internal_operator_gauges(complex_values,error_budget):
    qtn=pytest.importorskip('quimb.tensor')
    from matrix_trinity.thermal_tensor_response import _tensor_apply_streamed
    rng=np.random.default_rng(1405);dims=(2,3,2,2,2)
    terms=[]
    for _ in range(5):
        factors=[]
        for n in dims:
            a=rng.normal(size=(n,n))
            if complex_values:a=a+1j*rng.normal(size=a.shape)
            factors.append(a/np.linalg.norm(a))
        terms.append(TensorProductTerm(rng.normal(),tuple(factors)))
    operator,_=exact_product_sum_mpo(terms)
    operator.permute_arrays('lrud');arrays=[a.copy() for a in operator.arrays]
    # Reciprocal bond gauges alter neither matrix nor requested accuracy.
    # Their large prefix norms previously inflated retained ranks needlessly.
    for k in range(len(arrays)-1):
        rank=arrays[k].shape[0 if k==0 else 1]
        gauge=np.geomspace(1e-4,1e4,rank)
        arrays[k]*=gauge.reshape((-1,1,1) if k==0 else (1,-1,1,1))
        arrays[k+1]/=gauge.reshape((-1,1,1) if k+1==len(arrays)-1 else (-1,1,1,1))
    gauged=qtn.MatrixProductOperator(arrays,shape='lrud')
    vector=rng.normal(size=np.prod(dims))
    if complex_values:vector=vector+1j*rng.normal(size=vector.shape)
    vector/=np.linalg.norm(vector)
    source=qtn.MatrixProductState.from_dense(vector,dims=dims,cutoff=0.)
    expected=dense(terms)@vector
    result,audit=_tensor_apply_streamed(gauged,source,error_budget,4*1024**2)
    actual=result.to_dense().ravel()
    error=np.linalg.norm(actual-expected)
    assert error<=audit['discarded_vector_norm_bound']+2e-13
    assert audit['discarded_vector_norm_bound']<=error_budget
    assert not audit['norm_renormalized']
    # Cached prefix bounds retain their certificate without mutating the MPO.
    again,second=_tensor_apply_streamed(gauged,source,error_budget,4*1024**2)
    np.testing.assert_allclose(again.to_dense().ravel(),actual,atol=2e-13)
    np.testing.assert_allclose(gauged.to_dense(),dense(terms),atol=2e-13)


@pytest.mark.parametrize('complex_values',[False,True])
def test_blocked_right_subspace_certifies_the_full_residual_without_dense_workspace(complex_values):
    from matrix_trinity.thermal_tensor_response import _bounded_right_subspace
    rng=np.random.default_rng(311);left=rng.normal(size=(90,9));right=rng.normal(size=(9,170))
    if complex_values:
        left=left+1j*rng.normal(size=left.shape);right=right+1j*rng.normal(size=right.shape)
    u,_=np.linalg.qr(left);v,_=np.linalg.qr(right.conj().T)
    singular=np.r_[np.linspace(3.,.1,7),1e-9,1e-10]
    matrix=(u*singular)@v.conj().T
    calls=[]
    def blocks():
        for start in range(0,len(matrix),7):
            calls.append(start);yield start,matrix[start:start+7].copy()
    basis,audit=_bounded_right_subspace(blocks,matrix.shape,matrix.dtype,1e-7,32*1024**2)
    residual=np.linalg.norm(matrix-(matrix@basis.conj().T)@basis)
    assert audit['complete_residual_measured'] and not audit['physical_sampling']
    assert len(calls)>=3*((len(matrix)+6)//7)
    assert 0<residual<=audit['discarded_vector_norm_bound']+1e-14
    assert audit['discarded_vector_norm_bound']<=1e-7
    np.testing.assert_allclose(basis@basis.conj().T,np.eye(len(basis)),atol=2e-14)
    assert audit['maximum_row_block_bytes']<=7*matrix.shape[1]*matrix.itemsize
    with pytest.raises(MemoryError,match='subspace'):
        _bounded_right_subspace(blocks,matrix.shape,matrix.dtype,1e-7,1024)


def test_blocked_action_retains_exact_column_space_below_roundoff_without_relaxing_error():
    from matrix_trinity.thermal_tensor_response import _bounded_right_subspace
    matrix=np.random.default_rng(411).normal(size=(9,4))
    def blocks():
        for start in range(0,len(matrix),3):yield start,matrix[start:start+3]
    basis,audit=_bounded_right_subspace(blocks,matrix.shape,matrix.dtype,1e-30,1024**2)
    np.testing.assert_array_equal(basis,np.eye(4))
    np.testing.assert_array_equal((matrix@basis.T)@basis,matrix)
    assert audit['exact_uncompressed_column_space']
    assert audit['discarded_vector_norm_bound']==0.


def test_blocked_mpo_action_survives_the_workspace_that_rejects_a_full_local_svd():
    qtn=pytest.importorskip('quimb.tensor')
    from matrix_trinity.thermal_tensor_response import _tensor_apply_streamed,_tensor_norm
    rng=np.random.default_rng(515);ranks=(1,16,64,64,16,1);cores=[]
    for k in range(5):
        a=rng.normal(size=(ranks[k],16,ranks[k+1]))+1j*rng.normal(size=(ranks[k],16,ranks[k+1]))
        cores.append(a[0] if k==0 else a[:,:,0] if k==4 else a)
    source=qtn.MatrixProductState(cores,shape='lpr');source=source/_tensor_norm(source)
    # Twenty exactly redundant identity channels reproduce a real failure:
    # the complete local product/SVD exceeds 128 MiB, although its retained
    # subspace fits. The matrix action is independently known to be identity.
    channels=20;local=np.eye(16);middle=np.einsum('ab,ij->abij',np.eye(channels),local)
    operator=qtn.MatrixProductOperator([np.repeat(local[None],channels,axis=0)/channels,
        middle.copy(),middle.copy(),middle.copy(),np.repeat(local[None],channels,axis=0)],shape='lrud')
    result,audit=_tensor_apply_streamed(operator,source,1e-7,128*1024**2)
    error=np.linalg.norm(result.to_dense().ravel()-source.to_dense().ravel())
    assert audit['blocked_action_cuts']
    assert error<=audit['discarded_vector_norm_bound']+5e-13
    assert audit['discarded_vector_norm_bound']<=1e-7
    assert not audit['norm_renormalized']


def test_blocked_subspace_grows_geometrically_and_keeps_the_same_residual_gate():
    from matrix_trinity.thermal_tensor_response import _bounded_right_subspace
    rng=np.random.default_rng(535)
    u,_=np.linalg.qr(rng.normal(size=(90,70)))
    v,_=np.linalg.qr(rng.normal(size=(170,70)))
    matrix=(u*np.linspace(3.,.1,70))@v.T
    def blocks():
        for start in range(0,len(matrix),7):yield start,matrix[start:start+7]
    basis,audit=_bounded_right_subspace(blocks,matrix.shape,matrix.dtype,1e-7,32*1024**2)
    assert audit['range_passes']<=3
    assert audit['complete_residual_measured']
    assert np.linalg.norm(matrix-(matrix@basis.T)@basis)<=1e-7


def test_blocked_action_uses_the_declared_error_budget_without_extra_range_refinement(monkeypatch):
    import matrix_trinity.thermal_tensor_response as owner
    tolerance=1e-7;matrix=np.diag(np.r_[np.ones(32),.75*tolerance])
    class Probe:
        start=0
        def standard_normal(self,shape):
            value=np.eye(33,32)[self.start:self.start+shape[0]]
            self.start+=shape[0]
            return value
    monkeypatch.setattr(owner.np.random,'default_rng',lambda seed:Probe())
    def blocks():
        for start in range(0,33,7):yield start,matrix[start:start+7]
    basis,audit=owner._bounded_right_subspace(blocks,matrix.shape,matrix.dtype,tolerance,1024**2)
    assert audit['range_passes']==1
    assert len(basis)==32
    assert np.linalg.norm(matrix-(matrix@basis.T)@basis)==pytest.approx(.75*tolerance)
    assert audit['discarded_vector_norm_bound']<=tolerance
