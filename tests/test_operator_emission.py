"""Operator kernels against resolved spectra, normalized moments and renewal times."""
from itertools import product, permutations
import numpy as np
import pytest
from scipy.sparse.linalg import LinearOperator
from scipy.special import ndtr
from matrix_trinity.operator_emission import (
    operator_emission_kernel, renewal_emission_cell, propagate_operator_cells,
    operator_cascade_from_donors,
    operator_emission_kernels,
)
from matrix_trinity.quantum_dynamics import EINSTEIN_PER_CM3_AU2 as C


def response(h, dipoles, psi, energy, **kw):
    options=dict(frequency_edges_cm=np.linspace(0, 4000, 101),
        destination_edges_cm=[-1, 4001], gaussian_sigma_cm=8., coordinate_id='test',
        maximum_steps=64, relative_tolerance=1e-10)
    options.update(kw)
    return operator_emission_kernel(h, dipoles, psi, energy, **options)


def test_complex_resonant_response_matches_all_resolved_transitions_without_eigenvectors(monkeypatch):
    rng=np.random.default_rng(912);n=13
    raw=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n))
    u=np.linalg.qr(raw)[0]; energies=np.linspace(0, 3600, n)
    h=(u*energies)@u.conj().T; source=n-2; calls=[]
    def action(x):calls.append(True);return h@x
    hop=LinearOperator((n,n),matvec=action,dtype=complex)
    matrices=[]
    for _ in range(6):
        raw=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n))
        matrices.append((raw+raw.conj().T)*.01)
    packets=np.array([m@u[:,source] for m in matrices])
    weights=abs(packets@u.conj())**2
    # The independent reference explicitly resolves every final root.
    gap=energies[source]-energies[:source]
    line=C*gap**3*weights[:,:source]
    f=np.linspace(0,4000,101)
    fractions=np.diff(ndtr((f[:,None]-gap[None,:])/8),axis=0)
    spectra=(line@fractions.T).reshape(2,3,-1).sum(axis=1)
    totals=line.sum(axis=1).reshape(2,3).sum(axis=1)
    power=(line*gap).sum(axis=1).reshape(2,3).sum(axis=1)
    def forbidden(*args,**kwargs):pytest.fail('Full diagonalization is forbidden in the response')
    monkeypatch.setattr(np.linalg,'eigh',forbidden)
    actual=response(hop,matrices,u[:,source],energies[source])
    np.testing.assert_allclose(actual['total_rates_s_inverse'],totals,rtol=2e-12,atol=1e-13)
    np.testing.assert_allclose(actual['energy_loss_rates_cm_s'],power,rtol=2e-12)
    np.testing.assert_allclose(actual['spectral_rates_s_inverse'],spectra,rtol=1e-10,atol=1e-12)
    np.testing.assert_allclose(actual['destination_rates_s_inverse'][:,0],totals,rtol=2e-12)
    assert actual['diagnostics']['dipole_action_calls']==6
    assert len(calls)==actual['diagnostics']['hamiltonian_action_calls']
    assert not actual['diagnostics']['final_eigenvectors_constructed']


def test_interference_precedes_square_and_broadening_preserves_physical_rate():
    h=np.diag([0.,1000.]);psi=np.array([0.,1.])
    base=np.array([[0.,1.],[1.,0.]])
    # Strong cancellation between mechanical and electrical contributions.
    dipole=base-.99*base
    r=response(h,[dipole,np.zeros((2,2)),np.zeros((2,2))],psi,1000.,gaussian_sigma_cm=100.)
    np.testing.assert_allclose(r['total_rates_s_inverse'],[C*1000**3*.01**2],rtol=1e-13)
    np.testing.assert_allclose(r['energy_loss_rates_cm_s'],r['total_rates_s_inverse']*1000)


def test_source_packet_uses_one_input_dipole_action_for_multiple_sources():
    h=np.diag([0.,1000.,1800.]);m=np.array([[0.,.1,.2],[.1,0.,.3],[.2,.3,0.]])
    calls=[]
    def packet(x):calls.append(x.shape);return m@x
    op=LinearOperator((3,3),matvec=lambda x:m@x,matmat=packet,dtype=complex)
    controls=dict(frequency_edges_cm=np.linspace(0,4000,101),destination_edges_cm=[-1,4001],
                  gaussian_sigma_cm=8.,coordinate_id='test')
    actual=operator_emission_kernels(h,[op,op,op],np.eye(3)[:,1:],[1000.,1800.],spectral_workers=2,**controls)
    assert calls==[(3,2)]*3
    for k,r in enumerate(actual,1):
        expected=response(h,[m]*3,np.eye(3)[:,k],h[k,k])
        np.testing.assert_allclose(r['total_rates_s_inverse'],expected['total_rates_s_inverse'],rtol=1e-13)
        np.testing.assert_allclose(r['spectral_rates_s_inverse'],expected['spectral_rates_s_inverse'],atol=1e-13)
        assert r['diagnostics']['spectral_workers']==2


def test_short_recurrence_matches_full_measure_for_isolated_spectral_lines():
    n=512;h=np.diag(np.linspace(0.,3500.,n));source=np.eye(n)[:,-1]
    m=np.zeros((n,n));indices=[11,127,251,384]
    m[indices,-1]=[.1,.2,.3,.4];m[-1,indices]=m[indices,-1]
    full=response(h,[m]*3,source,3500.)
    local=response(h,[m]*3,source,3500.,reorthogonalization='local')
    for key in ('total_rates_s_inverse','spectral_rates_s_inverse','energy_loss_rates_cm_s'):
        np.testing.assert_allclose(local[key],full[key],atol=2e-11,rtol=2e-11)


def test_budget_convergence_stationarity_and_unknown_response_guards():
    rng=np.random.default_rng(713);n=40;h=np.diag(np.arange(n)*70.)
    m=rng.normal(size=(n,n));m=(m+m.T)*.01;psi=np.eye(n)[:,-1]
    with pytest.raises(RuntimeError,match='not converged'):
        response(h,[m]*3,psi,h[-1,-1],maximum_steps=2)
    r=response(h,[m]*3,psi,h[-1,-1],maximum_steps=2,require_converged=False)
    with pytest.raises(ValueError,match='converged'):
        renewal_emission_cell([r])
    with pytest.raises(MemoryError):response(h,[m]*3,psi,h[-1,-1],maximum_workspace_bytes=1024)
    with pytest.raises(ValueError,match='not stationary'):response(h,[m]*3,psi,h[-1,-1]+1)
    with pytest.raises(ValueError,match='Normalized'):response(h,[m]*3,psi*2,h[-1,-1])


def test_renewal_cascade_preserves_branching_and_lifetimes_for_disparate_rates():
    h=np.diag([0.,1000.,1100.]);m=np.zeros((3,3))
    m[0,1]=m[1,0]=np.sqrt(1/(C*1000.**3))
    m[0,2]=m[2,0]=np.sqrt(100/(C*1100.**3))
    def kernel(source):
        return response(h,[m,np.zeros_like(m),np.zeros_like(m)],np.eye(3)[:,source],h[source,source],
                        destination_edges_cm=[-1,1,1200])
    dark, a, b=(kernel(k) for k in range(3))
    cell=renewal_emission_cell([a,b])
    np.testing.assert_allclose(cell['total_rates_s_inverse'],[1/.505],rtol=1e-13)
    result=propagate_operator_cells([dark,cell],[0.,1.],[0.,1050.])
    np.testing.assert_allclose(result['mean_first_hit_times_s'],[.505],rtol=1e-13)
    np.testing.assert_allclose(result['total_photon_yields'],[1.])
    np.testing.assert_allclose(result['emitted_energy_cm'],[1050.])
    np.testing.assert_allclose(result['energy_balance_defect_cm'],0.,atol=1e-10)
    assert result['unresolved_probability'][0]==0
    automatic=operator_cascade_from_donors(h,[m,np.zeros_like(m),np.zeros_like(m)],
        [[dict(state=np.eye(3)[:,0],energy_cm=0.)],
         [dict(state=np.eye(3)[:,i],energy_cm=h[i,i]) for i in (1,2)]],
        [0.,1.],[0.,1050.],destination_edges_cm=[-1,1,1200],
        frequency_edges_cm=np.linspace(0,4000,101),gaussian_sigma_cm=8.,coordinate_id='test',spectral_workers=2)
    np.testing.assert_allclose(automatic['photon_yields'],result['photon_yields'],atol=1e-13)
    np.testing.assert_allclose(automatic['mean_first_hit_times_s'],result['mean_first_hit_times_s'],rtol=1e-13)
    assert automatic['diagnostics']['response_evaluations']==3
    unknown=propagate_operator_cells([None,cell],[0.,1.],[0.,1050.])
    assert unknown['unresolved_probability'][0]==1
    with pytest.raises(ValueError,match='Dark'):
        renewal_emission_cell([dark,a])


def test_self_emission_is_retained_and_bad_cell_partition_is_rejected():
    cell=dict(total_rates_s_inverse=np.array([10.]),destination_rates_s_inverse=np.array([[2.,8.]]),
        spectral_rates_s_inverse=np.array([[8.,2.]]),spectral_energy_rates_cm_s=np.array([[8.,2000.]]),
        energy_loss_rates_cm_s=np.array([2008.]),frequency_edges_cm=np.array([0.,10.,1010.]),
        destination_edges_cm=np.array([-1.,1.,1100.]),diagnostics=dict(converged=True,coordinate_id='test'))
    r=propagate_operator_cells([None,cell],[0.,1.],[0.,1000.])
    np.testing.assert_allclose(r['photon_yields'],[[4.,1.]])
    np.testing.assert_allclose(r['mean_first_hit_times_s'],[.5])
    np.testing.assert_allclose(r['energy_balance_defect_cm'],[-4.])
    bad={**cell,'destination_rates_s_inverse':np.array([[0.,10.]])}
    with pytest.raises(ValueError,match='cannot escape'):
        propagate_operator_cells([None,bad],[0.,1.],[0.,1000.])
    bad={**cell,'destination_rates_s_inverse':np.array([[1.,8.]])}
    with pytest.raises(ValueError,match='coverage'):
        propagate_operator_cells([None,bad],[0.,1.],[0.,1000.])


def test_normalized_masked_wave_action_matches_native_resonant_moments(monkeypatch):
    from matrix_trinity.native_resonant_property import NativeResonantProperty, _field_value
    from matrix_trinity.reduced_resonant_transitions import PairReducedField
    from matrix_trinity.reduced_transition_polynomials import _property_coefficients
    from matrix_trinity.occupation_operators import LadderPolynomial
    from matrix_trinity.quantum_dynamics import LadderDynamicsOperator, normalized_wave_dynamics_property
    rng=np.random.default_rng(813);w=np.array([1000.,2000.04]);f3=np.zeros((2,)*3)
    for p in set(permutations((0,0,1))):f3[p]=.1
    f4=np.zeros((2,)*4);f4[0,0,0,0]=.03;f4[1,1,1,1]=.04
    g1=np.zeros_like(f3);g1[0,0,0]=.003
    g2=np.zeros_like(f4);g2[0,0,0,0]=.002
    basis=np.array([s for s in product(range(10),repeat=2) if sum(s)<=9]);states=list(map(tuple,basis))
    mask={s:frozenset([s]) for s in states}
    mask[(0,1)]=mask[(2,0)]=frozenset([(0,1),(2,0)])
    field=PairReducedField(w,f3,f4,g1,g2,mask)
    arrays=tuple(rng.normal(size=(3,)+(2,)*r)*.03 for r in (1,2,3))
    native=NativeResonantProperty(field,*arrays)
    memo=native._field_cache();counter=np.zeros(1,np.int64)
    # Only the small independent control prepares scalar wave matrices. The
    # response API requires actions and does not use this test construction.
    factors=[]
    for kind in (5,10,12):
        factors.append(np.array([[_field_value(kind,n,f-n,native.data,counter,10**9,memo)
                                  for n in basis] for f in basis]))
    retained=np.flatnonzero(basis.sum(axis=1)<=2);embedding=np.eye(len(basis))[:,retained]
    coefficients=_property_coefficients(*arrays,False)
    references=[]
    for component in range(3):
        bare=[LadderDynamicsOperator(LadderPolynomial(2,{(tuple(r),tuple(s)):v[component]
                for (r,s),v in p.items() if v[component]!=0},'test'),basis) for p in coefficients]
        orders=normalized_wave_dynamics_property(bare,*factors,embedding=embedding)
        actual=np.stack([op@np.eye(len(retained)) for op in orders],axis=1)
        initial=np.repeat(basis[retained],len(retained),axis=0)
        final=np.tile(basis[retained],(len(retained),1))
        expected=native.moments(initial,final)[:,:,component].reshape(len(retained),len(retained),3).transpose(1,2,0)
        np.testing.assert_allclose(actual,expected,atol=2e-12,rtol=2e-11)
        references.append(expected)
    from matrix_trinity.native_operator_actions import native_wave_dynamics_properties
    def forbidden(*args,**kw):pytest.fail('Factored action must not acquire pairwise property moments')
    monkeypatch.setattr(native,'moments',forbidden)
    for cutoff,strategy in ((5,'auto'),(6,'shifts'),(5,'targets')):
        extended=np.array([s for s in product(range(cutoff+1),repeat=2) if sum(s)<=cutoff])
        kept=np.flatnonzero(extended.sum(axis=1)<=2)
        actions=native_wave_dynamics_properties(native,extended,coordinate_id='test',retained_rows=kept,query_strategy=strategy)
        for component in range(3):
            actual=np.stack([op@np.eye(len(kept)) for op in actions['orders'][component]],axis=1)
            np.testing.assert_allclose(actual,references[component],atol=2e-12,rtol=2e-11)
        assert actions['diagnostics']['packet_evaluations']==1
        assert actions['diagnostics']['pairwise_property_calls']==0


def test_factory_cold_remainders_survive_factored_action(monkeypatch):
    from matrix_trinity.native_operator_actions import native_wave_dynamics_properties
    from matrix_trinity.native_resonant_property import NativeResonantProperty
    from matrix_trinity import SonicPropertyDerivatives
    from tests.test_trinity_reduced_transition_polynomials import _case
    from matrix_trinity.gvpt2_spectroscopy import _hamiltonian_mode_components
    rng,tensors,field,result=_case(2,False)
    states=list(result.states);a=states.index((0,1));b=states.index((2,0))
    result.blocks=(dict(indices=np.array([a,b]),hamiltonian_cm=np.array([[1483.,.2],[.2,1820.]])),)
    d1=rng.normal(size=(3,2))*.01
    arrays=(np.r_[d1,d1],np.r_[rng.normal(size=(3,2,2))*.01,np.zeros((3,2,2))],
            np.r_[rng.normal(size=(3,2,2,2))*.01,np.zeros((3,2,2,2))])
    native=NativeResonantProperty.from_gvpt2(result,field,SonicPropertyDerivatives(*arrays))
    basis=np.array([s for s in product(range(10),repeat=2) if sum(s)<=9]);kept=np.flatnonzero(basis.sum(axis=1)<=2)
    initial=np.repeat(basis[kept],len(kept),axis=0);final=np.tile(basis[kept],(len(kept),1))
    expected=native.moments(initial,final).reshape(len(kept),len(kept),3,6).transpose(1,2,3,0)
    with pytest.raises(ValueError,match='mode components'):
        native_wave_dynamics_properties(native,basis,coordinate_id='test',retained_rows=kept)
    actions=native_wave_dynamics_properties(native,basis,coordinate_id='test',retained_rows=kept,
                                          mode_components=_hamiltonian_mode_components(*tensors[1:]))
    monkeypatch.setattr(native,'moments',lambda *a,**k:pytest.fail('No pairwise property acquisition'))
    actual=np.stack([np.stack([op@np.eye(len(kept)) for op in group],axis=1)
                     for group in actions['orders']],axis=2)
    np.testing.assert_allclose(actual,expected,atol=2e-12,rtol=2e-11)
    assert actions['diagnostics']['cold_control_pairs']==2
    with pytest.raises(MemoryError,match='shift-product'):
        native_wave_dynamics_properties(native,basis,coordinate_id='test',maximum_shift_products=1,query_strategy='shifts')


@pytest.mark.parametrize("seed", [4, 7, 1007])
@pytest.mark.parametrize("origin", [0., 12345.])
def test_roundoff_elastic_line_does_not_make_ground_state_radiate(seed, origin):
    rng=np.random.default_rng(seed)
    vectors=np.linalg.qr(rng.normal(size=(7,7)))[0]
    energies=np.arange(7)*1000.+origin
    h=(vectors*energies)@vectors.T
    raw=rng.normal(size=(7,7));dipole=(raw+raw.T)*.01
    actual=response(h,[dipole]*3,vectors[:,0],energies[0],
        destination_edges_cm=[energies[0]-1,energies[-1]+1])
    np.testing.assert_array_equal(actual['total_rates_s_inverse'],0.)
    np.testing.assert_array_equal(actual['energy_loss_rates_cm_s'],0.)


def test_elastic_roundoff_resolution_keeps_resolvable_soft_emission():
    h=np.diag([0.,1e-6,1000.]);dipole=np.zeros((3,3))
    dipole[0,1]=dipole[1,0]=1.
    actual=response(h,[dipole]*3,np.eye(3)[:,1],1e-6,
        destination_edges_cm=[-1.,1001.])
    np.testing.assert_allclose(actual['total_rates_s_inverse'],[3*C*1e-18],rtol=1e-14,atol=0.)


def test_automatic_packets_respect_native_augmented_workspace_capacity():
    h=np.diag([0.,1000.,1800.,2500.]);m=np.ones((4,4))*.1;calls=[]
    def packet(x):calls.append(x.shape[1]);return m@x
    op=LinearOperator((4,4),matvec=lambda x:m@x,matmat=packet,dtype=complex)
    op.emission_batch_capacity=2
    controls=dict(frequency_edges_cm=np.linspace(0,4000,101),destination_edges_cm=[-1,4001],
                  gaussian_sigma_cm=8.,coordinate_id='test')
    actual=operator_emission_kernels(h,[op]*3,np.eye(4)[:,1:],[1000.,1800.,2500.],**controls)
    assert calls==[2,2,2,1,1,1]
    assert all(r['diagnostics']['maximum_batch_sources']==2 for r in actual)
    op.emission_batch_capacity=0
    with pytest.raises(MemoryError,match='No source packet'):
        operator_emission_kernels(h,[op]*3,np.eye(4)[:,1:],[1000.,1800.,2500.],**controls)
