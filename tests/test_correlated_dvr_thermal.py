"""Independent Gibbs sums for interacting initial DVR/thermal operators."""
import numpy as np
import pytest
from scipy.linalg import expm
from scipy.sparse import csr_matrix
from matrix_trinity.correlated_dvr_thermal import (
    imaginary_time_action,correlated_dvr_thermal_profile,correlated_optical_sources,
)
from matrix_trinity.coupled_dvr_thermal import CoupledDVRThermalOperator
from matrix_trinity.thermofield_lvc import KB_CM_K


def test_nonunitary_action_retains_norm_and_matches_dense_exponential():
    rng=np.random.default_rng(42);h=rng.normal(size=(11,11))*300.;h=(h+h.T)/2
    seed=rng.normal(size=11)
    actual,audit=imaginary_time_action(csr_matrix(h),seed,.002,
        maximum_steps=20,checkpoint_steps=2,relative_tolerance=1e-12,maximum_bytes=10**7)
    np.testing.assert_allclose(actual,expm(-.002*h)@seed,rtol=2e-12,atol=2e-12)
    assert audit['converged']
    assert np.linalg.norm(actual)!=pytest.approx(np.linalg.norm(seed))
    with pytest.raises(MemoryError):
        imaginary_time_action(csr_matrix(h),seed,.002,maximum_steps=20,
            checkpoint_steps=2,relative_tolerance=1e-12,maximum_bytes=10)


def test_noncommuting_reference_recovers_the_same_full_gibbs_spectrum():
    hi=np.array([[0.,80.,-20.],[80.,260.,30.],[-20.,30.,700.]])
    hf=np.diag([10000.,10200.,10500.,11000.,11300.,11800.]);hf[0,4]=hf[4,0]=70.
    mu=np.zeros((2,3,3,3));mu[0,0]=np.eye(3)+np.diag([-.1,0.,.1])
    mu[1,1]=np.array([[.4,.15,0.],[.15,.4,.03],[0.,.03,.4]])
    grid=np.arange(9000.,12501.,5.)
    ei,ui=np.linalg.eigh(hi);ef,uf=np.linalg.eigh(hf)
    p=np.exp(-(ei-ei[0])/(KB_CM_K*300.));p/=p.sum();exact=np.zeros(len(grid))
    for i in range(3):
        for a in range(3):
            v=np.concatenate([mu[e,a]@ui[:,i] for e in range(2)])
            exact+=np.exp(-.5*((grid[:,None]-(ef-ei[i]))/50.)**2)@(p[i]*abs(uf.T@v)**2)/(np.sqrt(2*np.pi)*50.)
    for reference in (np.diag([10.,300.,600.]),np.array([[30.,20.,0.],[20.,230.,0.],[0.,0.,500.]])):
        prepare=np.kron(hi,np.eye(3))-np.kron(np.eye(3),reference)
        propagate=np.kron(hf,np.eye(3))-np.kron(np.eye(6),hi)
        initial=CoupledDVRThermalOperator(csr_matrix((1,1)),prepare,1,maximum_states=100,maximum_bytes=10**7)
        final=CoupledDVRThermalOperator(csr_matrix((2,2)),propagate,2,maximum_states=100,maximum_bytes=10**7)
        full_mu=np.array([[np.kron(mu[e,a],np.eye(3)) for a in range(3)] for e in range(2)])
        profile,audit=correlated_dvr_thermal_profile(final,initial,reference,full_mu,
            [[csr_matrix((1,1)) for a in range(3)] for e in range(2)],grid,
            temperature_K=300.,sigma_cm=50.,maximum_steps=60,
            checkpoint_steps=2,relative_l1_tolerance=1e-10,purification_steps=20,
            purification_check_steps=2,purification_tolerance=1e-12,maximum_bytes=10**7)
        np.testing.assert_allclose(profile,exact,atol=2e-12)
        assert audit['all_auxiliary_DVR_sectors_retained']
        assert audit['initial_cross_operators_retained']


def test_correlated_ht_is_applied_after_thermal_purification():
    packet=np.array([.3,-.4,.5,.7]);sam=csr_matrix([[0.,.2],[.2,0.]])
    mu=np.zeros((1,3,2,2));mu[0,0]=np.array([[1.,.1],[.1,1.]])
    result=correlated_optical_sources(packet,mu,[[sam,csr_matrix((2,2)),csr_matrix((2,2))]])
    exact=np.kron(np.eye(2),mu[0,0])+np.kron(sam.toarray(),np.eye(2))
    np.testing.assert_allclose(result.toarray()[:,0],exact@packet)


def test_initial_cross_operator_and_auxiliary_counterpart_match_physical_boltzmann_sum():
    from scipy.sparse import kron,eye
    from matrix_trinity.thermofield_lvc import thermofield_parameters,weighted_thermofield_hamiltonian
    from matrix_trinity.quadratic_thermofield import weighted_linear_thermal_operator
    f=np.array([700.]);temperature=300.;budget=18;weights=[1,1]
    h0=np.diag([0.,320.]);hf=np.array([[10100.,55.],[55.,10500.]])
    x=np.array([[0.,1.],[1.,0.]]);identity=np.eye(2);coupling=45.
    ft,e,g,n=thermofield_parameters(f,np.zeros((1,1)),np.zeros((1,1,1)),[0.],temperature)
    bath,audit=weighted_thermofield_hamiltonian(ft,e,g,weights,budget,maximum_states=10000,maximum_bytes=10**8)
    q,_=weighted_linear_thermal_operator([np.sqrt(n[0]+1),np.sqrt(n[0])],weights,budget,
        maximum_states=10000,maximum_bytes=10**8)
    qa,_=weighted_linear_thermal_operator([np.sqrt(n[0]),np.sqrt(n[0]+1)],weights,budget,
        maximum_states=10000,maximum_bytes=10**8)
    momentum=np.array([[0.,-1.],[1.,0.]]);momentum_coupling=15.
    from matrix_trinity.quadratic_thermofield import weighted_linear_thermal_operator
    pphysical,_=weighted_linear_thermal_operator([np.sqrt(n[0]+1),-np.sqrt(n[0])],weights,budget,
        momentum=True,maximum_states=10000,maximum_bytes=10**8)
    paux,_=weighted_linear_thermal_operator([-np.sqrt(n[0]),np.sqrt(n[0]+1)],weights,budget,
        momentum=True,maximum_states=10000,maximum_bytes=10**8)
    initial=CoupledDVRThermalOperator(bath,np.kron(h0,identity)-np.kron(identity,h0),1,
        mixed_terms=[(coupling*np.kron(x,identity),q),(-momentum_coupling*np.kron(momentum,identity),pphysical)],maximum_states=10000,maximum_bytes=10**8)
    final=CoupledDVRThermalOperator(bath,np.kron(hf,identity)-np.kron(identity,h0),1,
        mixed_terms=[(.6*coupling*np.kron(x,identity),q),(-coupling*np.kron(identity,x),qa),
            (-.4*momentum_coupling*np.kron(momentum,identity),pphysical),
            (momentum_coupling*np.kron(identity,momentum),paux)],
        maximum_states=10000,maximum_bytes=10**8)
    mu=np.zeros((1,3,4,4));mu[0,0]=np.kron(identity+.12*x,identity)
    optical=[[.08*q,csr_matrix(q.shape),csr_matrix(q.shape)]]
    grid=np.arange(9000.,12001.,10.)
    actual,audit=correlated_dvr_thermal_profile(final,initial,h0,mu,optical,grid,
        temperature_K=temperature,sigma_cm=60.,maximum_steps=500,checkpoint_steps=20,
        relative_l1_tolerance=1e-10,purification_steps=100,purification_check_steps=8,
        purification_tolerance=1e-11,maximum_bytes=10**8)
    from matrix_trinity.correlated_thermal_workflow import assemble_correlated_operators
    limits=dict(maximum_states=10000,maximum_bytes=10**8)
    prep2,final2,reference2,mu2,sam2,basis=assemble_correlated_operators(
        dict(frequencies_cm=f,linear_cm=[0.],dvr_hamiltonian_cm=h0,
            dvr_mixed_potential_cm=[coupling*x],dvr_mixed_momentum_imag_cm=[momentum_coupling*momentum]),
        dict(potential_cm=[[[700.]]],kinetic_cm=[[[700.]]],linear_couplings_cm=[[[0.]]],
            dvr_hamiltonian_cm=hf,dvr_mixed_potential_cm=[.6*coupling*x],
            dvr_mixed_momentum_imag_cm=[.4*momentum_coupling*momentum]),
        dict(dvr_dipoles_au=[[[[1.,.12],[.12,1.]],np.zeros((2,2)),np.zeros((2,2))]],
            sam_derivatives_au=[[[.08,0.,0.]]],representation='diabatic'),
        temperature,weights,budget,limits)
    rng=np.random.default_rng(42);probe=rng.normal(size=prep2.shape[0])
    np.testing.assert_allclose(prep2@probe,initial@probe,atol=2e-11)
    np.testing.assert_allclose(final2@probe,final@probe,atol=2e-11)
    np.testing.assert_allclose(mu2,mu,atol=1e-14)
    for a in range(3):np.testing.assert_allclose(sam2[0][a].toarray(),optical[0][a].toarray(),atol=1e-14)
    # Independent undoubled physical oscillator, explicitly diagonalized.
    size=32;a=np.diag(np.sqrt(np.arange(1,size)),1);qc=(a+a.T)/np.sqrt(2)
    ho=np.diag(700.*np.arange(size));ii=np.eye(size)
    pphysical=(a.T-a)/np.sqrt(2)
    physical_initial=np.kron(h0,ii)+np.kron(identity,ho)+coupling*np.kron(x,qc)-momentum_coupling*np.kron(momentum,pphysical)
    physical_final=np.kron(hf,ii)+np.kron(identity,ho)+.6*coupling*np.kron(x,qc)-.4*momentum_coupling*np.kron(momentum,pphysical)
    dipole=np.kron(identity+.12*x,ii)+.08*np.kron(identity,qc)
    ei,ui=np.linalg.eigh(physical_initial);ef,uf=np.linalg.eigh(physical_final)
    p=np.exp(-(ei-ei[0])/(KB_CM_K*temperature));p/=p.sum()
    amplitude=uf.T@dipole@ui;exact=np.zeros(len(grid))
    for i in range(len(ei)):
        exact+=np.exp(-.5*((grid[:,None]-(ef-ei[i]))/60.)**2)@(p[i]*abs(amplitude[:,i])**2)/(np.sqrt(2*np.pi)*60.)
    assert np.trapezoid(abs(actual-exact),grid)<2e-8


@pytest.mark.parametrize('version,harmonic',[(4,False),(5,False),(6,False),(6,True),(7,True),(8,True),(13,False),(13,True)])
def test_keymaker_full_thermal_route_and_matched_energy_control(tmp_path,monkeypatch,version,harmonic):
    import json
    from copy import deepcopy
    from matrix_gui.keymaker_cli import run
    from matrix_core import resolve_keymaker_protocol
    h0=np.diag([0.,400.]);hf=np.diag([25000.,25400.,26000.,26400.]);hf[0,3]=hf[3,0]=70.
    mu=np.zeros((2,3,2,2));mu[0,0]=np.eye(2);mu[1,1]=.5*np.eye(2)
    r=dict(schema='matrix.trinity.coupled_thermal_request.v4',pes_model='VH',temperature_K=300.,
        reference=dict(coordinate_basis_id='q',geometry_id='g',electronic_gauge_id='e',
            electronic_state_labels=['s1','s2'],source_sha256={'fixture':'0'*64},electronic_origins_cm=[25000.,26000.]),
        initial=dict(frequencies_cm=[],linear_cm=[],dvr_hamiltonian_cm=h0.tolist(),
            dvr_mixed_potential_cm=[],dvr_mixed_momentum_imag_cm=[]),
        final=dict(potential_cm=[[],[]],kinetic_cm=[[],[]],linear_couplings_cm=[],
            dvr_hamiltonian_cm=hf.tolist(),dvr_mixed_potential_cm=[],dvr_mixed_momentum_imag_cm=[]),
        optical=dict(dvr_dipoles_au=mu.tolist(),sam_derivatives_au=[],representation='diabatic'),
        motion_partition=dict(all_quantum_modes=['lam'],harmonic_bath_modes=[],dvr_modes=['lam']),
        qualifications={k:'PASS' for k in ['fit','kinetic','dvr_basis','dvr_domain','joint_transport','joint_electronic_phase','single_counted_partition']},
        controls=dict(grid_cm=list(np.arange(24000.,27501.,10.)),sigma_cm=50.,weights=[],budgets=[0,1],
            maximum_states=10000,maximum_bytes=10**8,maximum_steps=80,checkpoint_steps=4,
            relative_l1_tolerance=1e-10,basis_relative_l1_tolerance=1e-9,partition_relative_tolerance=1e-9,
            purification_steps=40,purification_check_steps=4,purification_tolerance=1e-12))
    if version>=5:
        r['schema']=f'matrix.trinity.coupled_thermal_request.v{version}'
        r['final_curvature_policy']='retain_in_local_response'
    if version>=6:r['pes_model']='VG'
    if version in (7,8):r['state_basis']=dict(type='state_displaced',centre_rule='initial_harmonic_force_balance')
    if version==13:r['pes_model']='AS'
    if version==8:r['state_basis']['source_completion']='exact_optical_residuals'
    if harmonic:
        h0=np.zeros((1,1));hf=np.array([[25000.,70.],[70.,26000.]])
        r['initial']['dvr_hamiltonian_cm']=h0.tolist()
        r['final']['dvr_hamiltonian_cm']=hf.tolist()
        mu=np.zeros((2,3,1,1));mu[0,0,0,0]=1.;mu[1,1,0,0]=.5
        r['optical']['dvr_dipoles_au']=mu.tolist()
        r['motion_partition']=dict(all_quantum_modes=[],harmonic_bath_modes=[],dvr_modes=[])
        r['qualifications'].update({k:'NOT_APPLICABLE' for k in ('fit','dvr_basis','dvr_domain')})
    inp=tmp_path/'request.json';out=tmp_path/'result.json';inp.write_text(json.dumps(r))
    assert run(['--coupled-thermal-vibronic',str(inp),'--coupled-thermal-output',str(out),
        '--coupled-thermal-checkpoints',str(tmp_path/'cli_cache')])==0
    result=json.loads(out.read_text());assert result['status']=='basis_quadrature_and_thermal_checks_passed'
    assert result['keymaker_protocol_sha256']==resolve_keymaker_protocol(f'sati-coupled-thermal-vibronic.v{version}').sha256
    from matrix_trinity.correlated_thermal_workflow import run_correlated_thermal_workflow
    if version<6:
        unsupported=deepcopy(r);unsupported['pes_model']='VG'
        with pytest.raises(ValueError,match='VG requires v6'):
            run_correlated_thermal_workflow(unsupported)
    control=deepcopy(r);control['final']['dvr_hamiltonian_cm']=np.diag(np.diag(hf)).tolist()
    uncoupled=run_correlated_thermal_workflow(control)
    assert uncoupled['reference']['electronic_origins_cm']==result['reference']['electronic_origins_cm']
    assert np.trapezoid(abs(np.array(uncoupled['density_au2_per_cm'])-result['density_au2_per_cm']),result['wavenumbers_cm'])>1e-3
    updates=[]
    first=run_correlated_thermal_workflow(r,checkpoint_directory=tmp_path/'cache',status_callback=updates.append)
    import matrix_trinity.correlated_thermal_workflow as workflow
    def no_recomputation(*args,**kwargs):raise AssertionError('completed numerical work was recomputed')
    monkeypatch.setattr(workflow,'assemble_correlated_operators',no_recomputation)
    updates.clear()
    resumed=workflow.run_correlated_thermal_workflow(r,checkpoint_directory=tmp_path/'cache',status_callback=updates.append)
    np.testing.assert_array_equal(resumed['density_au2_per_cm'],first['density_au2_per_cm'])
    assert resumed['status']==first['status']
    assert all(x['status']=='REUSED_COMPLETED_BUDGET' for x in updates)
    # The standard KeyMaker CLI must resume the same completed calculation.
    assert run(['--coupled-thermal-vibronic',str(inp),'--coupled-thermal-output',str(out),
        '--coupled-thermal-checkpoints',str(tmp_path/'cli_cache')])==0
    assert json.loads(out.read_text())==result
