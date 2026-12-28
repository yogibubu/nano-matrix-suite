"""Independent fixed-H tests of the Huang and Oenen-inspired diagnostics."""
import hashlib,json
import numpy as np
import pytest
from matrix_numerics.spectral_preanalysis import (packet_moments,gram_diagnostics,
    krylov_measure,estimate_window_population,filtered_trial_diagnostics,screen_proxy_subspaces)


def test_packet_moments_restore_the_carrier_and_bound_an_inexact_action():
    rng=np.random.default_rng(16);a=rng.normal(size=(8,8))+1j*rng.normal(size=(8,8));h=(a+a.conj().T)/2
    v=rng.normal(size=8)+1j*rng.normal(size=8);image=h@v
    noise=1e-8*(rng.normal(size=8)+1j*rng.normal(size=8));approx=image+noise;error=np.linalg.norm(noise)
    record=packet_moments(np.vdot(v,v).real,np.vdot(approx,approx).real,np.vdot(v,approx),action_error=error,energy_offset=120.)
    actual=(h+120*np.eye(8))@v
    assert abs(record['moment1']-np.vdot(v,actual).real)<=record['moment1_error_bound']+1e-12
    assert abs(record['moment2']-np.vdot(actual,actual).real)<=record['moment2_error_bound']+1e-9


def test_full_overlap_spectrum_detects_redundant_sources_without_discarding_states():
    vectors=np.array([[1.,1.,0.],[0.,0.,1.],[0.,0.,0.]])
    report=gram_diagnostics(vectors.T@vectors)
    assert report['resolved_rank']==2 and not report['vectors_discarded']
    with pytest.raises(ValueError,match='semidefinite'):gram_diagnostics([[1,2],[2,1]])


def test_lanczos_moments_and_resolvent_overlap_match_independent_dense_results():
    rng=np.random.default_rng(21);a=rng.normal(size=(9,9));h=(a+a.T)/2
    sources=rng.normal(size=(9,2));sources=np.column_stack((sources,sources[:,0],np.zeros(9)))
    data=krylov_measure(h,sources[:,0],steps=9,maximum_bytes=1024**2)
    assert sum(data['weights'])==pytest.approx(np.linalg.norm(sources[:,0])**2)
    assert data['weights']@data['nodes']==pytest.approx(sources[:,0]@h@sources[:,0])
    z=1.2+.4j;report=filtered_trial_diagnostics(h,sources,z,steps=9,maximum_bytes=1024**2)
    filtered=np.linalg.solve(z*np.eye(9)-h,sources);expected=filtered.conj().T@filtered
    actual=np.array(report['gram_real'])+1j*np.array(report['gram_imag'])
    np.testing.assert_allclose(actual,expected,rtol=3e-13,atol=2e-13)
    assert report['overlap_diagnostics']['resolved_rank']==2
    assert max(report['shifted_solve_residuals'])<2e-13


@pytest.mark.parametrize('energies',[[0.,1.,2.,3.,4.],[0.,1.,1.,1.,4.]])
def test_window_estimate_counts_degeneracies_on_a_known_diagonal_without_target_states(energies):
    h=np.diag(energies);record=estimate_window_population(h,[.5,3.5],probes=4,steps=5,seed=12,maximum_bytes=1024**2)
    assert record['estimated_count']==pytest.approx(sum(.5<x<3.5 for x in energies),abs=2e-13)
    assert record['sampling_standard_error']<2e-13
    assert not record['completeness_certified'] and not record['basis_convergence_certified']
    with pytest.raises(MemoryError):krylov_measure(h,np.ones(5),steps=5,maximum_bytes=10)


def test_group_preselection_recovers_a_joint_resonance_weak_in_each_single_test():
    h=np.array([[10.,.01,.01],[.01,15.,-5.],[.01,-5.,15.]])
    common=dict(grid_cm=np.linspace(9.,16.,101),sigma_cm=.1,energy_tolerance_cm=1e-3,strength_tolerance=10.,maximum_bytes=1024**2)
    single=screen_proxy_subspaces(h,np.array([[1.],[0.],[0.]]),[0],[[1],[2]],**common)
    joint=screen_proxy_subspaces(h,np.array([[1.],[0.],[0.]]),[0],[[1,2]],**common)
    assert single['recommended_indices']==[0]
    assert joint['recommended_indices']==[0,1,2]
    assert not joint['accurate_states_computed'] and not joint['final_selection_modified']


def test_intensity_screen_keeps_a_dark_interaction_partner_with_a_tiny_energy_shift():
    h=np.array([[10.,.001],[.001,10.001]])
    report=screen_proxy_subspaces(h,np.array([[1.],[0.]]),[0],[[1]],grid_cm=np.linspace(9.99,10.01,301),
        sigma_cm=.0002,energy_tolerance_cm=.1,strength_tolerance=.001,maximum_bytes=1024**2)
    assert report['groups'][0]['energy_change_max_cm']<.1
    assert report['groups'][0]['strength_change_max']>.1
    assert report['recommended_indices']==[0,1]


@pytest.mark.parametrize('role',['sati','trinity'])
def test_keymaker_preanalysis_routes_use_identified_archives_and_preserve_final_criteria(tmp_path,role):
    from matrix_gui.keymaker_cli import run
    path=tmp_path/'data.npz';np.savez(path,matrix_cm=np.diag([0.,10.,20.,20.]),sources=np.eye(4)[:,:2])
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    request=dict(schema=f'matrix.{role}.spectral_preanalysis_request.v1',hamiltonian_npz=str(path),hamiltonian_sha256=digest,
        sources_npz=str(path),sources_sha256=digest,maximum_bytes=1024**2,krylov_steps=4,filter_energy_cm=[15.,2.])
    if role=='trinity':request['window_count']=dict(window_cm=[5.,25.],probes=4,krylov_steps=4,seed=3)
    source=tmp_path/'request.json';source.write_text(json.dumps(request));output=tmp_path/'result.json'
    assert run(['--spectral-preanalysis',str(source),'--spectral-preanalysis-output',str(output)])==0
    record=json.loads(output.read_text());assert len(record['keymaker_protocol_sha256'])==64
    assert record['source_moments'][1]['moment1']==pytest.approx(10.)
    assert not record['spectrum_qualified'] and not record['basis_convergence_certified']
    if role=='trinity':assert record['window_population']['estimated_count']==pytest.approx(3.)
    else:
        request['window_count']=dict(window_cm=[5.,25.],probes=4,krylov_steps=4,seed=3)
        source.write_text(json.dumps(request));assert run(['--spectral-preanalysis',str(source),'--spectral-preanalysis-output',str(output)])==2
    request['hamiltonian_sha256']='0'*64;source.write_text(json.dumps(request))
    assert run(['--spectral-preanalysis',str(source),'--spectral-preanalysis-output',str(output)])==2


def test_keymaker_reuses_identified_tensor_packet_contractions_without_another_h_action(tmp_path):
    from matrix_gui.keymaker_cli import run
    request=dict(schema='matrix.sati.spectral_preanalysis_request.v1',operator_sha256='1'*64,
        packet_contractions=dict(source_norm2=2.,image_norm2=50.,cross_real_imag=[10.,0.],action_error=1e-9,energy_offset=5.))
    source=tmp_path/'packet.json';source.write_text(json.dumps(request));output=tmp_path/'result.json'
    assert run(['--spectral-preanalysis',str(source),'--spectral-preanalysis-output',str(output)])==0
    record=json.loads(output.read_text())
    assert record['moments']['moment0']==2. and record['moments']['moment1']==20.
    assert record['moments']['moment2']==200.
    assert record['normalized_trial_overlap']['resolved_rank']==1
    assert not record['physical_operators_modified']


def test_proxy_pruning_is_available_through_the_standard_sati_owner_without_changing_the_artifact(tmp_path):
    from matrix_trinity.vibronic_spectral_preanalysis import run_spectral_preanalysis
    p=tmp_path/'proxy.npz';np.savez(p,matrix_cm=np.array([[10.,.001],[.001,10.001]]),sources=np.array([[1.],[0.]]))
    digest=hashlib.sha256(p.read_bytes()).hexdigest()
    request=dict(schema='matrix.sati.spectral_preanalysis_request.v1',hamiltonian_npz=str(p),hamiltonian_sha256=digest,
        sources_npz=str(p),sources_sha256=digest,maximum_bytes=1024**2,
        proxy_screening=dict(initial_indices=[0],candidate_groups=[[1]],grid_cm=np.linspace(9.99,10.01,301).tolist(),
            sigma_cm=.0002,energy_tolerance_cm=.1,strength_tolerance=.001))
    record=run_spectral_preanalysis(request)
    assert record['proxy_preselection']['recommended_indices']==[0,1]
    assert not record['proxy_preselection']['final_selection_modified']
    assert hashlib.sha256(p.read_bytes()).hexdigest()==digest
