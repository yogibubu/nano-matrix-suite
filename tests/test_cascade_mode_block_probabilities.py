"""Independent checks of selected-support coherent probability replay."""
import importlib
from pathlib import Path

import numpy as np


def helper(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'benchmarks/mode_blocks'))
    return importlib.import_module('verify_cascade_probabilities')


def case():
    from matrix_trinity.mode_blocks import VibrationalModePartition
    h=np.array([[1000.,20.],[20.,1010.]])
    energies,c=np.linalg.eigh(h)
    ref=dict(states=np.array([[0,0],[1,0],[0,1]]),frequencies_cm=np.array([1000.,1010.]),
        energies_cm=np.r_[0.,energies],zero_point_cm=1005.,block_count=1,
        indices_0=np.array([1,2]),h_0=h,c_0=c)
    partition=VibrationalModePartition(2,diagonal_modes=(0,),harmonic_modes=(1,))
    bare=np.zeros((6,3,3))
    for component in range(6):
        bare[component]=np.array([[0.,1.+component,.3],[1.+component,0.,.1],[.3,.1,0.]])*.01
    return ref,partition,bare


def test_sparse_resonant_bridge_preserves_coherent_probabilities(monkeypatch):
    api=helper(monkeypatch)
    ref,partition,bare=case()
    c=api.reference_columns(ref)
    amplitudes=np.array([c.conj().T@(b@c[:,2].toarray().ravel()) for b in bare]).T
    lower=np.array([0,1]);gaps=ref['energies_cm'][2]-ref['energies_cm'][lower]
    rates=api.EINSTEIN_PER_CM3_AU2*gaps[None,:]**3*np.sum(abs(amplitudes[lower].reshape(2,2,3))**2,axis=2).T
    acquired={2:(lower,rates)}
    kept,energies,_,removed,bridges=api.model_columns(ref,partition,bridge_ratio=0.)
    assert not removed and len(bridges)==1
    report,_=api.evaluate(kept,energies,bare,acquired)
    assert report['verified_sources']==1
    assert max(report['maximum_rate_L1'])<1e-12
    cut,energies,_,removed,_=api.model_columns(ref,partition)
    assert len(removed)==1
    report,_=api.evaluate(cut,energies,bare,acquired)
    assert max(report['maximum_rate_L1'])>.01


def test_missing_complex_property_rows_are_not_assumed_zero(monkeypatch):
    api=helper(monkeypatch)
    ref,_,bare=case()
    bare[:,0,1]=bare[:,1,0]=np.nan
    report,rates=api.evaluate(api.reference_columns(ref),ref['energies_cm'],bare,
        {2:(np.array([0,1]),np.ones((2,2)))})
    assert report['verified_sources']==0
    assert report['missing_transition_rows']>0
    assert not rates


def test_cascade_replay_conserves_energy_and_keeps_unknown_sources(monkeypatch):
    helper(monkeypatch)
    propagate=importlib.import_module('replay_verified_cascade').propagate
    energies=np.array([0.,1000.,2000.]);initial=np.array([0.,0.,1.]);edges=np.arange(0.,2100.,100.)
    rates={2:(np.array([0,1]),np.array([[1.,1.],[.5,1.5]])),
           1:(np.array([0]),np.array([[2.],[4.]]))}
    complete=propagate(energies,initial,rates,edges)
    np.testing.assert_allclose(complete['photon_yields'].sum(axis=1),[1.5,1.75])
    np.testing.assert_allclose(complete['terminal'].sum(axis=1),1.)
    np.testing.assert_allclose([r['mean_time_until_terminal_or_unresolved_s'] for r in complete['summary']],[.75,.6875])
    boundary=propagate(energies,initial,{2:rates[2]},edges)
    np.testing.assert_allclose(boundary['frontier'].sum(axis=1),[.5,.75])
    np.testing.assert_allclose(boundary['emitted_energy_histogram_cm'].sum(axis=1),[1500.,1250.])
    for row in boundary['summary']:assert abs(row['energy_conservation_error_cm'])<1e-10
    empty=propagate(energies,initial,{},edges)
    np.testing.assert_allclose(empty['frontier'].sum(axis=1),1.)
    assert empty['line_flow'].shape==(2,0)


def test_targeted_native_factory_keeps_complete_resonance_exclusions(monkeypatch,tmp_path):
    helper(monkeypatch)
    factory=importlib.import_module('extend_cached_cascade').native_provider
    from matrix_gf.harmonic import CM_PER_HARTREE
    from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
    from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input, solve_sonic_gvpt2
    from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives
    from matrix_trinity.native_resonant_property import NativeResonantProperty
    w=np.array([1000.,2010.]);c=np.zeros((2,)*3);c[0,0,1]=c[0,1,0]=c[1,0,0]=60.
    q=np.zeros((2,)*4);d1=np.array([[1.,.4],[0.,.2],[.1,0.]])
    d2=np.ones((3,2,2))*.02;d3=np.ones((3,2,2,2))*.001
    (tmp_path/'inputs').mkdir()
    np.savez(tmp_path/'inputs/field.npz',frequencies_cm=w,cubic_cm=c,semidiagonal_quartic_cm=q)
    np.savez(tmp_path/'inputs/dipole.npz',D1=d1,D2=d2,D3_repeated_model=d3)
    field=SonicVPT2Input(np.diag(w/CM_PER_HARTREE),c/CM_PER_HARTREE,q/CM_PER_HARTREE,
        np.diag(w/(HESSIAN_EIGENVALUE_TO_CM**2/CM_PER_HARTREE)),np.zeros_like(c),np.zeros_like(q),0.,quartic_coverage='semidiagonal')
    full=solve_sonic_gvpt2(field,max_quanta=2,resonance_policy='gdv')
    assert full.blocks
    from matrix_trinity.gvpt2_operator import property_fermi_partition
    partition=property_fermi_partition(full,field)
    reference=dict(states=np.array(full.states),frequencies_cm=w,block_count=len(full.blocks),
        virtual_fermi_shifts=np.asarray(partition['fermi_shifts'],dtype=int),
        virtual_fermi_zero_cm=partition['fermi_numerical_zero_cm'])
    for i,b in enumerate(full.blocks):
        reference[f'indices_{i}']=b['indices'];reference[f'h_{i}']=b['hamiltonian_cm']
    targeted=factory(tmp_path,reference)
    joint=SonicPropertyDerivatives(np.concatenate((d1,d1)),np.concatenate((d2,np.zeros_like(d2))),
        np.concatenate((d3,np.zeros_like(d3))))
    complete=NativeResonantProperty.from_gvpt2(full,field,joint)
    initial=np.array([[0,0],[1,0],[0,1]]);final=np.array([[0,1],[1,1],[2,0]])
    np.testing.assert_allclose(targeted.moments(initial,final),complete.moments(initial,final),atol=1e-13)
    from concurrent.futures import ThreadPoolExecutor
    batches=importlib.import_module('extend_cached_cascade').native_pair_batches
    states=np.vstack((initial,final));pairs=np.tile(np.array([[0,3],[1,4],[2,5]]),(12,1))
    targeted.moment_cache_bytes=0
    expected=np.tile(complete.moments(initial,final),(12,1,1))
    for workers in (4,8):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            computed=list(batches(targeted,states,pairs,pool,workers))
        np.testing.assert_array_equal(np.concatenate([p for p,v in computed]),pairs)
        np.testing.assert_allclose(np.concatenate([v for p,v in computed]),expected,atol=1e-13)



def test_cost_priority_counts_hermitian_pairs_and_preserves_complete_coverage(monkeypatch):
    helper(monkeypatch)
    api=importlib.import_module('extend_cached_cascade')
    from scipy.sparse import eye
    known=np.zeros((4,4),bool)
    assert api.missing_pair_count(known,np.array([0,1,2]),np.array([1,2]))==5
    known[0,2]=known[2,0]=True
    assert api.missing_pair_count(known,np.array([0,1,2]),np.array([1,2]))==4
    known[:]=False
    frontier=np.array([0.,.4,.3,.6]);energies=np.arange(4.)
    ranked,_=api.cost_ranked_frontier(frontier,{},eye(4,format='csc'),energies,known,10,True,{})
    assert ranked[0]==1  # .4/(1+1) exceeds .6/(1+3).
    ranked,_=api.cost_ranked_frontier(frontier,{},eye(4,format='csc'),energies,known,1,True,{})
    assert ranked==[1]
    ranked,_=api.cost_ranked_frontier(frontier,{},eye(4,format='csc'),energies,known,10,False,{})
    assert ranked==[]  # An unknown row cannot become a cache-only source.
    known[:,3]=known[3,:]=True
    ranked,_=api.cost_ranked_frontier(frontier,{},eye(4,format='csc'),energies,known,0,False,{})
    assert ranked==[3]
