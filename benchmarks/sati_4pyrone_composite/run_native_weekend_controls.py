#!/usr/bin/env python3
"""Frozen-field basis and initial-state controls using general native-PES owners.

The largest Hamiltonian is acquired once per surface; all smaller spaces
are exact principal submatrices at the same quadrature order.
"""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import socket
import sys
import time

import numpy as np
from scipy.linalg import eigh
from scipy.sparse import save_npz,load_npz
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from composite_frequency_fgr_proxy import RESULTS,S0_FCHK,T1_FCHK,aligned_model_inputs
from run_wang_landau_fgr import json_safe
from matrix_architect.native_pic_field import load_native_pic_field
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_sentinel.quantum_importance import sample_integer_occupation_paired_difference
from matrix_trinity.native_pes_hamiltonian import build_native_modal_hamiltonian
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR
from matrix_trinity.vibronic_sparse import SparseVibrationalHamiltonian,SparseSpectatorObservable
from matrix_trinity.vibronic_spectral_cache import acquire_gaussian_spectrum,save_gaussian_spectrum
from matrix_trinity.vibronic_variational import FiniteVibrationalStates,embed_variational_states


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-campaign',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--pilot',type=Path,required=True)
    p.add_argument('--samples-per-replica',type=int,default=1024)
    a=p.parse_args()
    if socket.gethostname().split('.')[0]!='oracle':raise RuntimeError('Oracle required')
    resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
    a.output.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    def write(name,data):
        path=a.output/name;temporary=path.with_suffix(path.suffix+'.tmp')
        temporary.write_text(json.dumps(json_safe(data),indent=2,allow_nan=False)+'\n');temporary.replace(path)
    manifest=json.loads((a.source_campaign/'zaff4-final-refinement1/paper-models/manifest.json').read_text())
    selected={row['state']:row for row in manifest['states']};frames={}
    modes={'S0':np.array([19,21,22]),'T1':np.array([9,18,22])}
    for state,rel in [('S0','final/S0'),('T1','T1-final/T1')]:
        with np.load(a.source_campaign/'zaff4-final-refinement1'/rel/'one-dimensional/frame.npz',allow_pickle=False) as d:
            frames[state]={k:d[k] for k in ('reference_angstrom','displacements_angstrom','frequencies_cm')}
    def build(state,quadrature,shell,edge):
        path=Path(selected[state]['field'])
        if hashlib.sha256(path.read_bytes()).hexdigest()!=selected[state]['field_sha256']:
            raise ValueError('Frozen potential identity mismatch')
        field=load_native_pic_field(path);frame=frames[state];origin=field.energy(frame['reference_angstrom'])
        def potential(q):
            xyz=frame['reference_angstrom']+np.einsum('pm,mac->pac',q,frame['displacements_angstrom'][modes[state]])
            return (field.energies(xyz,batch_size=32)-origin)*CM_PER_HARTREE
        def progress(data):
            if data['acquired_points']%2048==0 or data['acquired_points']==data['total_points']:
                write(state+'-acquisition-progress.json',data);print(state,data,flush=True)
        h=build_native_modal_hamiltonian(frame['frequencies_cm'][modes[state]],potential,
            potential_identifier=selected[state]['field_sha256'],maximum_total_quanta=shell,
            maximum_harmonic_energy_cm=edge,quadrature_points=quadrature,maximum_states=8000,
            maximum_workspace_bytes=64*1024**3,maximum_grid_points=1000000,batch_size=128,progress=progress)
        save_npz(a.output/(state+'-superset-matrix.npz'),h.matrix_cm)
        np.savez_compressed(a.output/(state+'-superset-basis.npz'),basis=h.basis,frequencies_cm=h.frequencies_cm)
        write(state+'-superset-hamiltonian.json',h.diagnostics)
        return h
    t1=build('T1',32,14,100000.)
    initial_controls=[];initial=None
    for shell in (10,12,14):
        keep=t1.basis.sum(axis=1)<=shell
        energies,vectors=eigh(t1.matrix_cm[keep][:,keep].toarray(),subset_by_index=(0,3),driver='evr')
        vacuum=np.flatnonzero(np.all(t1.basis[keep]==0,axis=1))[0]
        if vectors[vacuum,0]<0:vectors[:,0]*=-1
        project=t1.basis[keep].sum(axis=1)<=8;retained=float(np.sum(vectors[project,0]**2))
        initial_controls.append(dict(shell=shell,energies_cm=energies,projection_shell=8,projection_retained_norm=retained))
        if shell==14:
            if 1-retained>1e-6:raise ValueError('Initial HO projection loss exceeds 1e-6')
            initial=FiniteVibrationalStates(t1.basis[keep][project],energies[:1],vectors[project,:1]/np.sqrt(retained),
                t1.frequencies_cm,dict(t1.diagnostics,projection_retained_norm=retained))
    old=a.source_campaign/'zaff4-native-fgr1/core-3d'
    with np.load(old/'T1-basis.npz',allow_pickle=False) as d:old_basis=d['basis']
    old_h=load_npz(old/'T1-matrix.npz');lookup={tuple(row):i for i,row in enumerate(t1.basis)}
    ix=np.array([lookup[tuple(row)] for row in old_basis])
    delta=t1.matrix_cm[ix][:,ix]-old_h
    old_ground=eigh(old_h.toarray(),subset_by_index=(0,0),eigvals_only=True)[0]
    write('initial-state-controls.json',dict(cases=initial_controls,old_quadrature=24,new_quadrature=32,
        old_shell10_energy_cm=old_ground,new_shell10_energy_cm=initial_controls[0]['energies_cm'][0],
        maximum_shell10_matrix_element_change_cm=float(np.max(abs(delta.data),initial=0)),
        fields=selected,initial_modes_1based=modes['T1']+1))
    np.savez_compressed(a.output/'T1-initial.npz',basis=initial.basis,energies_cm=initial.energies_cm,
        eigenvectors=initial.eigenvectors,frequencies_cm=initial.frequencies_cm,
        diagnostics_json=np.array(json.dumps(json_safe(initial.diagnostics))))
    del t1
    s0=build('S0',48,40,50000.)
    s,t=map(read_gaussian_fchk,(S0_FCHK,T1_FCHK));j,k,*_=aligned_model_inputs(s,t)
    gap=json.loads((RESULTS/'t1_local_s0_add19_E30k_1k_seed831711.json').read_text())['electronic_gap_cm-1']
    model=HarmonicVibronicModel(s.harmonic_frequencies_cm,t.harmonic_frequencies_cm,j,
        np.sqrt(t.harmonic_frequencies_cm)*k,gap,np.zeros(3),np.zeros((3,27)))
    initial=embed_variational_states(initial,t.harmonic_frequencies_cm,modes['T1'])
    providers=[];levels=[]
    try:
        for edge in (42000,46000,50000):
            directory=a.output/('S0-E'+str(edge));directory.mkdir()
            keep=s0.basis@s0.frequencies_cm<=edge+1e-10
            info=dict(s0.diagnostics,maximum_harmonic_energy_cm=float(edge),basis_size=int(keep.sum()),
                parent_hamiltonian_sha256=s0.fingerprint,principal_submatrix_of_common_quadrature=True)
            h=SparseVibrationalHamiltonian(s0.basis[keep],s0.frequencies_cm,s0.matrix_cm[keep][:,keep],info)
            save_npz(directory/'matrix.npz',h.matrix_cm)
            np.savez_compressed(directory/'basis.npz',basis=h.basis,frequencies_cm=h.frequencies_cm)
            (directory/'hamiltonian.json').write_text(json.dumps(json_safe(info),indent=2)+'\n')
            levels.append(dict(bound_cm=edge,basis_size=len(h.basis),lowest_levels_cm=eigh(h.matrix_cm.toarray(),subset_by_index=(0,11),eigvals_only=True)))
            spectrum=acquire_gaussian_spectrum(h,target_max_cm=abs(gap)+initial.energies_cm[0],
                gaussian_sigma_cm=50/(2*np.sqrt(2*np.log(2))),tolerance_per_strength=1e-18,workers=4,
                maximum_workspace_bytes=64*1024**3)
            save_gaussian_spectrum(spectrum,directory/'prepared-spectrum')
            providers.append(SparseSpectatorObservable(model,initial,h,modes['S0'],[46.6/CM_PER_HARTREE,0,0],
                gaussian_sigma_cm=50/(2*np.sqrt(2*np.log(2))),matrix_zero_tolerance=1e-5,workers=4,
                maximum_harmonic_pairs=25000000,maximum_grid_entries=512000000,maximum_moment_grid_entries=8000000,
                cache_gaussian_components=True,prepared_spectrum=spectrum,persistent_cache_path=directory/'observables.sqlite'))
            write('final-basis-level-controls.json',dict(cases=levels,quadrature=48,initial_controls=initial_controls))
        pilot=json.loads(a.pilot.read_text());pd=pilot['importance']['diagnostics']
        means=np.maximum(pilot['importance']['estimates']['expanded']['weighted_occupation_means'],.02)
        defensive=np.maximum(pd['defensive_means'],means)
        for left,right,seed in [(0,1,20391024),(1,2,20401024)]:
            if seed==pd['seed']:raise ValueError('Independent production seed required')
            sampled=sample_integer_occupation_paired_difference(providers[left].frequencies_cm,np.zeros((24,24)),
                reference_observable=providers[left].anharmonic,expanded_observable=providers[right].anharmonic,
                proposal_means=means,defensive_means=defensive,defensive_fraction=.3,max_total_quanta=45,
                energy_max_cm=50000.,samples_per_replica=a.samples_per_replica,replicas=8,batch_size=8,seed=seed)
            rates={}
            for label,key in [('reference','reference'),('expanded','expanded')]:
                e=sampled['estimates'][key];rates[label]=dict(rate_s_1=e['mean']*GOLDEN_RULE_FACTOR,
                    sampling_standard_error_s_1=max(e['standard_error'],e['iid_standard_error'])*GOLDEN_RULE_FACTOR)
            change=sampled['difference']
            write('basis-rate-'+str((42000,46000,50000)[left])+'-'+str((42000,46000,50000)[right])+'.json',
                dict(rates=rates,change_s_1=change['mean']*GOLDEN_RULE_FACTOR,
                    change_sampling_standard_error_s_1=max(change['standard_error'],change['iid_standard_error'])*GOLDEN_RULE_FACTOR,
                    importance=sampled,proposal_transfer_used=True,proposal_sha256=hashlib.sha256(a.pilot.read_bytes()).hexdigest(),
                    diagnostics=[providers[left].diagnostics,providers[right].diagnostics],
                    full_molecular_rate_converged=False,memory_gib=128,execution_host=socket.gethostname()))
        write('complete.json',dict(completed=True,elapsed_seconds=time.monotonic()-started,fields=selected,
            physical_potentials_modified=False,all_mode_convergence_claimed=False,memory_gib=128))
    finally:
        for provider in providers:provider.close()


if __name__=='__main__':
    with threadpool_limits(limits=4):main()
