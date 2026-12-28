#!/usr/bin/env python3
"""Matched reduced-space comparison of the archived quartic and frozen ZAFF PES.

Orchestration only: Hamiltonians, spectra and occupation sums use general owners.
The unbounded T1 quartic uses its archived explicit-box local initial state.
"""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import socket
import shutil
import sqlite3
import sys
import time

import numpy as np
from scipy.linalg import eigh
from scipy.sparse import load_npz, save_npz
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in (ROOT/'packages').glob('*/src')]
from composite_frequency_fgr_proxy import RESULTS, S0_FCHK, T1_FCHK, B3_T1_FCHK, aligned_model_inputs
from run_variational_overlaps import projected_field
from run_wang_landau_fgr import json_safe
from matrix_architect.native_pic_field import load_native_pic_field
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_sentinel.quantum_importance import sample_integer_occupation_paired_difference
from matrix_trinity.vibronic_active_audit import restrict_modal_field
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
from matrix_trinity.vibronic_local_states import truncate_local_ground_state_projection, solve_local_quartic_ground_state
from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR
from matrix_trinity.vibronic_sparse import SparseVibrationalHamiltonian, SparseSpectatorObservable, build_sparse_quartic_hamiltonian
from matrix_trinity.vibronic_spectral_cache import acquire_gaussian_spectrum, load_gaussian_spectrum, save_gaussian_spectrum
from matrix_trinity.vibronic_variational import FiniteVibrationalStates, embed_variational_states
from matrix_trinity.vibronic_vpt2 import SAMVPT2Field


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--native-directory', type=Path, required=True)
    parser.add_argument('--native-spectrum', type=Path, required=True)
    parser.add_argument('--proposal-from', type=Path, required=True)
    parser.add_argument('--cuts-from', type=Path)
    parser.add_argument('--paired-pilot', type=Path)
    parser.add_argument('--proposal-observable',choices=('expanded','reference','absolute_change'),default='expanded')
    parser.add_argument('--samples-per-replica', type=int, default=128)
    parser.add_argument('--seed', type=int, default=20341024)
    args = parser.parse_args()
    if socket.gethostname().split('.')[0] != 'oracle':
        raise RuntimeError('Numerical comparison requires Oracle')
    resource.setrlimit(resource.RLIMIT_AS, (128*1024**3,)*2)
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    def write(name, value):
        (args.output/name).write_text(json.dumps(json_safe(value), indent=2, allow_nan=False)+'\n')
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    s0, t1, b3t1 = map(read_gaussian_fchk, (S0_FCHK, T1_FCHK, B3_T1_FCHK))
    modes = {'S0': np.array([19,21,22]), 'T1': np.array([9,18,22])}
    manifest = json.loads((args.campaign/'zaff4-final-refinement1/paper-models/manifest.json').read_text())
    selected = {row['state']: row for row in manifest['states']}
    qff_path = RESULTS/'s0_active19_20_22_23_portable_field.npz'
    with np.load(qff_path, allow_pickle=False) as data:
        whole = SAMVPT2Field(**{k: data[k].item() if data[k].ndim == 0 else data[k]
                              for k in data.files if k != 'field_sha256'})
    quartic = {'S0': restrict_modal_field(whole, np.array([1,2,3]))}
    tlog = B3_T1_FCHK.with_suffix('.log')
    quartic['T1'], transport = projected_field(b3t1, t1, tlog, modes['T1'])
    frames = {}
    cuts = {}
    ray_reports = []
    if args.cuts_from is not None:
        cached=json.loads((args.cuts_from/'potential-comparison.json').read_text())
        if (cached['quartic_source_sha256'] != {'S0':sha(qff_path),'T1_log':sha(tlog)}
                or any(cached['native_fields'][state]['field_sha256'] != selected[state]['field_sha256'] for state in selected)):
            raise ValueError('Cached cuts use different potential sources')
    for state, rel in [('S0','final/S0'), ('T1','T1-final/T1')]:
        with np.load(args.campaign/'zaff4-final-refinement1'/rel/'one-dimensional/frame.npz', allow_pickle=False) as data:
            frames[state] = {k: data[k] for k in data.files}
        frame = frames[state]
        if not np.array_equal(quartic[state].frequencies_cm, frame['frequencies_cm'][modes[state]]):
            raise ValueError('Quartic and native modes/frequencies differ')
        path = Path(selected[state]['field'])
        if sha(path) != selected[state]['field_sha256']:
            raise ValueError('Frozen field checksum mismatch')
        if args.cuts_from is not None:
            continue
        native = load_native_pic_field(path)
        origin = native.energy(frame['reference_angstrom'])
        directions = np.vstack([np.eye(3), [1,1,0], [1,0,1], [0,1,1],
                                [-.55234231,.54324014,-.63230382]])
        directions /= np.linalg.norm(directions, axis=1)[:,None]
        radius = np.linspace(-6,6,97)
        coordinates = (directions[:,None,:]*radius[None,:,None]).reshape(-1,3)
        xyz = frame['reference_angstrom']+np.einsum('pm,mac->pac', coordinates,
                                                  frame['displacements_angstrom'][modes[state]])
        native_values = (native.energies(xyz,batch_size=32)-origin)*CM_PER_HARTREE
        f = quartic[state]
        harmonic = .5*np.sum(f.frequencies_cm*coordinates**2,axis=1)
        polynomial = (harmonic+np.einsum('ijk,pi,pj,pk->p',f.cubic_cm,coordinates,coordinates,coordinates)/6
                      +np.einsum('ijkl,pi,pj,pk,pl->p',f.quartic_cm,coordinates,coordinates,coordinates,coordinates)/24
                      +f.constant_shift_cm)
        for name,value in [('radius',radius),('directions',directions),('quartic',polynomial.reshape(len(directions),-1)),
                           ('native',native_values.reshape(len(directions),-1)),('harmonic',harmonic.reshape(len(directions),-1))]:
            cuts[state+'_'+name]=value
        for direction in directions:
            c2=float(.5*np.sum(f.frequencies_cm*direction**2))
            c3=float(np.einsum('ijk,i,j,k',f.cubic_cm,direction,direction,direction)/6)
            c4=float(np.einsum('ijkl,i,j,k,l',f.quartic_cm,direction,direction,direction,direction)/24)
            ray_reports.append(dict(state=state,direction=direction,c2_cm=c2,c3_cm=c3,c4_cm=c4,
                                    quartic_unbounded_on_ray=c4<0))
        del native
        print('Potential cuts completed',state,flush=True)
    if args.cuts_from is not None:
        for name in ('potential-cuts.npz','potential-comparison.json'):
            shutil.copyfile(args.cuts_from/name,args.output/name)
    else:
        np.savez_compressed(args.output/'potential-cuts.npz',**cuts)
        write('potential-comparison.json',dict(rays=ray_reports,coordinate_domain='signed dimensionless radius [-6,6]',
            geometry='same linear Cartesian revDSD modal embedding',source_transport=transport,
            quartic_source_sha256={'S0':sha(qff_path),'T1_log':sha(tlog)},native_fields=selected,
            finite_cuts_are_not_global_minima_certificate=True))
    # Archived initial quartic: never diagonalize its globally unbounded HO matrix.
    local_path=RESULTS/'t1_local_10_19_23_L6_grid47_ho12.npz'
    with np.load(local_path,allow_pickle=False) as data:
        fingerprint=hashlib.sha256(quartic['T1'].cubic_cm.tobytes()+quartic['T1'].quartic_cm.tobytes()
                                   +quartic['T1'].frequencies_cm.tobytes()).hexdigest()
        archived_fingerprint=str(data['field_sha256'])
        old=FiniteVibrationalStates(data['basis'],data['energies_cm'],data['eigenvectors'],data['frequencies_cm'],
                                   json.loads(str(data['diagnostics_json'])))
    if archived_fingerprint != fingerprint:
        # Reproduce the declared old box, never silently waive a checksum mismatch.
        reusable=args.cuts_from/'reproduced-quartic-T1-initial.npz' if args.cuts_from else None
        if reusable is not None and reusable.exists():
            with np.load(reusable,allow_pickle=False) as data:
                if str(data['field_sha256']) != fingerprint:
                    raise ValueError('Cached reproduced state uses another reconstructed field')
                reproduced=FiniteVibrationalStates(data['basis'],data['energies_cm'],data['eigenvectors'],
                    data['frequencies_cm'],json.loads(str(data['diagnostics_json'])))
        else:
            reproduced=solve_local_quartic_ground_state(quartic['T1'],half_width=6.,grid_points=47,
                        maximum_total_quanta=12,workers=4)
        energy_error=float(abs(reproduced.energies_cm[0]-old.energies_cm[0]))
        overlap_loss=float(max(0.,1-abs(reproduced.eigenvectors[:,0]@old.eigenvectors[:,0])**2))
        evidence=dict(archived_fingerprint=archived_fingerprint,reconstructed_fingerprint=fingerprint,
                      energy_difference_cm=energy_error,squared_overlap_loss=overlap_loss,
                      same_declared_box_grid_and_projection=True)
        write('local-state-reproduction.json',evidence)
        if energy_error>1e-6 or overlap_loss>1e-8:
            raise ValueError('Archived local state is not reproduced by the reconstructed source model')
        old=reproduced
        np.savez_compressed(args.output/'reproduced-quartic-T1-initial.npz',basis=old.basis,
            energies_cm=old.energies_cm,eigenvectors=old.eigenvectors,frequencies_cm=old.frequencies_cm,
            diagnostics_json=np.array(json.dumps(json_safe(old.diagnostics))),field_sha256=np.array(fingerprint))
    old=truncate_local_ground_state_projection(old,8)
    with np.load(args.native_directory/'T1-initial.npz',allow_pickle=False) as data:
        new=FiniteVibrationalStates(data['basis'],data['energies_cm'],data['eigenvectors'],data['frequencies_cm'],
                                   json.loads(str(data['diagnostics_json'])))
    if (new.diagnostics.get('potential_identifier') != selected['T1']['field_sha256']
            or new.diagnostics.get('projection_retained_norm',0) < 1-1e-6):
        raise ValueError('Native initial-state identity or projection norm mismatch')
    if (set(map(tuple,old.basis)) != set(map(tuple,new.basis))
            or not np.array_equal(old.frequencies_cm,new.frequencies_cm)):
        raise ValueError('Initial projections must use the same HO occupation set')
    initial_lookup={tuple(row):i for i,row in enumerate(new.basis)}
    initial_reorder=np.array([initial_lookup[tuple(row)] for row in old.basis])
    native_info=json.loads((args.native_directory/'S0-hamiltonian.json').read_text())
    if native_info['potential_identifier']!=selected['S0']['field_sha256']:
        raise ValueError('Native final Hamiltonian uses another frozen field')
    with np.load(args.native_directory/'S0-basis.npz',allow_pickle=False) as data:
        native_h=SparseVibrationalHamiltonian(data['basis'],data['frequencies_cm'],
                     load_npz(args.native_directory/'S0-matrix.npz'),native_info)
    poly_h=build_sparse_quartic_hamiltonian(quartic['S0'],maximum_total_quanta=native_info['maximum_total_quanta'],
             maximum_harmonic_energy_cm=native_info['maximum_harmonic_energy_cm'],maximum_states=6000,
             maximum_sparse_bytes=1024**3)
    if not np.array_equal(poly_h.frequencies_cm,native_h.frequencies_cm):
        raise ValueError('Final HO frequencies differ')
    if set(map(tuple,poly_h.basis))!=set(map(tuple,native_h.basis)):
        raise ValueError('Final models must use identical HO occupation sets')
    lookup={tuple(row):i for i,row in enumerate(native_h.basis)}
    reorder=np.array([lookup[tuple(row)] for row in poly_h.basis])
    e_poly,v_poly=eigh(poly_h.matrix_cm.toarray(),subset_by_index=(0,11),driver='evr')
    e_native,v_native=eigh(native_h.matrix_cm.toarray(),subset_by_index=(0,11),driver='evr')
    overlaps=abs(v_poly.T@v_native[reorder])**2
    write('levels-comparison.json',dict(initial_quartic_energy_cm=old.energies_cm[0],
        initial_native_energy_cm=new.energies_cm[0],initial_squared_overlap=float(abs(old.eigenvectors[:,0]@new.eigenvectors[initial_reorder,0])**2),
        initial_quartic_diagnostics=old.diagnostics,initial_native_diagnostics=new.diagnostics,
        archived_initial_quartic_state_sha256=sha(local_path),
        initial_quartic_state_sha256=sha(args.output/'reproduced-quartic-T1-initial.npz')
            if (args.output/'reproduced-quartic-T1-initial.npz').exists() else sha(local_path),
        reconstructed_quartic_T1_fingerprint=fingerprint,S0_quartic_levels_cm=e_poly,S0_native_levels_cm=e_native,
        S0_squared_overlap_matrix=overlaps,S0_basis_size=len(poly_h.basis),
        S0_quartic_diagnostics=poly_h.diagnostics,S0_native_diagnostics=native_h.diagnostics,
        levels_basis_convergence_claimed=False))
    print('Level comparison completed',flush=True)
    sigma=50/(2*np.sqrt(2*np.log(2)))
    gap=json.loads((RESULTS/'t1_local_s0_add19_E30k_1k_seed831711.json').read_text())['electronic_gap_cm-1']
    if args.paired_pilot is not None:
        poly_spectrum=load_gaussian_spectrum(args.paired_pilot/'quartic-prepared-spectrum')
        if poly_spectrum.hamiltonian_sha256 != poly_h.fingerprint:
            raise ValueError('Cached quartic spectrum belongs to another Hamiltonian')
    else:
        poly_spectrum=acquire_gaussian_spectrum(poly_h,
                target_max_cm=abs(gap)+max(old.energies_cm[0],new.energies_cm[0]),
                gaussian_sigma_cm=sigma,tolerance_per_strength=1e-18,workers=4,maximum_workspace_bytes=64*1024**3)
    spectra=[poly_spectrum,load_gaussian_spectrum(args.native_spectrum)]
    save_gaussian_spectrum(spectra[0],args.output/'quartic-prepared-spectrum')
    save_npz(args.output/'quartic-S0-matrix.npz',poly_h.matrix_cm)
    j,k,*_=aligned_model_inputs(s0,t1)
    model=HarmonicVibronicModel(s0.harmonic_frequencies_cm,t1.harmonic_frequencies_cm,j,
        np.sqrt(t1.harmonic_frequencies_cm)*k,gap,np.zeros(3),np.zeros((3,27)))
    pilot=json.loads(args.proposal_from.read_text())
    if args.seed==pilot['importance']['diagnostics']['seed']:
        raise ValueError('Independent production seed required')
    pd=pilot['importance']['diagnostics']
    means=np.asarray(pilot['importance']['estimates'][args.proposal_observable]['weighted_occupation_means'])
    # Broaden the trained native proposal using its previous envelope for both models.
    means=np.maximum(means,.02)
    defensive=np.maximum(pd['defensive_means'],np.maximum(pd['proposal_means'],means))
    providers=[]
    try:
        for label,state,h,spectrum in zip(('quartic','native'),(old,new),(poly_h,native_h),spectra):
            provider=SparseSpectatorObservable(model,embed_variational_states(state,t1.harmonic_frequencies_cm,modes['T1']),
                h,modes['S0'],[46.6/CM_PER_HARTREE,0,0],gaussian_sigma_cm=sigma,matrix_zero_tolerance=1e-5,
                workers=4,maximum_harmonic_pairs=25000000,maximum_grid_entries=512000000,
                maximum_moment_grid_entries=8000000,cache_gaussian_components=True,
                prepared_spectrum=spectrum,persistent_cache_path=args.output/(label+'-observables.sqlite'))
            providers.append(provider)
        if not np.array_equal(providers[0].frequencies_cm,providers[1].frequencies_cm):
            raise ValueError('Spectator domains differ')
        known={};known_evidence=None
        if args.paired_pilot is not None:
            training=json.loads((args.paired_pilot/'result.json').read_text())
            keys=[p.persistent_model_key for p in providers]
            if (keys != [d['persistent_model_key'] for d in training['diagnostics']]
                    or args.seed==training['importance']['diagnostics']['seed']):
                raise ValueError('Paired support needs identical models and a disjoint production seed')
            tables=[]
            for label,key in zip(('quartic','native'),keys):
                path=(args.paired_pilot/(label+'-observables.sqlite')).resolve()
                with sqlite3.connect('file:'+str(path)+'?mode=ro',uri=True) as db:
                    tables.append(dict(db.execute('SELECT occupations,anharmonic FROM sparse_spectator_values_v1 WHERE model=?',(key,))))
            merged={tuple(np.frombuffer(key,dtype='<i8')):(tables[0][key],tables[1][key])
                    for key in set(tables[0])&set(tables[1])}
            inherited=args.paired_pilot/'frozen-paired-support.npz'
            if inherited.exists():
                with np.load(inherited,allow_pickle=False) as data:
                    if data['model_keys'].tolist()!=keys:raise ValueError('Inherited support model mismatch')
                    for row,left,right in zip(data['states'],data['reference_values'],data['expanded_values']):
                        value=(float(left),float(right));key=tuple(row)
                        if key in merged and merged[key]!=value:raise ValueError('Inconsistent inherited support')
                        merged[key]=value
            if not merged:raise ValueError('Paired training support is empty')
            states=np.array(sorted(merged),dtype=np.int64)
            values=np.array([merged[tuple(row)] for row in states])
            mask=(states.sum(axis=1)<=45)&(states@providers[0].frequencies_cm<50000.)
            states=states[mask];values=values[mask]
            known=dict(known_states=states,known_reference_values=values[:,0],known_expanded_values=values[:,1])
            np.savez_compressed(args.output/'frozen-paired-support.npz',states=states,
                reference_values=values[:,0],expanded_values=values[:,1],model_keys=np.array(keys))
            known_evidence=dict(source=str(args.paired_pilot),source_report_sha256=sha(args.paired_pilot/'result.json'),
                state_count=len(states),frozen_before_production_draws=True)
        def callback(provider):
            def evaluate(rows):
                result=provider.anharmonic(rows)
                print('Rate callback',len(rows),'elapsed',time.monotonic()-started,flush=True)
                return result
            return evaluate
        sampled=sample_integer_occupation_paired_difference(providers[0].frequencies_cm,
            np.zeros((24,24)),reference_observable=callback(providers[0]),expanded_observable=callback(providers[1]),
            proposal_means=means,defensive_means=defensive,defensive_fraction=.3,max_total_quanta=45,
            energy_max_cm=50000.,samples_per_replica=args.samples_per_replica,replicas=8,batch_size=8,seed=args.seed,**known)
        rates={}
        for label,key in [('quartic','reference'),('native','expanded')]:
            e=sampled['estimates'][key]
            rates[label]=dict(rate_s_1=e['mean']*GOLDEN_RULE_FACTOR,
                sampling_standard_error_s_1=max(e['standard_error'],e['iid_standard_error'])*GOLDEN_RULE_FACTOR)
        delta=sampled['difference']
        write('result.json',dict(schema='matrix.benchmark.quartic_native_comparison.v1',rates=rates,
            native_minus_quartic_s_1=delta['mean']*GOLDEN_RULE_FACTOR,
            difference_sampling_standard_error_s_1=max(delta['standard_error'],delta['iid_standard_error'])*GOLDEN_RULE_FACTOR,
            importance=sampled,known_support_evidence=known_evidence,diagnostics=[p.diagnostics for p in providers],
            initial_modes_1based=modes['T1']+1,final_modes_1based=modes['S0']+1,
            electronic_gap_cm=gap,SOC_cm=46.6,gaussian_fwhm_cm=50,temperature_K=0,
            same_spectator_draws=True,proposal_observable=args.proposal_observable,proposal_pilot_sha256=sha(args.proposal_from),
            full_molecular_rate_converged=False,execution_host=socket.gethostname(),memory_gib=128,
            elapsed_seconds=time.monotonic()-started))
        print('Matched rate comparison completed',rates,flush=True)
    finally:
        for provider in providers: provider.close()


if __name__=='__main__':
    with threadpool_limits(limits=4):main()
