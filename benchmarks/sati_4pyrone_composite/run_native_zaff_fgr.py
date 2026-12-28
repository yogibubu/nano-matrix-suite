#!/usr/bin/env python3
"""Direct-native-PES Golden Rule active-space pilot on Oracle.

The finite active subspaces use the complete frozen ZAFF functions. Remaining
coordinates are harmonic spectators, with the full Duschinsky overlap map.
This is an explicitly reduced calculation, not an all-mode convergence claim.
"""
from pathlib import Path
import argparse,hashlib,json,resource,socket,sqlite3,sys,time
import numpy as np
from scipy.linalg import eigh
from scipy.sparse import save_npz,load_npz
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from composite_frequency_fgr_proxy import S0_FCHK,T1_FCHK,RESULTS,aligned_model_inputs
from matrix_architect.native_pic_field import load_native_pic_field
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_trinity.native_pes_hamiltonian import build_native_modal_hamiltonian
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel,orient_harmonic_model
from matrix_trinity.vibronic_variational import FiniteVibrationalStates,embed_variational_states
from matrix_trinity.vibronic_sparse import SparseSpectatorObservable,SparseVibrationalHamiltonian
from matrix_trinity.vibronic_spectral_cache import acquire_gaussian_spectrum,save_gaussian_spectrum,load_gaussian_spectrum
from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR,harmonic_nonradiative_rate
from matrix_sentinel.quantum_importance import sample_integer_occupation_paired_difference
from run_wang_landau_fgr import json_safe


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--campaign',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--initial-modes',type=int,nargs='+',default=[10,19,23])
    p.add_argument('--final-modes',type=int,nargs='+',default=[19,23])
    p.add_argument('--initial-quadrature',type=int,default=24)
    p.add_argument('--initial-shell',type=int,default=10)
    p.add_argument('--initial-projection-shell',type=int,default=6)
    p.add_argument('--final-quadrature',type=int,default=48)
    p.add_argument('--final-energy',type=float,default=42000.)
    p.add_argument('--samples-per-replica',type=int,default=16)
    p.add_argument('--replicas',type=int,default=8)
    p.add_argument('--seed',type=int,default=20261024)
    p.add_argument('--prepared-directory',type=Path)
    p.add_argument('--prepared-initial-directory',type=Path)
    p.add_argument('--prepared-spectrum',type=Path)
    p.add_argument('--proposal-from',type=Path)
    p.add_argument('--known-support-from',type=Path)
    p.add_argument('--proposal-observable',choices=['expanded','absolute_change'],default='expanded')
    a=p.parse_args()
    if socket.gethostname().split('.')[0]!='oracle':raise RuntimeError('Oracle required')
    resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
    a.output=a.output.resolve();a.output.mkdir(parents=True,exist_ok=False)
    campaign=a.campaign.resolve();started=time.monotonic()
    reference_path=RESULTS/'t1_local_s0_add19_E30k_1k_seed831711.json'
    reference=json.loads(reference_path.read_text())
    gap=float(reference['electronic_gap_cm-1'])
    def write(name,data):
        (a.output/name).write_text(json.dumps(json_safe(data),indent=2,allow_nan=False)+'\n')
    manifest_path=campaign/'zaff4-final-refinement1/paper-models/manifest.json'
    manifest=json.loads(manifest_path.read_text())
    rows={r['state']:r for r in manifest['states']}
    fields={};field_paths={}
    for state in ('S0','T1'):
        row=rows[state];path=Path(row['field'])
        if not row['selected_for_present_work'] or hashlib.sha256(path.read_bytes()).hexdigest()!=row['field_sha256']:
            raise ValueError('frozen paper potential identity mismatch')
        field_paths[state]=path
    frames={}
    for state,relative in [('S0','final/S0'),('T1','T1-final/T1')]:
        path=campaign/'zaff4-final-refinement1'/relative/'one-dimensional/frame.npz'
        with np.load(path,allow_pickle=False) as d:
            frames[state]={k:d[k] for k in ('reference_angstrom','displacements_angstrom','frequencies_cm')}
    def potential(state,modes):
        if state not in fields:
            fields[state]=load_native_pic_field(field_paths[state])
        f=fields[state];frame=frames[state];reference=frame['reference_angstrom']
        displacement=frame['displacements_angstrom'][modes]
        origin=f.energy(reference)
        def evaluate(q):
            xyz=reference+np.einsum('pm,mac->pac',q,displacement)
            return (f.energies(xyz,batch_size=32)-origin)*CM_PER_HARTREE
        return evaluate
    def build(state,modes,quad,shell,edge,label):
        source=(a.prepared_initial_directory if state=='T1' and a.prepared_initial_directory is not None
                else a.prepared_directory)
        if source is not None:
            info=json.loads((source/(label+'-hamiltonian.json')).read_text())
            with np.load(source/(label+'-basis.npz'),allow_pickle=False) as d:
                basis=d['basis'];frequencies=d['frequencies_cm']
            if (info['potential_identifier']!=rows[state]['field_sha256']
                    or info['maximum_total_quanta']!=shell
                    or info['maximum_harmonic_energy_cm']!=edge
                    or info['quadrature_points_per_axis']!=quad
                    or not np.array_equal(frequencies,frames[state]['frequencies_cm'][modes])):
                raise ValueError('prepared native matrix belongs to another field or discretization')
            h=SparseVibrationalHamiltonian(basis,frequencies,
                load_npz(source/(label+'-matrix.npz')),info)
            write(label+'-reuse.json',dict(source=str(source),fingerprint=h.fingerprint))
            return h
        def progress(r):
            if r['acquired_points']==r['total_points'] or r['acquired_points']%2048==0:
                print(label,r,flush=True);write(label+'-progress.json',r)
        h=build_native_modal_hamiltonian(frames[state]['frequencies_cm'][modes],potential(state,modes),
            potential_identifier=rows[state]['field_sha256'],maximum_total_quanta=shell,
            maximum_harmonic_energy_cm=edge,quadrature_points=quad,maximum_states=6000,
            maximum_workspace_bytes=64*1024**3,maximum_grid_points=1000000,
            batch_size=128,progress=progress)
        save_npz(a.output/(label+'-matrix.npz'),h.matrix_cm)
        np.savez_compressed(a.output/(label+'-basis.npz'),basis=h.basis,frequencies_cm=h.frequencies_cm)
        write(label+'-hamiltonian.json',h.diagnostics)
        return h
    initial_modes=np.asarray(a.initial_modes,int)-1
    final_modes=np.asarray(a.final_modes,int)-1
    if any(len(np.unique(m))!=len(m) or np.any(m<0) or np.any(m>=27) for m in (initial_modes,final_modes)):
        raise ValueError('unique 1-based physical modes required')
    initial_h=build('T1',initial_modes,a.initial_quadrature,a.initial_shell,100000.,'T1')
    energy,vectors=eigh(initial_h.matrix_cm.toarray(),subset_by_index=(0,0),driver='evr')
    vacuum=np.flatnonzero(np.all(initial_h.basis==0,axis=1))[0]
    if vectors[vacuum,0]<0:vectors=-vectors
    keep=initial_h.basis.sum(axis=1)<=a.initial_projection_shell
    retained=float(np.sum(vectors[keep,0]**2))
    if 1-retained>1e-6:raise ValueError('initial HO overlap projection loses more than 1e-6 norm')
    initial=FiniteVibrationalStates(initial_h.basis[keep],energy,
        vectors[keep]/np.sqrt(retained),initial_h.frequencies_cm,
        dict(initial_h.diagnostics,projection_retained_norm=retained))
    np.savez_compressed(a.output/'T1-initial.npz',basis=initial.basis,energies_cm=initial.energies_cm,
        eigenvectors=initial.eigenvectors,frequencies_cm=initial.frequencies_cm,
        diagnostics_json=json.dumps(json_safe(initial.diagnostics)))
    final_h=build('S0',final_modes,a.final_quadrature,40,a.final_energy,'S0')
    s,t=map(read_gaussian_fchk,(S0_FCHK,T1_FCHK));j,k,*_=aligned_model_inputs(s,t)
    model=HarmonicVibronicModel(s.harmonic_frequencies_cm,t.harmonic_frequencies_cm,j,
        np.sqrt(t.harmonic_frequencies_cm)*k,gap,np.zeros(3),np.zeros((3,27)))
    initial=embed_variational_states(initial,t.harmonic_frequencies_cm,initial_modes)
    sigma=50/(2*np.sqrt(2*np.log(2)))
    if a.prepared_spectrum is not None:
        spectrum=load_gaussian_spectrum(a.prepared_spectrum)
        if spectrum.hamiltonian_sha256!=final_h.fingerprint:
            raise ValueError('prepared eigenwindow belongs to another native Hamiltonian')
        write('spectrum-reuse.json',dict(directory=str(a.prepared_spectrum),hamiltonian_sha256=final_h.fingerprint))
    else:
        spectrum=acquire_gaussian_spectrum(final_h,target_max_cm=abs(gap)+initial.energies_cm[0],
            gaussian_sigma_cm=sigma,tolerance_per_strength=1e-18,workers=4,
            maximum_workspace_bytes=64*1024**3)
        save_gaussian_spectrum(spectrum,a.output/'prepared-spectrum')
    provider=SparseSpectatorObservable(model,initial,final_h,final_modes,[46.6/CM_PER_HARTREE,0,0],
        gaussian_sigma_cm=sigma,matrix_zero_tolerance=1e-5,workers=4,
        maximum_harmonic_pairs=25000000,maximum_grid_entries=512000000,
        maximum_moment_grid_entries=8000000,cache_gaussian_components=True,
        prepared_spectrum=spectrum,persistent_cache_path=a.output/'observables.sqlite')
    oriented,_=orient_harmonic_model(model,'emission')
    transform=np.sqrt(oriented.final_frequencies_cm)[:,None]*oriented.mode_map/np.sqrt(oriented.initial_frequencies_cm)[None,:]
    momentum=np.linalg.inv(transform).T
    means=(.25*np.sum(transform**2+momentum**2,axis=1)-.5
           +.5*oriented.final_shift_dimensionless**2)
    means=np.maximum(means[provider.spectator_modes],.02)
    defensive=np.maximum(2*means,.1)
    proposal_evidence=None
    if a.proposal_from is not None:
        pilot=json.loads(a.proposal_from.read_text())
        if (pilot['diagnostics']['persistent_model_key']!=provider.persistent_model_key
                or pilot['importance']['diagnostics']['seed']==a.seed):
            raise ValueError('proposal pilot must use this identical model and a separate seed')
        proposed=pilot['importance']['estimates'][a.proposal_observable]['weighted_occupation_means']
        if proposed is None:raise ValueError('pilot contains no absolute-change information')
        means=np.asarray(proposed,float)
        proposal_evidence=dict(path=str(a.proposal_from),
            sha256=hashlib.sha256(a.proposal_from.read_bytes()).hexdigest(),
            pilot_samples_included_in_production=False,observable=a.proposal_observable)
    harmonic=harmonic_nonradiative_rate(model,[46.6/CM_PER_HARTREE,0,0],
        channel_weights=[1.,0,0],kind='emission',method='TD',gaussian_sigma_cm=sigma,
        time_step_fs=.0625,time_points=32769,tail_tolerance=1e-5)
    write('harmonic-reference.json',harmonic)
    count=0
    def callback(function):
        def evaluate(states):
            nonlocal count
            values=function(states);count+=len(states)
            print('FGR callback',count,'rows',len(states),'seconds',time.monotonic()-started,flush=True)
            return values
        return evaluate
    known={};known_evidence=None
    if a.known_support_from is not None:
        training_path=a.known_support_from.parent/'result.json'
        training=json.loads(training_path.read_text())
        if (training['diagnostics']['persistent_model_key']!=provider.persistent_model_key
                or training['importance']['diagnostics']['seed']==a.seed):
            raise ValueError('known support must use this model and a disjoint training seed')
        connection=sqlite3.connect('file:'+str(a.known_support_from.resolve())+'?mode=ro',uri=True)
        try:
            table=connection.execute('SELECT occupations,harmonic,anharmonic,filter_error '
                'FROM sparse_spectator_values_v1 WHERE model=? ORDER BY occupations',
                (provider.persistent_model_key,)).fetchall()
        finally:
            connection.close()
        states=np.array([np.frombuffer(r[0],dtype='<i8') for r in table],dtype=np.int64)
        values=np.array([r[1:] for r in table])
        inherited=a.known_support_from.parent/'frozen-known-support.npz'
        inherited_count=0
        if inherited.exists():
            with np.load(inherited,allow_pickle=False) as saved:
                if 'model_key' in saved and str(saved['model_key'])!=provider.persistent_model_key:
                    raise ValueError('inherited frozen support has another physical model')
                old_states=saved['states']
                old_values=np.column_stack([saved['reference_values'],saved['native_values'],saved['filter_error']])
            merged={tuple(row):value for row,value in zip(old_states,old_values)}
            inherited_count=len(merged)
            for row,value in zip(states,values):
                key=tuple(row)
                if key in merged and not np.array_equal(merged[key],value):
                    raise ValueError('duplicate frozen support has inconsistent observable values')
                merged[key]=value
            states=np.asarray(list(merged),dtype=np.int64)
            values=np.asarray(list(merged.values()))
        valid=(states.sum(axis=1)<=45)&(states@provider.frequencies_cm<50000.)
        states=states[valid];values=values[valid]
        known=dict(known_states=states,known_reference_values=values[:,0],known_expanded_values=values[:,1])
        np.savez_compressed(a.output/'frozen-known-support.npz',states=states,
            reference_values=values[:,0],native_values=values[:,1],filter_error=values[:,2],
            model_key=np.array(provider.persistent_model_key))
        known_evidence=dict(training_report_sha256=hashlib.sha256(training_path.read_bytes()).hexdigest(),
            state_count=len(states),training_seed=training['importance']['diagnostics']['seed'],
            source_database=str(a.known_support_from),inherited_state_count=inherited_count,
            frozen_before_production_draws=True)
    try:
        sample=sample_integer_occupation_paired_difference(provider.frequencies_cm,
            np.zeros((len(means),len(means))),reference_observable=callback(provider.harmonic),
            expanded_observable=callback(provider.anharmonic),proposal_means=means,
            defensive_means=defensive,defensive_fraction=.2,
            max_total_quanta=45,energy_max_cm=50000.,samples_per_replica=a.samples_per_replica,
            replicas=a.replicas,batch_size=8,seed=a.seed,**known)
        difference=sample['difference']
        delta=float(difference['mean']*GOLDEN_RULE_FACTOR)
        error=float(max(difference['standard_error'],difference['iid_standard_error'])*GOLDEN_RULE_FACTOR)
        native_estimate=sample['estimates']['expanded']
        native_error=float(max(native_estimate['standard_error'],native_estimate['iid_standard_error'])*GOLDEN_RULE_FACTOR)
        report=dict(schema='matrix.benchmark.direct_native_fgr_pilot.v1',
            status='reduced active-space pilot; convergence not established',
            initial_modes_1based=a.initial_modes,final_modes_1based=a.final_modes,
            fields={state:rows[state]['field_sha256'] for state in rows},
            native_functional_form_evaluated_directly=True,polynomial_reexpansion_used=False,
            remaining_coordinates='harmonic spectators with full Duschinsky mixing',
            harmonic_rate_s_1=harmonic['rate_s_1'],finite_domain_rate_change_s_1=delta,
            native_finite_model_rate_s_1=float(native_estimate['mean']*GOLDEN_RULE_FACTOR),
            native_sampling_standard_error_s_1=native_error,
            rate_with_finite_domain_correction_s_1=harmonic['rate_s_1']+delta,
            sampling_standard_error_s_1=error,importance=sample,
            proposal_evidence=proposal_evidence,
            known_support_evidence=known_evidence,
            electronic_gap_cm=gap,SOC_cm=46.6,gaussian_fwhm_cm=50.,
            temperature_K=0.,
            electronic_gap_reference_sha256=hashlib.sha256(reference_path.read_bytes()).hexdigest(),
            initial_projection_retained_norm=retained,diagnostics=provider.diagnostics,
            basis_quadrature_active_space_and_spectator_tail_converged=False,
            negative_total_estimate_allowed_by_signed_sampling=True,
            memory_gib=128,execution_host=socket.gethostname(),elapsed_seconds=time.monotonic()-started)
        write('result.json',report);print(json.dumps(json_safe(report)),flush=True)
    finally:
        provider.close()


if __name__=='__main__':
    with threadpool_limits(limits=4):main()
