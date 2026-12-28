#!/usr/bin/env python3
"""A paired native-PES FGR mode-inclusion control, reusing the three-mode parent."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import resource
import socket
import sys
import time

import numpy as np
from scipy.linalg import eigh
from scipy.sparse import load_npz
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from composite_frequency_fgr_proxy import S0_FCHK,T1_FCHK,RESULTS,aligned_model_inputs
from matrix_architect.native_pic_field import load_native_pic_field
from matrix_architect.native_energy_plan import CompiledNativeEnergyPlan
from matrix_core.sparse_archive import save_sparse_archive
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_sentinel.quantum_importance import sample_integer_occupation_paired_difference
from matrix_trinity.native_pes_extension import (build_native_mode_extension,
    native_core_quadrature_coordinates,acquire_harmonic_extension_spectrum,
    harmonic_reference_for_native_extension)
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel,orient_harmonic_model
from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR
from matrix_trinity.vibronic_sparse import SparseVibrationalHamiltonian,SparseSpectatorObservable
from matrix_trinity.vibronic_spectral_cache import acquire_gaussian_spectrum,save_gaussian_spectrum,load_gaussian_spectrum
from matrix_trinity.vibronic_spectral_cache import load_compatible_gaussian_spectrum
from matrix_trinity.vibronic_variational import FiniteVibrationalStates,embed_variational_states
from matrix_trinity.vibronic_convergence import (validate_convergence_protocol,assess_paired_convergence,
    reserve_convergence_comparison)
from run_wang_landau_fgr import json_safe


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-campaign',type=Path,required=True)
    p.add_argument('--controls-root',type=Path,required=True)
    p.add_argument('--state',choices=['S0','T1'],required=True)
    p.add_argument('--extra-mode',type=int,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--samples-per-replica',type=int,default=64)
    p.add_argument('--resume-acquisition-from',type=Path)
    a=p.parse_args()
    run_control(a)


def run_control(a, *, maximum_extra_quanta=None):
    """Run the existing control, or its next S0 occupation-cutoff refinement."""
    if socket.gethostname().split('.')[0]!='oracle':raise RuntimeError('Oracle required')
    refining=maximum_extra_quanta is not None
    protocol_path=a.controls_root/'convergence-protocol.json'
    protocol=validate_convergence_protocol(json.loads(protocol_path.read_text())) if refining and protocol_path.exists() else None
    if refining and (a.state!='S0' or not isinstance(maximum_extra_quanta,int)
            or maximum_extra_quanta<3 or a.resume_acquisition_from is None):
        raise ValueError('S0 refinement requires the next occupation cutoff and a prepared source')
    resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
    controls=a.controls_root/'controls'
    if not json.loads((controls/'complete.json').read_text())['completed']:
        raise ValueError('Successful three-mode controls required')
    a.output.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    def write(name,data):
        target=a.output/name;temporary=target.with_suffix(target.suffix+'.tmp')
        temporary.write_text(json.dumps(json_safe(data),indent=2,allow_nan=False)+'\n');temporary.replace(target)
    manifest=json.loads((a.source_campaign/'zaff4-final-refinement1/paper-models/manifest.json').read_text())
    selected={row['state']:row for row in manifest['states']}
    modes={'S0':np.array([19,21,22]),'T1':np.array([9,18,22])}
    extra=a.extra_mode-1
    if extra not in range(27) or extra in modes[a.state]:raise ValueError('Extra mode must be outside the parent core')
    def load_h(matrix,basis,info):
        with np.load(basis,allow_pickle=False) as data:
            return SparseVibrationalHamiltonian(data['basis'],data['frequencies_cm'],
                load_npz(matrix),json.loads(info.read_text()))
    s0_dir=controls/'S0-E50000'
    s0=load_h(s0_dir/'matrix.npz',s0_dir/'basis.npz',s0_dir/'hamiltonian.json')
    t1=load_h(controls/'T1-superset-matrix.npz',controls/'T1-superset-basis.npz',controls/'T1-superset-hamiltonian.json')
    parents={'S0':s0,'T1':t1};parent=parents[a.state]
    for state,h in parents.items():
        if h.diagnostics['potential_identifier']!=selected[state]['field_sha256']:
            raise ValueError('Parent potential differs from frozen field')
    with np.load(controls/'T1-initial.npz',allow_pickle=False) as data:
        initial=FiniteVibrationalStates(data['basis'],data['energies_cm'],data['eigenvectors'],data['frequencies_cm'],
            json.loads(str(data['diagnostics_json'])))
    relative='final/S0' if a.state=='S0' else 'T1-final/T1'
    frame_path=a.source_campaign/'zaff4-final-refinement1'/relative/'one-dimensional/frame.npz'
    with np.load(frame_path,allow_pickle=False) as data:
        frame={key:data[key] for key in ('reference_angstrom','displacements_angstrom','frequencies_cm')}
    field_path=Path(selected[a.state]['field']);digest=hashlib.sha256(field_path.read_bytes()).hexdigest()
    if digest!=selected[a.state]['field_sha256']:raise ValueError('Frozen field checksum mismatch')
    if not np.array_equal(parent.frequencies_cm,frame['frequencies_cm'][modes[a.state]]):
        raise ValueError('Parent modal frame differs')
    field=load_native_pic_field(field_path);origin=field.energy(frame['reference_angstrom'])
    evaluator=CompiledNativeEnergyPlan(field)
    # The reference origin is deliberately retained for copied residual caches.
    write('energy-implementation.json',dict(evaluator.diagnostics,
        source_sha256=hashlib.sha256((ROOT/'packages/matrix-architect/src/matrix_architect/native_energy_plan.py').read_bytes()).hexdigest()))
    active=np.r_[modes[a.state],extra]
    def potential(q,indices=active):
        xyz=frame['reference_angstrom']+np.einsum('pm,mac->pac',q,frame['displacements_angstrom'][indices])
        return (evaluator.energies(xyz,batch_size=128,workers=4)-origin)*CM_PER_HARTREE
    shared=a.output.parent/'shared';shared.mkdir(parents=True,exist_ok=True)
    core_values_path=shared/(a.state+'-core-potential.npz')
    cache_identity=dict(parent_sha256=parent.fingerprint,frame_sha256=hashlib.sha256(frame_path.read_bytes()).hexdigest())
    with (shared/(a.state+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if core_values_path.exists():
            with np.load(core_values_path,allow_pickle=False) as data:
                if json.loads(str(data['identity_json']))!=cache_identity:raise ValueError('Shared parent PES cache mismatch')
                core_values=data['potential_cm']
        else:
            q=native_core_quadrature_coordinates(parent);core_values=np.empty(len(q))
            for start in range(0,len(q),128):
                stop=min(start+128,len(q));core_values[start:stop]=potential(q[start:stop],modes[a.state])
                if stop%2048==0 or stop==len(q):
                    write('progress.json',dict(stage='shared parent potential',acquired_points=stop,total_points=len(q)))
            temporary=core_values_path.with_suffix('.tmp.npz')
            np.savez_compressed(temporary,potential_cm=core_values,identity_json=json.dumps(cache_identity))
            temporary.replace(core_values_path)
    def progress(data):
        write('progress.json',data)
        if data.get('acquired_points',data.get('projected_points',0))%16384==0:
            print(a.state,a.extra_mode,data,flush=True)
    prepared_checkpoint=None
    if a.resume_acquisition_from is not None:
        source=a.resume_acquisition_from/'residual-cache'
        destination=a.output/'residual-cache'
        source_parent=a.resume_acquisition_from.parent/'shared'/(a.state+'-core-potential.npz')
        parent_identical=False
        if source_parent.exists():
            with np.load(source_parent,allow_pickle=False) as saved:
                parent_identical=np.array_equal(saved['potential_cm'],core_values)
        if refining:
            checkpoint=json.loads((source/'acquisition.json').read_text())
            diagnostics=json.loads((a.resume_acquisition_from/'hamiltonian.json').read_text())
            if (not parent_identical or checkpoint['acquired_points']!=checkpoint['total_points']
                    or diagnostics['maximum_extra_quanta']+1!=maximum_extra_quanta):
                raise ValueError('Refinement requires a complete identical grid and the next source cutoff')
            prepared_checkpoint=(source,diagnostics)
        elif (source/'acquisition.json').exists() and not destination.exists() and parent_identical:
            # A published prefix is flushed and immutable while the original
            # process advances beyond it. Never alter the original live files.
            checkpoint=json.loads((source/'acquisition.json').read_text())
            source_values=np.load(source/'residual.npy',mmap_mode='r')
            destination.mkdir()
            copied=np.lib.format.open_memmap(destination/'residual.npy',mode='w+',dtype=float,shape=source_values.shape)
            count=checkpoint['acquired_points'];copied[:count]=source_values[:count];copied.flush();del copied
            (destination/'acquisition.json').write_text(json.dumps(checkpoint)+'\n')
            write('resumed-prefix.json',dict(source=str(source),copied_points=count,
                cache_key=checkpoint['cache_key'],original_files_modified=False))
    extra_cap=maximum_extra_quanta if refining else 2 if a.state=='S0' else 4
    extra_frequency=float(frame['frequencies_cm'][extra])
    saved_paths=[a.output/name for name in ('native-matrix.npz','basis.npz','hamiltonian.json')]
    if any(path.exists() for path in saved_paths):
        if not all(path.exists() for path in saved_paths):
            raise ValueError('Incomplete saved matrix bundle; refusing to overwrite it')
        native=load_h(*saved_paths)
        if (native.diagnostics['potential_identifier']!=digest
                or native.diagnostics['maximum_extra_quanta']!=extra_cap
                or native.diagnostics['extra_coordinate_identifier']!=cache_identity['frame_sha256']+':'+str(extra)):
            raise ValueError('Saved native projection belongs to another field, frame or cutoff')
        reference=harmonic_reference_for_native_extension(parent,native)
        write('native-projection-reused.json',dict(hamiltonian_sha256=native.fingerprint,
            projection_repeated=False,potential_reacquired=False))
    else:
        reference,native=build_native_mode_extension(parent,extra_frequency,potential,
            core_potential_cm=core_values,maximum_extra_quanta=extra_cap,
            extra_quadrature_points=8 if a.state=='S0' else 12,
            maximum_harmonic_energy_cm=(50000. if a.state=='S0' else 100000.)+extra_cap*extra_frequency,
            potential_identifier=digest,extra_coordinate_identifier=cache_identity['frame_sha256']+':'+str(extra),
            maximum_states=max(24000,(extra_cap+1)*len(parent.basis)),maximum_workspace_bytes=96*1024**3,
            residual_cache_directory=a.output/'residual-cache',progress=progress,
            prepared_residual_checkpoint=prepared_checkpoint)
        save_sparse_archive(a.output/'native-matrix.npz',native.matrix_cm)
        np.savez_compressed(a.output/'basis.npz',basis=native.basis,frequencies_cm=native.frequencies_cm)
        write('hamiltonian.json',native.diagnostics)
    # The residual cache and parent reconstruct the harmonic reference exactly.
    del field
    s,t=map(read_gaussian_fchk,(S0_FCHK,T1_FCHK));j,k,*_=aligned_model_inputs(s,t)
    gap=json.loads((RESULTS/'t1_local_s0_add19_E30k_1k_seed831711.json').read_text())['electronic_gap_cm-1']
    model=HarmonicVibronicModel(s.harmonic_frequencies_cm,t.harmonic_frequencies_cm,j,
        np.sqrt(t.harmonic_frequencies_cm)*k,gap,np.zeros(3),np.zeros((3,27)))
    oriented,_=orient_harmonic_model(model,'emission');sigma=50/(2*np.sqrt(2*np.log(2)))
    original=embed_variational_states(initial,t.harmonic_frequencies_cm,modes['T1'])
    providers={};caps=(extra_cap-1,extra_cap) if a.state=='S0' else (2,4)
    def provider(label,h,initial_state,final_modes,spectrum):
        value=SparseSpectatorObservable(model,initial_state,h,final_modes,[46.6/CM_PER_HARTREE,0,0],
            gaussian_sigma_cm=sigma,matrix_zero_tolerance=1e-5,workers=4,
            maximum_harmonic_pairs=25000000,maximum_grid_entries=512000000,
            maximum_moment_grid_entries=8000000,cache_gaussian_components=True,
            prepared_spectrum=spectrum,persistent_cache_path=a.output/(label+'.sqlite'))
        providers[label]=value;return value
    ground_controls=[]
    try:
        if a.state=='T1':
            spectrum=load_gaussian_spectrum(s0_dir/'prepared-spectrum')
            provider('reference',s0,original,modes['S0'],spectrum)
            for cap in caps:
                keep=native.basis[:,-1]<=cap
                energies,vectors=eigh(native.matrix_cm[keep][:,keep].toarray(),subset_by_index=(0,3),driver='evr')
                basis=native.basis[keep];vacuum=np.flatnonzero(np.all(basis==0,axis=1))[0]
                if vectors[vacuum,0]<0:vectors[:,0]*=-1
                for shell in (8,10,12):
                    project=basis.sum(axis=1)<=shell;retained=float(np.sum(vectors[project,0]**2))
                    if 1-retained<=1e-6:break
                if 1-retained>1e-6:raise ValueError('Expanded initial-state projection requires refinement')
                states=FiniteVibrationalStates(basis[project],energies[:1],vectors[project,:1]/np.sqrt(retained),
                    native.frequencies_cm,dict(native.diagnostics,projection_retained_norm=retained,projection_shell=shell))
                np.savez_compressed(a.output/('initial-cap'+str(cap)+'.npz'),basis=states.basis,
                    energies_cm=states.energies_cm,eigenvectors=states.eigenvectors,
                    frequencies_cm=states.frequencies_cm,diagnostics_json=json.dumps(json_safe(states.diagnostics)))
                provider('native'+str(cap),s0,embed_variational_states(states,t.harmonic_frequencies_cm,active),modes['S0'],spectrum)
                ground_controls.append(dict(cap=cap,energies_cm=energies,projection_retained_norm=retained,projection_shell=shell))
            pairs=[('native2','native4'),('reference','native4')]
        else:
            final_modes=active;spectators=np.setdiff1d(np.arange(27),active)
            target_max=-oriented.electronic_gap_cm+original.energies_cm[0]-.5*oriented.final_frequencies_cm[spectators].sum()
            upper_label='native'+str(caps[1]);lower_label='native'+str(caps[0])
            for label,h in [('reference',reference),(upper_label,native)]:
                spectrum_path=a.output/(label+'-spectrum')
                spectrum=load_compatible_gaussian_spectrum(spectrum_path,h,
                    target_max_cm=target_max,gaussian_sigma_cm=sigma,tolerance_per_strength=1e-18)
                if spectrum is None:
                    spectrum=(acquire_harmonic_extension_spectrum(h,target_max_cm=target_max,gaussian_sigma_cm=sigma,
                        parent=s0,parent_spectrum=load_gaussian_spectrum(s0_dir/'prepared-spectrum'))
                        if label=='reference' else acquire_gaussian_spectrum(h,target_max_cm=target_max,
                        gaussian_sigma_cm=sigma,tolerance_per_strength=1e-18,workers=32,
                        maximum_workspace_bytes=96*1024**3))
                    save_gaussian_spectrum(spectrum,spectrum_path)
                else:
                    write(label+'-spectrum-reused.json',dict(hamiltonian_sha256=h.fingerprint,
                        source=str(spectrum_path),checksums_verified=True,diagonalization_repeated=False))
                provider(label,h,original,final_modes,spectrum)
            keep=native.basis[:,-1]<=caps[0]
            if refining:
                source=a.resume_acquisition_from
                small=load_h(source/'native-matrix.npz',source/'basis.npz',source/'hamiltonian.json')
                if (not np.array_equal(small.basis,native.basis[keep])
                        or not np.array_equal(small.frequencies_cm,native.frequencies_cm)):
                    raise ValueError('Prepared lower spectrum uses a different basis')
                take=np.flatnonzero(keep);error=0.
                for start in range(0,len(take),128):
                    stop=min(start+128,len(take))
                    difference=native.matrix_cm[take[start:stop]][:,take]-small.matrix_cm[start:stop]
                    error=max(error,float(np.max(abs(difference.data),initial=0)))
                if error>1e-7:raise ArithmeticError('Reprojected lower matrix differs from the acquired source')
                spectrum=load_gaussian_spectrum(source/(lower_label+'-spectrum'))
                if spectrum.hamiltonian_sha256!=small.fingerprint:
                    raise ValueError('Prepared lower spectrum identity mismatch')
                write('lower-spectrum-reuse.json',dict(source=str(source),
                    hamiltonian_sha256=small.fingerprint,reprojection_maximum_difference_cm=error,
                    source_matrix_modified=False,source_measurements_reused=False))
            else:
                small=SparseVibrationalHamiltonian(native.basis[keep],native.frequencies_cm,
                    native.matrix_cm[keep][:,keep],dict(native.diagnostics,maximum_extra_quanta=caps[0]))
                spectrum=acquire_gaussian_spectrum(small,target_max_cm=target_max,gaussian_sigma_cm=sigma,
                    tolerance_per_strength=1e-18,workers=4)
                save_gaussian_spectrum(spectrum,a.output/(lower_label+'-spectrum'))
            provider(lower_label,small,original,final_modes,spectrum)
            pairs=[(lower_label,upper_label),('reference',upper_label)]
        if a.state=='S0':
            for label,value in providers.items():
                if label!='reference':value.reuse_wavepackets_from(providers['reference'])
        # Transfer only a proposal, never measurements, from the independent 3D pilot.
        pilot_path=a.source_campaign/'zaff4-native-fgr1/quartic-native-comparison5/result.json'
        pilot=json.loads(pilot_path.read_text());old_spectators=np.setdiff1d(np.arange(27),modes['S0'])
        positions=[list(old_spectators).index(m) for m in next(iter(providers.values())).spectator_modes]
        means=np.maximum(np.asarray(pilot['importance']['estimates']['expanded']['weighted_occupation_means'])[positions],.02)
        defensive=np.maximum(2*means,.1);comparisons=[]
        for ordinal,(left,right) in enumerate(pairs):
            seed=20500000+(0 if a.state=='S0' else 1000)+10*a.extra_mode+ordinal
            if refining:seed+=1000000*extra_cap
            if seed==pilot['importance']['diagnostics']['seed']:raise ValueError('Independent seed required')
            ref,expanded=providers[left],providers[right]
            if not np.array_equal(ref.spectator_modes,expanded.spectator_modes):raise ValueError('Common spectator axes required')
            sizes=protocol['samples_per_replica'] if protocol is not None and ordinal==0 else [a.samples_per_replica]
            if protocol is not None and ordinal==0:
                reserve_convergence_comparison(a.controls_root/'validation-ledger.json',
                    a.state+':'+str(a.extra_mode)+':'+str(caps)+':'+native.fingerprint,protocol)
            assessment=None;looks=[]
            for look,size in enumerate(sizes):
                sample=sample_integer_occupation_paired_difference(ref.frequencies_cm,np.zeros((len(means),len(means))),
                    reference_observable=ref.anharmonic,expanded_observable=expanded.anharmonic,
                    proposal_means=means,defensive_means=defensive,defensive_fraction=.3,
                    max_total_quanta=45,energy_max_cm=50000.,samples_per_replica=size,
                    replicas=protocol['replicas'] if protocol is not None and ordinal==0 else 8,
                    batch_size=8,seed=seed+100000000*look)
                if protocol is not None and ordinal==0:
                    change=sample['difference']
                    assessment=assess_paired_convergence(change['mean']*GOLDEN_RULE_FACTOR,
                        max(change['standard_error'],change['iid_standard_error'])*GOLDEN_RULE_FACTOR,
                        protocol=protocol,component='basis',replicas=protocol['replicas'],
                        independent_validation=True,absolute_change_ess=change['absolute_change_effective_sample_size'],
                        maximum_change_fraction=change['maximum_absolute_change_fraction'])
                    looks.append(dict(look=look+1,samples_per_replica=size,assessment=assessment))
                    write('basis-validation-look'+str(look+1)+'.json',dict(assessment=assessment,importance=sample))
                    if assessment['decision']!='sampling_unresolved':break
            def estimate(value):
                return dict(rate_s_1=value['mean']*GOLDEN_RULE_FACTOR,
                    sampling_standard_error_s_1=max(value['standard_error'],value['iid_standard_error'])*GOLDEN_RULE_FACTOR)
            result=dict(reference_label=left,expanded_label=right,
                reference=estimate(sample['estimates']['reference']),expanded=estimate(sample['estimates']['expanded']),
                difference=estimate(sample['difference']),importance=sample,
                diagnostics=[ref.diagnostics,expanded.diagnostics],validation_looks=looks,
                validation_assessment=assessment,independent_validation=bool(protocol is not None and ordinal==0))
            comparisons.append(result);write('comparison-'+left+'-'+right+'.json',result)
        write('result.json',dict(completed=True,state=a.state,extra_mode_1based=a.extra_mode,
            core_modes_1based=modes[a.state]+1,field_sha256=digest,comparisons=comparisons,
            initial_state_controls=ground_controls,extra_occupation_caps=caps,
            extra_quadrature_points=8 if a.state=='S0' else 12,
            proposal_pilot_sha256=hashlib.sha256(pilot_path.read_bytes()).hexdigest(),
            execution_host=socket.gethostname(),memory_gib=128,elapsed_seconds=time.monotonic()-started,
            basis_refinement=refining,prepared_source=str(a.resume_acquisition_from) if refining else None,
            validation_protocol_sha256=hashlib.sha256(protocol_path.read_bytes()).hexdigest() if protocol is not None else None,
            quadrature_convergence_certified=False,all_mode_convergence_demonstrated=False,
            scope='one-mode inclusion and occupation-cutoff controls; joint multi-mode increments remain separate'))
    finally:
        for value in providers.values():value.close()


if __name__=='__main__':
    with threadpool_limits(limits=4):main()
