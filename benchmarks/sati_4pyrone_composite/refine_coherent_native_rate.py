#!/usr/bin/env python3
"""Refine coherent TD sampling using a saved native core or qualified extension.

Uses the exact saved Hamiltonian, not the reconstructed GPU performance fixture.
No potential evaluations or new final-state eigensystem are acquired.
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
from threadpoolctl import threadpool_limits


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--controls-root', type=Path, required=True)
    p.add_argument('--overlay', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--reuse-checkpoints', type=Path)
    p.add_argument('--extension-directory', type=Path)
    p.add_argument('--accepted-core-report', type=Path)
    a = p.parse_args()
    if (a.extension_directory is None)!=(a.accepted_core_report is None):
        p.error('extension directory and accepted core report must be supplied together')
    if a.extension_directory is not None and a.reuse_checkpoints is not None:
        p.error('core rates cannot be reused as extension rates')
    if socket.gethostname().split('.')[0] != 'oracle':
        raise RuntimeError('Oracle required')
    resource.setrlimit(resource.RLIMIT_AS, (128*1024**3,)*2)
    if a.output.exists():
        raise FileExistsError(a.output)
    r = a.controls_root
    sys.path[:0] = [str(a.overlay)]+[str(d) for d in (r/'packages').glob('*/src')]
    sys.path.insert(1, str(r/'benchmarks/sati_4pyrone_composite'))
    from scipy.sparse import load_npz
    from matrix_trinity.vibronic_sparse import SparseVibrationalHamiltonian, SparseSpectatorObservable
    from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
    from matrix_trinity.vibronic_variational import FiniteVibrationalStates, embed_variational_states
    from matrix_trinity.quantum_dynamics import QuantumDynamics
    from matrix_gaussian.fchk import read_gaussian_fchk
    from matrix_gf.harmonic import CM_PER_HARTREE
    from composite_frequency_fgr_proxy import S0_FCHK, T1_FCHK, RESULTS, aligned_model_inputs
    begin = time.perf_counter()
    d = r/'controls/S0-E50000'
    info = json.loads((d/'hamiltonian.json').read_text())
    with np.load(d/'basis.npz') as data:
        final = SparseVibrationalHamiltonian(data['basis'], data['frequencies_cm'], load_npz(d/'matrix.npz'), info)
    s, t = map(read_gaussian_fchk, (S0_FCHK, T1_FCHK))
    rotation, shift, *_ = aligned_model_inputs(s, t)
    gap = json.loads((RESULTS/'t1_local_s0_add19_E30k_1k_seed831711.json').read_text())['electronic_gap_cm-1']
    model = HarmonicVibronicModel(s.harmonic_frequencies_cm, t.harmonic_frequencies_cm,
        rotation, np.sqrt(t.harmonic_frequencies_cm)*shift, gap, np.zeros(3), np.zeros((3, 27)))
    with np.load(r/'controls/T1-initial.npz') as data:
        initial = FiniteVibrationalStates(data['basis'], data['energies_cm'], data['eigenvectors'],
            data['frequencies_cm'], json.loads(str(data['diagnostics_json'])))
    initial = embed_variational_states(initial, t.harmonic_frequencies_cm, np.array([9, 18, 22]))
    sigma = 50/(2*np.sqrt(2*np.log(2)))
    provider = SparseSpectatorObservable(model, initial, final, np.array([19, 21, 22]),
        [46.6/CM_PER_HARTREE, 0, 0], gaussian_sigma_cm=sigma, matrix_zero_tolerance=1e-5,
        maximum_harmonic_pairs=25000000, maximum_grid_entries=512000000,
        maximum_moment_grid_entries=8000000, cache_gaussian_components=True,
        workers=32)
    from matrix_trinity.gaussian_partial_trace import GaussianCoherentBathPackets
    from matrix_trinity.vibronic_spectral_cache import load_gaussian_spectrum
    from scipy.sparse import diags
    from scipy.stats import qmc
    from scipy.special import ndtri
    with threadpool_limits(limits=32):
        active=np.array([19,21,22])
        basis=final.basis
        fingerprint=final.fingerprint
        accepted_core=None
        if a.extension_directory is None:
            spectrum = load_gaussian_spectrum(d/'prepared-spectrum')
        else:
            directory=a.extension_directory
            extension=json.loads((directory/'hamiltonian.json').read_text())
            definition=json.loads((directory/'result.json').read_text())
            receipt=json.loads((directory/'native-projection-reused.json').read_text())
            accepted_core=json.loads(a.accepted_core_report.read_text())
            last=accepted_core['assessments'][-1]
            if (accepted_core['identity']['hamiltonian_sha256']!=final.fingerprint
                    or accepted_core['identity']['field_sha256']!=info['potential_identifier']
                    or not last['temporal_controls_pass']
                    or not np.isfinite(last['standard_error_s_1'])
                    or extension['parent_sha256']!=final.fingerprint
                    or extension['potential_identifier']!=info['potential_identifier']
                    or extension['extra_mode_model']!='full native'
                    or definition['state']!='S0'
                    or definition['core_modes_1based']!=(active+1).tolist()):
                raise ValueError('accepted core or native extension identity differs')
            active=np.r_[active,definition['extra_mode_1based']-1]
            with np.load(directory/'basis.npz') as data:
                basis=data['basis'];frequencies=data['frequencies_cm']
            if not np.array_equal(frequencies,s.harmonic_frequencies_cm[active]):
                raise ValueError('extension coordinate frequencies differ')
            spectrum=load_gaussian_spectrum(directory/'native6-spectrum')
            fingerprint=receipt['hamiltonian_sha256']
            if spectrum.eigenvectors.shape[0]!=len(basis):
                raise ValueError('native extension spectral basis differs')
        if spectrum.hamiltonian_sha256 != fingerprint:
            raise ValueError('prepared Hamiltonian fingerprint mismatch')
        if (spectrum.diagnostics.get('maximum_residual_cm',np.inf)>1e-6
                or spectrum.diagnostics.get('maximum_orthogonality_error',np.inf)>1e-8):
            raise ValueError('native spectrum lacks numerical qualification')
        generator = dict(matrix=provider.kernel.matrix,linear=provider.kernel.linear,
                         log_ground=float(np.log(provider.kernel.ground)))
        start=time.perf_counter()
        packets = GaussianCoherentBathPackets(model,initial,basis,active,generator=generator,
            embedding=spectrum.eigenvectors,maximum_integrals=(2000000 if accepted_core is None else 25000000),
            maximum_workspace_bytes=32*1024**3)
        time.perf_counter()-start
        dynamics = QuantumDynamics(diags(spectrum.energies_cm,format='dia'),
            energy_bounds_cm=(float(spectrum.energies_cm[0]),float(spectrum.energies_cm[-1])),
            coordinate_id=fingerprint,maximum_workspace_bytes=32*1024**3)
        from scipy.stats import t as student_t
        from matrix_trinity.vibronic_rates import coherent_bath_filtered_rate
        work=a.output.with_suffix('')
        work.mkdir(exist_ok=True)
        schedule=[4,16,64,256]
        replicas=16
        standard_error_target=(4500. if accepted_core is None
            else accepted_core['assessments'][-1]['standard_error_s_1'])
        temporal_target=1.
        batch_workspace=32*1024**3
        grid=np.arange(4097)*.25
        coupling=np.array([46.6/CM_PER_HARTREE,0.,0.])
        module_names=['matrix_trinity.gaussian_partial_trace','matrix_trinity.gaussian_source_polynomial',
                      'matrix_trinity.gaussian_moment_gram','matrix_trinity.vibronic_rates',
                      'matrix_trinity.quantum_dynamics']
        identity=dict(field_sha256=info['potential_identifier'],hamiltonian_sha256=fingerprint,
            seeds=list(range(863200,863200+replicas)),samples_per_replica_schedule=schedule,
            replicas=replicas,standard_error_target_s_1=standard_error_target,
            temporal_difference_target_s_1=temporal_target,
            gaussian_sigma_cm=sigma,time_step_fs=.25,positive_final_time_fs=1024.,
            initial_states=len(initial.basis),active_ho_states=len(basis),projected_levels=len(spectrum.energies_cm),
            module_sha256={name:hashlib.sha256(Path(sys.modules[name].__file__).read_bytes()).hexdigest()
                           for name in module_names})
        if accepted_core is not None:
            identity.update(active_modes_1based=(active+1).tolist(),
                accepted_core_report_sha256=hashlib.sha256(a.accepted_core_report.read_bytes()).hexdigest(),
                core_acceptance='user accepts the completed 4096-node standard error and authorizes enlargement',
                basis_sha256=hashlib.sha256((a.extension_directory/'basis.npz').read_bytes()).hexdigest(),
                spectral_metadata_sha256=hashlib.sha256((a.extension_directory/'native6-spectrum/metadata.json').read_bytes()).hexdigest(),
                omitted_spectral_lower_bound_cm=spectrum.omitted_lower_bound_cm,
                maximum_active_resonant_target_cm=packets.initial_energy_cm-packets.bath_zero_point_cm)
        manifest=work/'identity.json'
        if manifest.exists() and json.loads(manifest.read_text())!=identity:
            raise ValueError('existing TD sampling checkpoint identity differs')
        manifest.write_text(json.dumps(identity,indent=2)+'\n')
        def atomic_write(path,value):
            tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)
        if a.reuse_checkpoints is not None:
            old=json.loads((a.reuse_checkpoints/'identity.json').read_text())
            if {k:v for k,v in old.items() if k!='module_sha256'} != {k:v for k,v in identity.items() if k!='module_sha256'}:
                raise ValueError('imported sampling checkpoint physical identity differs')
            qualification=json.loads((a.overlay/'batch64.json').read_text())
            if (not qualification['passed']
                    or qualification['parent_hamiltonian_sha256']!=final.fingerprint
                    or qualification['field_sha256']!=info['potential_identifier']
                    or any(identity['module_sha256'].get(k)!=v for k,v in qualification['module_sha256'].items())):
                raise ValueError('batched implementation lacks matching numerical qualification')
            if any(old['module_sha256'].get(k)!=v for k,v in identity['module_sha256'].items()
                    if k not in qualification['module_sha256']):
                raise ValueError('unqualified supporting implementation changed')
            receipt={}
            for index in range(replicas):
                name='replica-%02d.json'%index
                blob=(a.reuse_checkpoints/name).read_bytes();row=json.loads(blob)
                if row['seed']!=863200+index or row['replica']!=index:
                    raise ValueError('imported replica identity differs')
                # Import only the 64 nodes covered by the explicit paired qualification.
                imported={key:row[key][:4] for key in ['fine','coarse','short']}
                if any(len(v)!=4 or not np.all(np.isfinite(v)) for v in imported.values()):
                    raise ValueError('qualified checkpoint prefix incomplete')
                imported.update(replica=index,seed=863200+index,completed_nodes=4)
                target=work/name
                if not target.exists():atomic_write(target,imported)
                receipt[name]=hashlib.sha256(blob).hexdigest()
            atomic_write(work/'import-receipt.json',dict(source=str(a.reuse_checkpoints),
                source_identity=old,checkpoint_sha256=receipt,qualified_prefix_nodes_per_replica=4,
                qualification_sha256=hashlib.sha256((a.overlay/'batch64.json').read_bytes()).hexdigest()))
        def evaluate_replicas(count):
            saved=[];pending=[];locations=[]
            for index in range(replicas):
                checkpoint=work/('replica-%02d.json'%index)
                row=json.loads(checkpoint.read_text()) if checkpoint.exists() else dict(fine=[],coarse=[],short=[])
                previous=len(row['fine'])
                if any(len(row[key])!=previous for key in ['coarse','short']):
                    raise ValueError('checkpoint lengths differ')
                saved.append(row)
                if previous>=count:continue
                unit=qmc.Sobol(48,scramble=True,seed=863200+index).random_base2(int(np.log2(count)))
                nodes=(ndtri(unit[previous:,:24])+1j*ndtri(unit[previous:,24:]))/np.sqrt(2.)
                core_bath=np.setdiff1d(np.arange(27),[19,21,22])
                nodes=nodes[:,~np.isin(core_bath,active)]
                for node in nodes:pending.append(node);locations.append(index)
            # Bound each block so that completed rates can be checkpointed promptly.
            for first in range(0,len(pending),64):
                nodes=np.asarray(pending[first:first+64])
                result=coherent_bath_filtered_rate(dynamics,packets,nodes,np.full(len(nodes),1/len(nodes)),
                    coupling,grid,source_coordinate_id=fingerprint,gaussian_sigma_cm=sigma,
                    maximum_workspace_bytes=batch_workspace)
                touched=set()
                for column,index in enumerate(locations[first:first+64]):
                    for key,field in [('fine','node_rates_s_1'),('coarse','coarse_grid_node_rates_s_1'),
                                      ('short','shorter_window_node_rates_s_1')]:
                        saved[index][key].append(float(result[field][column]))
                    touched.add(index)
                for index in sorted(touched):
                    saved[index].update(replica=index,seed=863200+index,completed_nodes=len(saved[index]['fine']))
                    atomic_write(work/('replica-%02d.json'%index),saved[index])
                print(json.dumps(dict(stage='batched_checkpoint',new_nodes=min(first+64,len(pending)),
                    pending_nodes=len(pending),target_nodes_per_replica=count)),flush=True)
            return saved
        assessments=[]
        with threadpool_limits(limits=32):
            for look,count in enumerate(schedule,1):
                start=time.perf_counter()
                saved=evaluate_replicas(count)
                rows=np.array([[np.mean(row[key][:count]) for key in ['fine','coarse','short']] for row in saved])
                mean=rows[:,0].mean();se=rows[:,0].std(ddof=1)/np.sqrt(replicas)
                critical=student_t.ppf(1-.05/(2*len(schedule)),replicas-1)
                differences=rows[:,[0]]-rows[:,1:]
                delta=differences.mean(axis=0)
                delta_se=differences.std(axis=0,ddof=1)/np.sqrt(replicas)
                temporal_upper=np.abs(delta)+critical*delta_se
                passed=bool(se<=standard_error_target and np.all(temporal_upper<=temporal_target))
                assessment=dict(look=look,nodes_per_replica=count,total_nodes=replicas*count,
                    rate_s_1=float(mean),standard_error_s_1=float(se),
                    simultaneous_replica_t_interval_s_1=[float(mean-critical*se),float(mean+critical*se)],
                    interval_is_distribution_free=False,
                    paired_time_differences_s_1=delta.tolist(),paired_time_standard_errors_s_1=delta_se.tolist(),
                    paired_time_absolute_upper_s_1=temporal_upper.tolist(),
                    sampling_standard_error_target_met=bool(se<=standard_error_target),
                    temporal_controls_pass=bool(np.all(temporal_upper<=temporal_target)),
                    core_td_sampling_target_met=passed,all_mode_convergence_demonstrated=False,
                    stage_seconds=time.perf_counter()-start,elapsed_seconds=time.perf_counter()-begin)
                if accepted_core is not None:
                    reference=[]
                    for index in range(replicas):
                        row=json.loads((a.accepted_core_report.with_suffix('')/('replica-%02d.json'%index)).read_text())
                        if row['seed']!=863200+index or len(row['fine'])<count:
                            raise ValueError('paired core checkpoint unavailable')
                        reference.append(np.mean(row['fine'][:count]))
                    change=rows[:,0]-reference
                    assessment.update(paired_core_difference_s_1=float(change.mean()),
                        paired_core_difference_standard_error_s_1=float(change.std(ddof=1)/np.sqrt(replicas)))
                assessments.append(assessment)
                atomic_write(work/'progress.json',dict(identity=identity,assessments=assessments))
                print(json.dumps(assessment),flush=True)
                if passed:break
        report=dict(identity=identity,assessments=assessments,
            core_td_sampling_target_met=assessments[-1]['core_td_sampling_target_met'],
            active_space_enlarged=accepted_core is not None,all_mode_convergence_demonstrated=False,
            host=socket.gethostname(),memory_gib=128,concurrent_replicas=1,blas_threads=32,coherent_node_block=64,
            scope=('fixed three-mode native core' if accepted_core is None else 'saved four-mode full native extension; matched coherent TD'),
            total_seconds=time.perf_counter()-begin)
        atomic_write(a.output,report)


if __name__=='__main__':
    main()
