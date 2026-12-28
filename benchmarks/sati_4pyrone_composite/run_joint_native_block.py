#!/usr/bin/env python3
"""Bounded first TI calculation coupling the saved S0 core and added 2D block.

Existing native projection, contracted products, overlap kernel and paired
importance sampler are reused. This is a finite five-mode pilot, not a claim
of convergence in the added-block occupation or core energy ceiling.
"""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import shutil
import signal
import socket
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits


def safe(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {k:safe(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [safe(v) for v in value]
    return value


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('campaign','source','overlay','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if socket.gethostname().split('.')[0]!='oracle':raise RuntimeError('Oracle required')
    resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
    previous=None
    if a.output.exists():
        previous=json.loads((a.output/'result.json').read_text())
        if not previous.get('completed') or (a.output/'result-initial.json').exists():
            raise ValueError('resume requires one completed initial pilot and no previous refinement')
    else:a.output.mkdir(parents=True)
    sys.path[:0]=[str(a.overlay)]+[str(d) for d in (a.campaign/'packages').glob('*/src')]
    sys.path.insert(1,str(a.campaign/'benchmarks/sati_4pyrone_composite'))
    from scipy.linalg import eigh
    from scipy.sparse import load_npz,diags
    from scipy.special import roots_hermite
    from matrix_architect.native_pic_field import load_native_pic_field
    from matrix_architect.native_energy_plan import CompiledNativeEnergyPlan
    from matrix_trinity.native_pes_hamiltonian import build_native_modal_hamiltonian
    from matrix_trinity.native_pes_extension import native_core_quadrature_coordinates
    from matrix_trinity.native_tensor_operator import NativeTensorQuadratureOperator
    from matrix_trinity.vibronic_contracted_basis import ContractedModeProduct
    from matrix_trinity.vibronic_sparse import SparseVibrationalHamiltonian
    from matrix_trinity.vibronic_spectral_cache import load_gaussian_spectrum,PreparedGaussianSpectrum
    from matrix_trinity.vibronic_variational import FiniteVibrationalStates,embed_variational_states
    from matrix_trinity.vibronic_spectator_rates import _SpectatorOverlapKernel
    from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel,orient_harmonic_model
    from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR
    from matrix_sentinel.quantum_importance import sample_integer_occupation_paired_difference
    from matrix_gaussian.fchk import read_gaussian_fchk
    from matrix_gf.harmonic import CM_PER_HARTREE
    from composite_frequency_fgr_proxy import S0_FCHK,T1_FCHK,RESULTS,aligned_model_inputs
    start=time.perf_counter()
    report=dict(completed=False,method='TI',memory_gib=128,threads=32,
        time_budget_seconds=1800,core_modes_1based=[20,22,23],added_modes_1based=[17,21],
        added_block_occupation_ceiling=4,added_block_retained_levels=8,
        contracted_energy_ceiling_cm=34000.,new_electronic_points=0,
        original_core_modified=False,potential_modified=False,
        full_native_interactions_inside_joint_block=True,
        remaining_modes='existing harmonic Duschinsky spectators; independent anharmonic corrections not yet added',
        five_mode_convergence_certified=False,stages=[])
    report['resumed_finite_model']=previous is not None
    report['samples_per_replica']=128 if previous is not None else 8
    def write(name,data):
        path=a.output/name;tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(safe(data),indent=2,allow_nan=False)+'\n');tmp.replace(path)
    def stage(name,**data):
        item=dict(stage=name,elapsed_seconds=time.perf_counter()-start,**data)
        report['stages'].append(item);write('progress.json',report)
        print(json.dumps(safe(item)),flush=True)
    def expired(*_):raise TimeoutError('1800 second joint-block pilot budget exhausted')
    signal.signal(signal.SIGALRM,expired);signal.alarm(1800)
    try:
        with threadpool_limits(32):
            directory=a.campaign/'controls/S0-E50000'
            info=json.loads((directory/'hamiltonian.json').read_text())
            with np.load(directory/'basis.npz') as d:cb=d['basis'];cf=d['frequencies_cm']
            core=SparseVibrationalHamiltonian(cb,cf,load_npz(directory/'matrix.npz'),info)
            spectrum=load_gaussian_spectrum(directory/'prepared-spectrum')
            if spectrum.hamiltonian_sha256!=core.fingerprint:raise ValueError('saved core identity mismatch')
            manifest=json.loads((a.source/'paper-models/manifest.json').read_text())
            selected=next(r for r in manifest['states'] if r['state']=='S0')
            field_path=Path(selected['field']);digest=hashlib.sha256(field_path.read_bytes()).hexdigest()
            if digest!=selected['field_sha256'] or digest!=info['potential_identifier']:
                raise ValueError('frozen native field identity mismatch')
            field=load_native_pic_field(field_path);plan=CompiledNativeEnergyPlan(field)
            frame_path=a.source/'final/S0/one-dimensional/frame.npz'
            frame_digest=hashlib.sha256(frame_path.read_bytes()).hexdigest()
            with np.load(frame_path) as d:
                geometry=d['reference_angstrom'];displacements=d['displacements_angstrom'];frequencies=d['frequencies_cm']
            origin=field.energy(geometry);cmodes=np.array([19,21,22]);added=np.array([16,20]);active=np.r_[cmodes,added]
            if not np.array_equal(cf,frequencies[cmodes]):raise ValueError('core modal frame differs')
            report.update(field_sha256=digest,core_hamiltonian_sha256=core.fingerprint,
                frame_sha256=frame_digest,joint_mode_order_1based=(active+1).tolist())
            if previous is not None:
                for key in ('field_sha256','core_hamiltonian_sha256','joint_mode_order_1based',
                            'added_block_occupation_ceiling','added_block_retained_levels','contracted_energy_ceiling_cm'):
                    if report[key]!=previous[key]:raise ValueError('resume model differs: '+key)
                shutil.copyfile(a.output/'result.json',a.output/'result-initial.json')
            def potential(q):
                xyz=geometry+np.einsum('pm,mac->pac',q,displacements)
                return (plan.energies(xyz,workers=32)-origin)*CM_PER_HARTREE
            def pair_potential(q):
                full=np.zeros((len(q),27));full[:,added]=q
                return potential(full)
            pair=build_native_modal_hamiltonian(frequencies[added],pair_potential,
                potential_identifier=digest,maximum_total_quanta=4,
                maximum_harmonic_energy_cm=float(4*max(frequencies[added])+1),quadrature_points=8,
                maximum_states=32,maximum_grid_points=128,maximum_workspace_bytes=1024**3)
            if previous is None:
                pe,pv=eigh(pair.dense_matrix_view);pe=pe[:8];pv=pv[:,:8]
                np.savez(a.output/'added-block.npz',basis=pair.basis,energies_cm=pe,eigenvectors=pv,frequencies_cm=pair.frequencies_cm)
            else:
                with np.load(a.output/'added-block.npz') as d:
                    if not np.array_equal(d['basis'],pair.basis) or not np.array_equal(d['frequencies_cm'],pair.frequencies_cm):
                        raise ValueError('saved added-block basis differs')
                    pe=d['energies_cm'];pv=d['eigenvectors']
            qualified=a.overlay/'added17-21-qualified/S0-added17-21-cap16.npz'
            with np.load(qualified) as d:
                report['added_first8_maximum_energy_change_from_cap16_cm']=float(max(abs(pe-d['energies_cm'][:8])))
            contracted=ContractedModeProduct(spectrum.energies_cm,spectrum.eigenvectors,pe,34000.,
                maximum_states=12000,maximum_workspace_bytes=64*1024**3)
            diagonal=np.concatenate([spectrum.energies_cm[:count]+energy
                for energy,count in zip(pe,contracted.counts) if count])
            if previous is None:
                np.savez(a.output/'contracted-basis.npz',counts=contracted.counts,core_energies_cm=spectrum.energies_cm,
                    added_energies_cm=pe,reference_energies_cm=diagonal)
            else:
                with np.load(a.output/'contracted-basis.npz') as d:
                    if not np.array_equal(d['counts'],contracted.counts) or not np.array_equal(d['reference_energies_cm'],diagonal):
                        raise ValueError('saved contracted basis differs')
            stage('finite contracted model',**contracted.diagnostics,
                  added_first8_maximum_energy_change_from_cap16_cm=report['added_first8_maximum_energy_change_from_cap16_cm'])
            # Prepare the existing TI doorway before expensive joint PES projection.
            s,t=map(read_gaussian_fchk,(S0_FCHK,T1_FCHK));rotation,shift,*_=aligned_model_inputs(s,t)
            gap=json.loads((RESULTS/'t1_local_s0_add19_E30k_1k_seed831711.json').read_text())['electronic_gap_cm-1']
            model=HarmonicVibronicModel(s.harmonic_frequencies_cm,t.harmonic_frequencies_cm,
                rotation,np.sqrt(t.harmonic_frequencies_cm)*shift,gap,np.zeros(3),np.zeros((3,27)))
            oriented,_=orient_harmonic_model(model,'emission')
            with np.load(a.campaign/'controls/T1-initial.npz') as d:
                initial=FiniteVibrationalStates(d['basis'],d['energies_cm'],d['eigenvectors'],d['frequencies_cm'],{})
            initial=embed_variational_states(initial,t.harmonic_frequencies_cm,[9,18,22])
            full=np.zeros((len(cb)*len(pair.basis),27),np.int64)
            full[:,cmodes]=np.tile(cb,(len(pair.basis),1))
            full[:,added]=np.repeat(pair.basis,len(cb),axis=0)
            kernel=_SpectatorOverlapKernel(oriented,initial.basis,full,matrix_zero_tolerance=1e-5,
                maximum_grid_entries=2_000_000_000,maximum_harmonic_pairs=25_000_000,cache_components=True)
            vacuum=int(np.flatnonzero(np.all(initial.basis==0,axis=1))[0])
            coefficients=initial.eigenvectors[:,0]
            if not np.any(coefficients.imag):coefficients=coefficients.real
            contraction=kernel.prepare_contraction(coefficients,vacuum,maximum_workspace_bytes=8*1024**3)
            bath=np.setdiff1d(np.arange(27),active)
            sigma=50/(2*np.sqrt(2*np.log(2)))
            maximum_target=float(initial.energies_cm[0]-oriented.electronic_gap_cm-.5*oriented.final_frequencies_cm[bath].sum())
            def packet(occupation):
                raw,_=contraction(bath,np.asarray(occupation,int))
                modal=pv.conj().T@raw.reshape(len(pair.basis),len(cb))
                return contracted.project(modal.reshape(-1,1))
            before=time.perf_counter();probe=packet(np.zeros(len(bath),int))
            if previous is None:np.save(a.output/'zero-bath-doorway.npy',probe)
            else:
                if not np.allclose(probe,np.load(a.output/'zero-bath-doorway.npy'),rtol=1e-12,atol=1e-14):
                    raise ValueError('resumed source differs')
                old_target=next(s['maximum_target_cm'] for s in previous['stages'] if s['stage']=='TI doorway preflight')
                if maximum_target!=old_target:raise ValueError('resumed energy origin differs')
            stage('TI doorway preflight',seconds=time.perf_counter()-before,source_norm=float(np.vdot(probe,probe).real),
                  gaussian_diagnostics=kernel.diagnostics,maximum_target_cm=maximum_target)
            if previous is None:
                # Evaluate weighted original core and added-block wavefunctions.
                def functions(maximum,count):
                    axis,weights=roots_hermite(count);f=np.empty((maximum+1,count));f[0]=np.pi**(-.25)
                    if maximum:f[1]=np.sqrt(2)*axis*f[0]
                    for n in range(2,maximum+1):f[n]=np.sqrt(2/n)*axis*f[n-1]-np.sqrt((n-1)/n)*f[n-2]
                    return f*np.sqrt(weights)
                fc=[functions(int(cb[:,i].max()),48) for i in range(3)]
                core_coordinates=native_core_quadrature_coordinates(core)
                cop=NativeTensorQuadratureOperator(cb,fc,np.zeros(len(core_coordinates)),reference=core.matrix_cm,
                    maximum_workspace_bytes=64*1024**3,maximum_batch_size=16)
                used=int(contracted.counts.max())
                cfunctions=np.lib.format.open_memmap(a.output/'core-functions.npy',mode='w+',dtype=float,shape=(used,len(core_coordinates)))
                for first in range(0,used,16):
                    last=min(first+16,used);cfunctions[first:last]=cop.evaluate_grid(spectrum.eigenvectors[:,first:last]).T
                fp=[functions(int(pair.basis[:,i].max()),8) for i in range(2)]
                pop=NativeTensorQuadratureOperator(pair.basis,fp,np.zeros(64),reference=diags(np.zeros(len(pair.basis))),
                    maximum_workspace_bytes=1024**3)
                pfunctions=pop.evaluate_grid(pv).T
                axis=roots_hermite(8)[0];indices=np.array(np.unravel_index(np.arange(64),(8,8))).T
                pair_coordinates=axis[indices];pair_values=pair_potential(pair_coordinates)
                with np.load(a.campaign/'basis-refinement/shared/S0-core-potential.npz') as d:
                    core_values=d['potential_cm'];identity=json.loads(str(d['identity_json']))
                if identity!={'parent_sha256':core.fingerprint,'frame_sha256':frame_digest}:
                    raise ValueError('saved core potential identity differs')
                if core_values.shape!=(len(core_coordinates),):raise ValueError('saved core potential grid differs')
                stage('weighted block functions',core_states=used,core_grid_points=len(core_coordinates),added_grid_points=64)
                residual=np.lib.format.open_memmap(a.output/'joint-residual.npy',mode='w+',dtype=float,shape=(len(core_coordinates),64))
                for first in range(0,len(core_coordinates),256):
                    last=min(first+256,len(core_coordinates));q=np.zeros(((last-first)*64,27))
                    q[:,cmodes]=np.repeat(core_coordinates[first:last],64,axis=0)
                    q[:,added]=np.tile(pair_coordinates,(last-first,1))
                    residual[first:last]=potential(q).reshape(-1,64)-core_values[first:last,None]-pair_values[None,:]
                    if first%8192==0:stage('native joint coupling acquisition',completed_core_nodes=last,total_core_nodes=len(core_coordinates))
                residual.flush();stage('joint native residual complete',analytic_points=residual.size)
                h=contracted.project_quadrature(cfunctions,pfunctions,residual,
                    progress=lambda row:stage('joint contracted projection',**row))
                np.save(a.output/'joint-matrix.npy',h)
                stage('connected five-mode Hamiltonian',states=contracted.size,hermiticity_max_cm=float(np.max(abs(h-h.T))))
                with threadpool_limits(4):
                    energies,vectors=eigh(h,subset_by_value=[-np.inf,maximum_target+10*sigma],driver='evr',check_finite=False)
                del h
                np.savez(a.output/'joint-spectrum.npz',energies_cm=energies,eigenvectors=vectors)
            else:
                with np.load(a.output/'joint-spectrum.npz') as d:
                    energies=d['energies_cm'];vectors=d['eigenvectors']
                if vectors.shape!=(contracted.size,len(energies)) or np.any(energies>maximum_target+10*sigma):
                    raise ValueError('saved eigenwindow differs')
                stage('saved connected spectrum reused',levels=len(energies),new_diagonalization=False)
            window=PreparedGaussianSpectrum(energies,vectors,maximum_target+10*sigma,
                hashlib.sha256((core.fingerprint+digest+str(contracted.diagnostics)).encode()).hexdigest(),{})
            stage('connected eigenwindow',levels=len(energies))
            cache={}
            def values(occupation):
                key=tuple(map(int,occupation))
                if key not in cache:
                    vector=probe if not any(key) else packet(key)
                    target=maximum_target-oriented.final_frequencies_cm[bath]@occupation
                    value=window.evaluate(vector,np.array([target]),sigma_cm=sigma,tolerance_per_strength=1e-18,workers=32)
                    if not value['accepted'][0]:raise ArithmeticError('spectral window Gaussian tail not bounded')
                    connected=float(value['densities_per_cm'][0])
                    separated=float(np.dot(abs(vector[:,0])**2,np.exp(-.5*((diagonal-target)/sigma)**2))/(sigma*np.sqrt(2*np.pi)))
                    cache[key]=(separated,connected)
                    if len(cache)%8==0:
                        write('packet-values.json',dict(occupations=list(cache),values=list(cache.values())))
                        stage('paired TI bath sampling',unique_packets=len(cache))
                return cache[key]
            source=json.loads((a.campaign/'basis-refinement/S0-mode17-cap05/result.json').read_text())
            proposal=source['comparisons'][0]['importance']['diagnostics']
            old_bath=np.setdiff1d(np.arange(27),[19,21,22,16]);keep=np.searchsorted(old_bath,bath)
            coupling=(46.6/CM_PER_HARTREE)**2
            sample=sample_integer_occupation_paired_difference(oriented.final_frequencies_cm[bath],np.zeros((len(bath),len(bath))),
                reference_observable=lambda rows:coupling*np.array([values(row)[0] for row in rows]),
                expanded_observable=lambda rows:coupling*np.array([values(row)[1] for row in rows]),
                proposal_means=np.asarray(proposal['proposal_means'])[keep],
                defensive_means=np.asarray(proposal['defensive_means'])[keep],
                poisson_fraction=proposal['poisson_fraction'],defensive_fraction=proposal['defensive_fraction'],
                max_total_quanta=45,energy_max_cm=50000.,replicas=16,
                samples_per_replica=report['samples_per_replica'],batch_size=8,
                seed=125102602 if previous is not None else 125102601)
            estimate=sample['estimates']['expanded'];delta=sample['difference']
            report.update(completed=True,rate_s_1=GOLDEN_RULE_FACTOR*estimate['mean'],
                standard_error_s_1=GOLDEN_RULE_FACTOR*max(estimate['standard_error'],estimate['iid_standard_error']),
                coupling_change_s_1=GOLDEN_RULE_FACTOR*delta['mean'],
                coupling_change_standard_error_s_1=GOLDEN_RULE_FACTOR*max(delta['standard_error'],delta['iid_standard_error']),
                importance=sample,unique_packets=len(cache))
            stage('finite five-mode TI pilot complete',rate_s_1=report['rate_s_1'],standard_error_s_1=report['standard_error_s_1'])
    except TimeoutError as error:report.update(stopped_at_budget=True,reason=str(error))
    except Exception as error:
        report.update(failed=True,reason=str(error));raise
    finally:
        report['elapsed_seconds']=time.perf_counter()-start;write('result.json',report);signal.alarm(0)


if __name__=='__main__':main()
