#!/usr/bin/env python3
"""Paired retained-block-level and contraction-energy controls on frozen ZAFF.

Reuse the saved joint quadrature residual and core functions. Only general
contracted-product, spectral-window and sampling services perform numerics.
"""
import argparse,hashlib,json,os,resource,signal,socket,sys,time
from pathlib import Path


def nested_rows(parent,child):
    """Rows of an energy-selected child in the identical ordered product."""
    import numpy as np
    if (len(child.counts)>len(parent.counts)
            or np.any(child.counts>parent.counts[:len(child.counts)])
            or not np.array_equal(child.core_energies_cm,parent.core_energies_cm)
            or (child.core_vectors is not parent.core_vectors and
                not np.array_equal(child.core_vectors,parent.core_vectors))
            or not np.array_equal(child.extra_energies_cm,parent.extra_energies_cm[:len(child.counts)])):
        raise ValueError('nested products must use identical ordered block energies')
    return np.concatenate([parent.offsets[j]+np.arange(n) for j,n in enumerate(child.counts) if n])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('campaign','source','overlay','joint','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--cases',nargs=3,default=['8:34000','10:34000','10:35000'])
    p.add_argument('--reference',type=Path)
    a=p.parse_args()
    specifications=[]
    for case in a.cases:
        levels,energy=case.split(':');levels=int(levels);energy=float(energy)
        if not 8<=levels<=15 or not 0<energy<=40000:raise ValueError('bounded positive product controls required')
        specifications.append((f'levels{levels}-E{energy/1000:g}',levels,energy))
    if (len({s[0] for s in specifications})!=3
            or any(s[1]>specifications[-1][1] or s[2]>specifications[-1][2] for s in specifications)):
        raise ValueError('three distinct nested controls required')
    if socket.gethostname().split('.')[0]!='oracle':raise RuntimeError('Oracle required')
    resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:32])
    a.output.mkdir(parents=True,exist_ok=False)
    import numpy as np
    from scipy.linalg import eigh
    from scipy.sparse import load_npz,diags
    from scipy.special import roots_hermite
    from threadpoolctl import threadpool_limits
    sys.path[:0]=[str(a.overlay)]+[str(d) for d in (a.campaign/'packages').glob('*/src')]
    sys.path.insert(1,str(a.campaign/'benchmarks/sati_4pyrone_composite'))
    from matrix_trinity.vibronic_contracted_basis import ContractedModeProduct
    from matrix_trinity.native_tensor_operator import NativeTensorQuadratureOperator
    from matrix_trinity.vibronic_sparse import SparseVibrationalHamiltonian
    from matrix_trinity.vibronic_spectral_cache import load_gaussian_spectrum,PreparedGaussianSpectrum
    from matrix_trinity.vibronic_spectator_rates import _SpectatorOverlapKernel
    from matrix_trinity.vibronic_variational import FiniteVibrationalStates,embed_variational_states
    from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel,orient_harmonic_model
    from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR
    from matrix_sentinel.quantum_importance import sample_integer_occupation_paired_difference
    from matrix_gaussian.fchk import read_gaussian_fchk
    from matrix_gf.harmonic import CM_PER_HARTREE
    from composite_frequency_fgr_proxy import S0_FCHK,T1_FCHK,RESULTS,aligned_model_inputs
    from run_joint_native_block import safe
    started=time.perf_counter()
    report=dict(completed=False,memory_gib=128,threads=32,dense_driver='evd',
        new_electronic_points=0,new_analytic_potential_evaluations=0,
        controls=[],stages=[],core_modified=False,potential_modified=False,
        retained_level_cases=sorted({s[1] for s in specifications}),
        contraction_energy_cases_cm=sorted({s[2] for s in specifications}),
        added_raw_ho_occupation_ceiling=4,added_quadrature_order=8,
        quadrature_convergence_certified=False,raw_ho_basis_convergence_certified=False,
        full_five_mode_convergence_certified=False)
    def write(name,data):
        path=a.output/name;tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(safe(data),indent=2,allow_nan=False)+'\n');tmp.replace(path)
    def stage(name,**data):
        row=dict(stage=name,elapsed_seconds=time.perf_counter()-started,**data)
        report['stages'].append(row);write('progress.json',report);print(json.dumps(safe(row)),flush=True)
    def expired(*_):raise TimeoutError('1200 second paired joint-block control budget exhausted')
    signal.signal(signal.SIGALRM,expired);signal.alarm(1200)
    try:
        with threadpool_limits(32):
            old=json.loads((a.joint/'result.json').read_text())
            if not old['completed']:raise ValueError('completed parent calculation required')
            d=a.campaign/'controls/S0-E50000';info=json.loads((d/'hamiltonian.json').read_text())
            with np.load(d/'basis.npz') as data:cb=data['basis'];cf=data['frequencies_cm']
            core=SparseVibrationalHamiltonian(cb,cf,load_npz(d/'matrix.npz'),info)
            core_spectrum=load_gaussian_spectrum(d/'prepared-spectrum')
            if core.fingerprint!=old['core_hamiltonian_sha256'] or core_spectrum.hamiltonian_sha256!=core.fingerprint:
                raise ValueError('frozen core identity differs')
            manifest=json.loads((a.source/'paper-models/manifest.json').read_text())
            field=next(r for r in manifest['states'] if r['state']=='S0')
            if hashlib.sha256(Path(field['field']).read_bytes()).hexdigest()!=old['field_sha256']:
                raise ValueError('frozen field differs')
            report.update(field_sha256=old['field_sha256'],core_hamiltonian_sha256=core.fingerprint)
            with np.load(a.joint/'added-block.npz') as data:
                pb=data['basis'];pf=data['frequencies_cm'];old_pe=data['energies_cm'];old_pv=data['eigenvectors']
            def functions(maximum,count):
                axis,weights=roots_hermite(count);f=np.empty((maximum+1,count));f[0]=np.pi**(-.25)
                if maximum:f[1]=np.sqrt(2)*axis*f[0]
                for n in range(2,maximum+1):f[n]=np.sqrt(2/n)*axis*f[n-1]-np.sqrt((n-1)/n)*f[n-2]
                return f*np.sqrt(weights)
            # Reconstruct the small added-block matrix from the original
            # frozen native slice on the identical eight-point quadrature.
            from matrix_architect.native_pic_field import load_native_pic_field
            from matrix_architect.native_energy_plan import CompiledNativeEnergyPlan
            from matrix_trinity.native_pes_hamiltonian import build_native_modal_hamiltonian
            native=load_native_pic_field(field['field']);energy_plan=CompiledNativeEnergyPlan(native)
            frame_path=a.source/'final/S0/one-dimensional/frame.npz'
            frame_digest=hashlib.sha256(frame_path.read_bytes()).hexdigest()
            frame_identity=json.loads((a.joint/'core-potential-identity-check.json').read_text())
            if not frame_identity['passed'] or frame_identity['expected_identity']['frame_sha256']!=frame_digest:
                raise ValueError('saved joint coordinate frame differs')
            report['frame_sha256']=frame_digest
            with np.load(frame_path) as data:
                geometry=data['reference_angstrom'];displacements=data['displacements_angstrom']
            origin=native.energy(geometry);cmodes=np.array([19,21,22]);added=np.array([16,20]);active=np.r_[cmodes,added]
            def pair_potential(q):
                xyz=geometry+np.einsum('pm,mac->pac',q,displacements[added])
                report['new_analytic_potential_evaluations']+=len(q)
                return (energy_plan.energies(xyz,workers=32)-origin)*CM_PER_HARTREE
            pair=build_native_modal_hamiltonian(pf,pair_potential,potential_identifier=old['field_sha256'],
                maximum_total_quanta=4,maximum_harmonic_energy_cm=float(4*max(pf)+1),
                quadrature_points=8,maximum_states=32,maximum_grid_points=128,maximum_workspace_bytes=1024**3)
            if not np.array_equal(pair.basis,pb):raise ValueError('added HO basis differs')
            pe,pv=eigh(pair.dense_matrix_view)
            phases=np.sign(np.sum(pv[:,:8]*old_pv,axis=0));pv[:,:8]*=phases
            if max(abs(pe[:8]-old_pe))>1e-8 or np.max(abs(pv[:,:8]-old_pv))>1e-10:
                raise ValueError('saved added eigenstates differ')
            pe[:8]=old_pe;pv[:,:8]=old_pv
            count=specifications[-1][1];pe=pe[:count];pv=pv[:,:count]
            cases={}
            for label,levels,ceiling in specifications:
                cases[label]=ContractedModeProduct(core_spectrum.energies_cm,core_spectrum.eigenvectors,pe[:levels],ceiling,
                    maximum_states=18000,maximum_workspace_bytes=64*1024**3)
            largest=cases[specifications[-1][0]];indices={label:nested_rows(largest,c) for label,c in cases.items()}
            stage('controlled finite spaces',states={label:c.size for label,c in cases.items()})
            original_counts=np.load(a.joint/'contracted-basis.npz')['counts']
            original_product=ContractedModeProduct(core_spectrum.energies_cm,core_spectrum.eigenvectors,pe[:8],34000.,
                maximum_states=18000,maximum_workspace_bytes=64*1024**3)
            if not np.array_equal(original_counts,original_product.counts):raise ValueError('parent contraction differs')
            function_root=a.reference if a.reference is not None else a.joint
            old_functions=np.load(function_root/'core-functions.npy',mmap_mode='r')
            used=int(largest.counts.max());nodes=48**3
            cfunctions=np.lib.format.open_memmap(a.output/'core-functions.npy',mode='w+',dtype=float,shape=(used,nodes))
            reuse=min(used,len(old_functions));cfunctions[:reuse]=old_functions[:reuse]
            fc=[functions(int(cb[:,i].max()),48) for i in range(3)]
            operator=NativeTensorQuadratureOperator(cb,fc,np.zeros(nodes),reference=core.matrix_cm,
                maximum_workspace_bytes=64*1024**3,maximum_batch_size=16)
            for first in range(reuse,used,16):
                last=min(first+16,used);cfunctions[first:last]=operator.evaluate_grid(core_spectrum.eigenvectors[:,first:last]).T
            fp=[functions(int(pb[:,i].max()),8) for i in range(2)]
            operator=NativeTensorQuadratureOperator(pb,fp,np.zeros(64),reference=diags(np.zeros(len(pb))),
                maximum_workspace_bytes=1024**3)
            pfunctions=operator.evaluate_grid(pv).T
            residual=np.load(a.joint/'joint-residual.npy',mmap_mode='r')
            stage('parent quadrature reused',reused_core_functions=reuse,new_core_functions=used-reuse,residual_values=residual.size)
            h=largest.project_quadrature(cfunctions,pfunctions,residual,
                progress=lambda data:stage('expanded contracted projection',**data))
            parent_matrix=np.load(a.joint/'joint-matrix.npy',mmap_mode='r');parent_rows=nested_rows(largest,original_product)
            deviation=0.
            for first in range(0,len(parent_rows),128):
                last=min(first+128,len(parent_rows))
                deviation=max(deviation,float(np.max(abs(h[np.ix_(parent_rows[first:last],parent_rows)]-parent_matrix[first:last]))))
            if deviation>1e-7:raise ArithmeticError('expanded matrix does not reproduce saved parent')
            report['saved_parent_matrix_maximum_difference_cm']=deviation
            np.save(a.output/'largest-matrix.npy',h)
            stage('expanded matrix saved',parent_maximum_difference_cm=deviation)
            sigma=50/(2*np.sqrt(2*np.log(2)))
            target=next(r['maximum_target_cm'] for r in old['stages'] if r['stage']=='TI doorway preflight')
            ceiling=target+10*sigma;spectra={}
            reference_label=specifications[0][0]
            reference_path=(a.reference/(reference_label+'-spectrum.npz') if a.reference is not None else a.joint/'joint-spectrum.npz')
            if a.reference is not None:
                identity=json.loads((a.reference/'result.json').read_text())
                if (not identity['completed'] or identity['field_sha256']!=report['field_sha256']
                        or identity['core_hamiltonian_sha256']!=core.fingerprint):raise ValueError('reference calculation differs')
            with np.load(reference_path) as data:
                if data['eigenvectors'].shape[0]!=cases[reference_label].size:raise ValueError('reference subspace differs')
                spectra[reference_label]=PreparedGaussianSpectrum(data['energies_cm'],data['eigenvectors'],ceiling,'control-parent',{})
            for label,_,_ in specifications[1:]:
                before=time.perf_counter();rows=indices[label]
                work=np.array(h[np.ix_(rows,rows)],order='F')
                e,u=eigh(work,driver='evd',check_finite=False,overwrite_a=True)
                stop=np.searchsorted(e,ceiling,side='right');e=e[:stop].copy();u=u[:,:stop].copy(order='F')
                del work
                # Independent residual/Gram checks on distributed eigenroots.
                columns=np.linspace(0,len(e)-1,min(16,len(e)),dtype=int)
                vector=u[:,columns];matrix=h[np.ix_(rows,rows)]
                error=float(np.max(np.linalg.norm(matrix@vector-vector*e[columns],axis=0)))
                overlap=u.T@vector;overlap[columns,np.arange(len(columns))]-=1.
                gram=float(np.max(abs(overlap)))
                del matrix
                if error>1e-6 or gram>1e-8:raise ArithmeticError('controlled spectrum qualification failed')
                np.savez(a.output/(label+'-spectrum.npz'),energies_cm=e,eigenvectors=u)
                spectra[label]=PreparedGaussianSpectrum(e,u,ceiling,label,{})
                stage('controlled eigenwindow',label=label,states=cases[label].size,levels=len(e),
                    seconds=time.perf_counter()-before,sampled_residual_cm=error,sampled_orthogonality_error=gram)
            del h
            # The three rates share a single original Duschinsky source packet.
            s,t=map(read_gaussian_fchk,(S0_FCHK,T1_FCHK));rotation,shift,*_=aligned_model_inputs(s,t)
            gap=json.loads((RESULTS/'t1_local_s0_add19_E30k_1k_seed831711.json').read_text())['electronic_gap_cm-1']
            model=HarmonicVibronicModel(s.harmonic_frequencies_cm,t.harmonic_frequencies_cm,rotation,
                np.sqrt(t.harmonic_frequencies_cm)*shift,gap,np.zeros(3),np.zeros((3,27)))
            oriented,_=orient_harmonic_model(model,'emission')
            with np.load(a.campaign/'controls/T1-initial.npz') as data:
                initial=FiniteVibrationalStates(data['basis'],data['energies_cm'],data['eigenvectors'],data['frequencies_cm'],{})
            initial=embed_variational_states(initial,t.harmonic_frequencies_cm,[9,18,22])
            full=np.zeros((len(cb)*len(pb),27),np.int64)
            full[:,cmodes]=np.tile(cb,(len(pb),1));full[:,added]=np.repeat(pb,len(cb),axis=0)
            kernel=_SpectatorOverlapKernel(oriented,initial.basis,full,matrix_zero_tolerance=1e-5,
                maximum_grid_entries=2_000_000_000,maximum_harmonic_pairs=25_000_000,cache_components=True)
            coefficients=initial.eigenvectors[:,0]
            if not np.any(coefficients.imag):coefficients=coefficients.real
            vacuum=int(np.flatnonzero(np.all(initial.basis==0,axis=1))[0])
            contraction=kernel.prepare_contraction(coefficients,vacuum,maximum_workspace_bytes=8*1024**3)
            bath=np.setdiff1d(np.arange(27),active)
            fresh_target=float(initial.energies_cm[0]-oriented.electronic_gap_cm-.5*oriented.final_frequencies_cm[bath].sum())
            if fresh_target!=target:raise ValueError('parent energy origin differs')
            cache={};coupling=(46.6/CM_PER_HARTREE)**2
            def values(occupation):
                key=tuple(map(int,occupation))
                if key not in cache:
                    raw,_=contraction(bath,np.asarray(occupation,int))
                    modal=pv.conj().T@raw.reshape(len(pb),len(cb));packet=largest.project(modal.reshape(-1,1))
                    energy=target-oriented.final_frequencies_cm[bath]@occupation;out={}
                    for label,spectrum in spectra.items():
                        result=spectrum.evaluate(packet[indices[label]],np.array([energy]),sigma_cm=sigma,
                            tolerance_per_strength=1e-18,workers=32)
                        if not result['accepted'][0]:raise ArithmeticError('controlled Gaussian window tail not accepted')
                        out[label]=coupling*float(result['densities_per_cm'][0])
                    cache[key]=out
                    if len(cache)%64==0:
                        write('packet-values.json',dict(occupations=list(cache),values=list(cache.values())))
                        stage('paired control sampling',unique_packets=len(cache))
                return cache[key]
            proposal=json.loads((a.campaign/'basis-refinement/S0-mode17-cap05/result.json').read_text())['comparisons'][0]['importance']['diagnostics']
            old_bath=np.setdiff1d(np.arange(27),[19,21,22,16]);keep=np.searchsorted(old_bath,bath)
            labels=[s[0] for s in specifications]
            for left,right in [(labels[0],labels[1]),(labels[1],labels[2]),(labels[0],labels[2])]:
                sample=sample_integer_occupation_paired_difference(oriented.final_frequencies_cm[bath],np.zeros((len(bath),len(bath))),
                    reference_observable=lambda rows,label=left:np.array([values(row)[label] for row in rows]),
                    expanded_observable=lambda rows,label=right:np.array([values(row)[label] for row in rows]),
                    proposal_means=np.asarray(proposal['proposal_means'])[keep],defensive_means=np.asarray(proposal['defensive_means'])[keep],
                    poisson_fraction=proposal['poisson_fraction'],defensive_fraction=proposal['defensive_fraction'],
                    max_total_quanta=45,energy_max_cm=50000.,replicas=16,samples_per_replica=128,batch_size=8,seed=125102602)
                delta=sample['difference'];estimate=sample['estimates']['expanded']
                change=GOLDEN_RULE_FACTOR*delta['mean'];se=GOLDEN_RULE_FACTOR*max(delta['standard_error'],delta['iid_standard_error'])
                row=dict(reference=left,expanded=right,difference_s_1=change,standard_error_s_1=se,
                    expanded_rate_s_1=GOLDEN_RULE_FACTOR*estimate['mean'],
                    expanded_rate_standard_error_s_1=GOLDEN_RULE_FACTOR*max(estimate['standard_error'],estimate['iid_standard_error']),
                    estimated_absolute_change_upper_s_1=abs(change)+3*se,local_threshold_s_1=1000.,
                    estimated_local_control_pass=bool(abs(change)+3*se<=1000.),importance=sample)
                report['controls'].append(row);stage('paired control complete',**{k:v for k,v in row.items() if k!='importance'})
            report['completed']=True
            report['declared_local_controls_passed']=all(c['estimated_local_control_pass'] for c in report['controls'][:2])
    except TimeoutError as error:report.update(stopped_at_budget=True,reason=str(error))
    except Exception as error:report.update(failed=True,reason=str(error));raise
    finally:
        report['elapsed_seconds']=time.perf_counter()-started;write('result.json',report);signal.alarm(0)


if __name__=='__main__':main()
