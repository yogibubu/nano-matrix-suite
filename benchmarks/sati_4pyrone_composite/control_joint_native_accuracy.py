#!/usr/bin/env python3
"""One paired accuracy control of the frozen connected five-mode TI model.

Molecular orchestration only: native projection, contraction, spectral windows
and sampling are owned by the existing general MATRIX tools.
"""
import argparse,hashlib,json,os,resource,signal,socket,sys,time
from pathlib import Path


def accuracy_specification(kind):
    specifications={'energy':(6,8,36000.),'quadrature':(6,10,35000.),'basis':(8,10,35000.)}
    if kind not in specifications:raise ValueError('unknown accuracy control')
    return specifications[kind]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('campaign','source','overlay','joint','reference','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--kind',choices=('energy','quadrature','basis'),required=True)
    p.add_argument('--cpu-offset',type=int,choices=(0,32),default=0)
    a=p.parse_args()
    if socket.gethostname().split('.')[0]!='oracle':raise RuntimeError('Oracle required')
    resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
    cpus=sorted(os.sched_getaffinity(0))[a.cpu_offset:a.cpu_offset+32]
    if len(cpus)!=32:raise RuntimeError('32 distinct CPU slots required')
    os.sched_setaffinity(0,cpus)
    a.output.mkdir(parents=True,exist_ok=False)
    import numpy as np
    from scipy.linalg import eigh
    from scipy.sparse import load_npz,diags
    from scipy.special import roots_hermite
    from threadpoolctl import threadpool_limits
    sys.path[:0]=[str(a.overlay)]+[str(d) for d in (a.campaign/'packages').glob('*/src')]
    sys.path.insert(1,str(a.campaign/'benchmarks/sati_4pyrone_composite'))
    from matrix_trinity.vibronic_contracted_basis import ContractedModeProduct
    from matrix_trinity.native_pes_hamiltonian import build_native_modal_hamiltonian
    from matrix_trinity.native_pes_extension import native_core_quadrature_coordinates
    from matrix_trinity.native_tensor_operator import NativeTensorQuadratureOperator
    from matrix_trinity.vibronic_sparse import SparseVibrationalHamiltonian
    from matrix_trinity.vibronic_spectral_cache import load_gaussian_spectrum,PreparedGaussianSpectrum
    from matrix_trinity.vibronic_spectator_rates import _SpectatorOverlapKernel
    from matrix_trinity.vibronic_variational import FiniteVibrationalStates,embed_variational_states
    from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel,orient_harmonic_model
    from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR
    from matrix_architect.native_pic_field import load_native_pic_field
    from matrix_architect.native_energy_plan import CompiledNativeEnergyPlan
    from matrix_sentinel.quantum_importance import sample_integer_occupation_paired_difference
    from matrix_gaussian.fchk import read_gaussian_fchk
    from matrix_gf.harmonic import CM_PER_HARTREE
    from composite_frequency_fgr_proxy import S0_FCHK,T1_FCHK,RESULTS,aligned_model_inputs
    from control_joint_native_representation import embed_block_vectors
    from run_joint_native_block import safe
    cap,quadrature,energy_ceiling=accuracy_specification(a.kind)
    start=time.perf_counter()
    report=dict(completed=False,accuracy_kind=a.kind,memory_gib=128,threads=32,
        cpu_affinity=cpus,time_budget_seconds=1200,retained_levels=28,
        expanded_raw_ho_cap=cap,added_quadrature_order=quadrature,
        contracted_energy_ceiling_cm=energy_ceiling,new_electronic_points=0,
        new_analytic_potential_evaluations=0,stages=[],core_modified=False,
        potential_modified=False,full_five_mode_convergence_certified=False,
        reference_directory=str(a.reference))
    def write(name,data):
        path=a.output/name;tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(safe(data),indent=2,allow_nan=False)+'\n');tmp.replace(path)
    def stage(name,**data):
        row=dict(stage=name,elapsed_seconds=time.perf_counter()-start,**data)
        report['stages'].append(row);write('progress.json',report)
        print(json.dumps(safe(row)),flush=True)
    def expired(*_):raise TimeoutError('1200 second single accuracy control budget exhausted')
    signal.signal(signal.SIGALRM,expired);signal.alarm(1200)
    try:
        with threadpool_limits(32):
            ref=json.loads((a.reference/'result.json').read_text())
            parent=json.loads((a.joint/'result.json').read_text())
            if not ref['completed'] or not parent['completed']:raise ValueError('completed references required')
            if a.kind=='basis':
                if (ref.get('accuracy_kind')!='quadrature' or ref['expanded_raw_ho_cap']!=6
                        or ref['retained_levels']!=28 or ref['added_quadrature_order']!=10
                        or ref['contracted_energy_ceiling_cm']!=35000.):
                    raise ValueError('basis control requires completed raw6/GH10/28/E35 reference')
                reference_spectrum=a.reference/ref['expanded_spectrum_file']
            else:
                if (ref.get('raw_ho_occupation_controls')!=[6]
                        or ref['added_quadrature_order']!=8
                        or ref['contracted_energy_ceiling_cm']!=35000.
                        or 28 not in ref['retained_level_controls']):
                    raise ValueError('energy/quadrature control requires raw6/GH8/28/E35 reference')
                reference_spectrum=a.reference/'raw6-levels28-E35-spectrum.npz'
            directory=a.campaign/'controls/S0-E50000'
            info=json.loads((directory/'hamiltonian.json').read_text())
            with np.load(directory/'basis.npz') as data:cb=data['basis'];cf=data['frequencies_cm']
            core=SparseVibrationalHamiltonian(cb,cf,load_npz(directory/'matrix.npz'),info)
            cs=load_gaussian_spectrum(directory/'prepared-spectrum')
            manifest=json.loads((a.source/'paper-models/manifest.json').read_text())
            field_path=Path(next(r for r in manifest['states'] if r['state']=='S0')['field'])
            frame_path=a.source/'final/S0/one-dimensional/frame.npz'
            report.update(field_sha256=hashlib.sha256(field_path.read_bytes()).hexdigest(),
                frame_sha256=hashlib.sha256(frame_path.read_bytes()).hexdigest(),
                core_hamiltonian_sha256=core.fingerprint)
            for key in ('field_sha256','frame_sha256','core_hamiltonian_sha256'):
                if report[key]!=ref[key]:raise ValueError('reference identity differs: '+key)
            if cs.hamiltonian_sha256!=core.fingerprint:raise ValueError('core spectrum identity differs')
            for key in ('field_sha256','core_hamiltonian_sha256'):
                if report[key]!=parent[key]:raise ValueError('original joint identity differs: '+key)
            identity=json.loads((a.joint/'core-potential-identity-check.json').read_text())
            if not identity['passed'] or identity['expected_identity']['frame_sha256']!=report['frame_sha256']:
                raise ValueError('joint frame identity differs')
            with np.load(frame_path) as data:
                xyz0=data['reference_angstrom'];disp=data['displacements_angstrom']
                frequencies=data['frequencies_cm']
            cmodes=np.array([19,21,22]);added=np.array([16,20]);active=np.r_[cmodes,added]
            field=load_native_pic_field(field_path);plan=CompiledNativeEnergyPlan(field);origin=field.energy(xyz0)
            def potential(q,modes):
                xyz=xyz0+np.einsum('pm,mac->pac',q,disp[modes])
                report['new_analytic_potential_evaluations']+=len(q)
                return (plan.energies(xyz,workers=32)-origin)*CM_PER_HARTREE
            with np.load(a.reference/'block-states.npz') as data:
                old_basis=data['common_basis'];old_e=data['new_energies_cm'][:28]
                old_u=data['new_vectors'][:,:28]
            if a.kind=='energy':basis=old_basis;ne=old_e;nv=old_u
            else:
                pair=build_native_modal_hamiltonian(frequencies[added],lambda q:potential(q,added),
                    potential_identifier=report['field_sha256'],maximum_total_quanta=cap,
                    maximum_harmonic_energy_cm=float(cap*max(frequencies[added])+1),
                    quadrature_points=quadrature,maximum_states=64,maximum_grid_points=128,
                    maximum_workspace_bytes=1024**3)
                basis=pair.basis;ne,nv=eigh(pair.dense_matrix_view);ne=ne[:28];nv=nv[:,:28]
            old_u=embed_block_vectors(old_basis,old_u,basis)
            np.savez(a.output/'block-states.npz',common_basis=basis,new_energies_cm=ne,
                new_vectors=nv,frequencies_cm=frequencies[added])
            old=ContractedModeProduct(cs.energies_cm,cs.eigenvectors,old_e,35000.,
                maximum_states=30000,maximum_workspace_bytes=64*1024**3)
            new=ContractedModeProduct(cs.energies_cm,cs.eigenvectors,ne,energy_ceiling,
                maximum_states=30000,maximum_workspace_bytes=64*1024**3)
            used=int(max(old.counts.max(),new.counts.max()));nodes=48**3
            stage('accuracy spaces',reference_states=old.size,expanded_states=new.size,
                common_ho_rows=len(basis),retained_levels=28)
            def functions(maximum,count):
                x,w=roots_hermite(count);v=np.empty((maximum+1,count));v[0]=np.pi**(-.25)
                if maximum:v[1]=np.sqrt(2)*x*v[0]
                for n in range(2,maximum+1):v[n]=np.sqrt(2/n)*x*v[n-1]-np.sqrt((n-1)/n)*v[n-2]
                return v*np.sqrt(w)
            cached=np.load(a.reference/'core-functions.npy',mmap_mode='r')
            cfunctions=np.lib.format.open_memmap(a.output/'core-functions.npy',mode='w+',dtype=float,shape=(used,nodes))
            reused=min(used,len(cached));cfunctions[:reused]=cached[:reused]
            if reused<used:
                cop=NativeTensorQuadratureOperator(cb,[functions(int(cb[:,i].max()),48) for i in range(3)],
                    np.zeros(nodes),reference=core.matrix_cm,maximum_workspace_bytes=64*1024**3,maximum_batch_size=16)
                for first in range(reused,used,16):
                    last=min(first+16,used);cfunctions[first:last]=cop.evaluate_grid(cs.eigenvectors[:,first:last]).T
            if a.kind=='energy':residual_path=a.joint/'joint-residual.npy'
            elif a.kind=='basis':residual_path=Path(ref['residual_file'])
            else:
                coordinates=native_core_quadrature_coordinates(core)
                if len(coordinates)!=nodes:raise ValueError('core quadrature size differs')
                with np.load(a.campaign/'basis-refinement/shared/S0-core-potential.npz') as data:
                    core_values=data['potential_cm'];cache_identity=json.loads(str(data['identity_json']))
                if cache_identity!={'parent_sha256':core.fingerprint,'frame_sha256':report['frame_sha256']}:
                    raise ValueError('core potential cache identity differs')
                axis=roots_hermite(quadrature)[0]
                pair_coordinates=axis[np.array(np.unravel_index(np.arange(quadrature**2),(quadrature,)*2)).T]
                pair_values=potential(pair_coordinates,added)
                residual_path=a.output/'joint-residual.npy'
                residual=np.lib.format.open_memmap(residual_path,mode='w+',dtype=float,shape=(nodes,quadrature**2))
                for first in range(0,nodes,256):
                    last=min(first+256,nodes);q=np.zeros(((last-first)*quadrature**2,5))
                    q[:,:3]=np.repeat(coordinates[first:last],quadrature**2,axis=0)
                    q[:,3:]=np.tile(pair_coordinates,(last-first,1))
                    residual[first:last]=potential(q,active).reshape(-1,quadrature**2)-core_values[first:last,None]-pair_values[None,:]
                    if first%8192==0:stage('analytic quadrature acquisition',completed_core_nodes=last,total_core_nodes=nodes)
                residual.flush();del residual
            residual=np.load(residual_path,mmap_mode='r')
            if residual.shape!=(nodes,quadrature**2):raise ValueError('residual quadrature shape differs')
            report['residual_file']=str(residual_path)
            if a.kind=='basis':
                if ref['field_sha256']!=report['field_sha256'] or ref['frame_sha256']!=report['frame_sha256']:
                    raise ValueError('quadrature cache model identity differs')
            pop=NativeTensorQuadratureOperator(basis,[functions(int(basis[:,i].max()),quadrature) for i in range(2)],
                np.zeros(quadrature**2),reference=diags(np.zeros(len(basis))),maximum_workspace_bytes=1024**3)
            pfunctions=pop.evaluate_grid(nv).T
            h=new.project_quadrature(cfunctions,pfunctions,residual,progress=lambda data:stage('accuracy projection',**data))
            np.save(a.output/'expanded-matrix.npy',h)
            sigma=50/(2*np.sqrt(2*np.log(2)))
            target=next(r['maximum_target_cm'] for r in parent['stages'] if r['stage']=='TI doorway preflight')
            ceiling=target+10*sigma
            before=time.perf_counter();work=np.array(h,order='F')
            e,u=eigh(work,driver='evd',check_finite=False,overwrite_a=True)
            stop=np.searchsorted(e,ceiling,side='right');e=e[:stop].copy();u=u[:,:stop].copy(order='F');del work
            columns=np.linspace(0,len(e)-1,16,dtype=int);vectors=u[:,columns]
            error=float(np.max(np.linalg.norm(h@vectors-vectors*e[columns],axis=0)))
            gram=u.T@vectors;gram[columns,np.arange(len(columns))]-=1;orth=float(np.max(abs(gram)))
            if error>1e-6 or orth>1e-8:raise ArithmeticError('expanded spectral window failed qualification')
            np.savez(a.output/'expanded-spectrum.npz',energies_cm=e,eigenvectors=u)
            report['expanded_spectrum_file']='expanded-spectrum.npz'
            spectra={'expanded':PreparedGaussianSpectrum(e,u,ceiling,a.kind,{})}
            stage('expanded eigenwindow',states=new.size,levels=len(e),seconds=time.perf_counter()-before,
                sampled_residual_cm=error,sampled_orthogonality_error=orth)
            del h
            with np.load(reference_spectrum) as data:
                if data['eigenvectors'].shape[0]!=old.size:raise ValueError('reference spectrum shape differs')
                spectra['reference']=PreparedGaussianSpectrum(data['energies_cm'],data['eigenvectors'],ceiling,'reference',{})
            s,t=map(read_gaussian_fchk,(S0_FCHK,T1_FCHK));rotation,shift,*_=aligned_model_inputs(s,t)
            gap=json.loads((RESULTS/'t1_local_s0_add19_E30k_1k_seed831711.json').read_text())['electronic_gap_cm-1']
            model=HarmonicVibronicModel(s.harmonic_frequencies_cm,t.harmonic_frequencies_cm,rotation,
                np.sqrt(t.harmonic_frequencies_cm)*shift,gap,np.zeros(3),np.zeros((3,27)))
            oriented,_=orient_harmonic_model(model,'emission')
            with np.load(a.campaign/'controls/T1-initial.npz') as data:
                initial=FiniteVibrationalStates(data['basis'],data['energies_cm'],data['eigenvectors'],data['frequencies_cm'],{})
            initial=embed_variational_states(initial,t.harmonic_frequencies_cm,[9,18,22])
            full=np.zeros((len(cb)*len(basis),27),int);full[:,cmodes]=np.tile(cb,(len(basis),1))
            full[:,added]=np.repeat(basis,len(cb),axis=0)
            kernel=_SpectatorOverlapKernel(oriented,initial.basis,full,matrix_zero_tolerance=1e-5,
                maximum_grid_entries=2_000_000_000,maximum_harmonic_pairs=50_000_000,cache_components=True)
            coefficients=initial.eigenvectors[:,0]
            if not np.any(coefficients.imag):coefficients=coefficients.real
            vacuum=int(np.flatnonzero(np.all(initial.basis==0,axis=1))[0])
            contraction=kernel.prepare_contraction(coefficients,vacuum,maximum_workspace_bytes=8*1024**3)
            bath=np.setdiff1d(np.arange(27),active)
            if float(initial.energies_cm[0]-oriented.electronic_gap_cm-.5*oriented.final_frequencies_cm[bath].sum())!=target:
                raise ValueError('reference energy origin differs')
            products={'reference':old,'expanded':new};pair_vectors={'reference':old_u,'expanded':nv}
            coupling=(46.6/CM_PER_HARTREE)**2;cache={}
            def values(occupation):
                key=tuple(map(int,occupation))
                if key not in cache:
                    raw,_=contraction(bath,np.asarray(occupation,int));raw=raw.reshape(len(basis),len(cb))
                    energy=target-oriented.final_frequencies_cm[bath]@occupation;out={}
                    for label,product in products.items():
                        packet=product.project((pair_vectors[label].conj().T@raw).reshape(-1,1))
                        result=spectra[label].evaluate(packet,np.array([energy]),sigma_cm=sigma,tolerance_per_strength=1e-18,workers=32)
                        if not result['accepted'][0]:raise ArithmeticError('accuracy spectral tail not accepted')
                        out[label]=coupling*float(result['densities_per_cm'][0])
                    cache[key]=out
                    if len(cache)%128==0:stage('accuracy sampling',unique_packets=len(cache))
                return cache[key]
            proposal=json.loads((a.campaign/'basis-refinement/S0-mode17-cap05/result.json').read_text())['comparisons'][0]['importance']['diagnostics']
            old_bath=np.setdiff1d(np.arange(27),[19,21,22,16]);keep=np.searchsorted(old_bath,bath)
            sample=sample_integer_occupation_paired_difference(oriented.final_frequencies_cm[bath],np.zeros((len(bath),len(bath))),
                reference_observable=lambda rows:np.array([values(row)['reference'] for row in rows]),
                expanded_observable=lambda rows:np.array([values(row)['expanded'] for row in rows]),
                proposal_means=np.asarray(proposal['proposal_means'])[keep],defensive_means=np.asarray(proposal['defensive_means'])[keep],
                poisson_fraction=proposal['poisson_fraction'],defensive_fraction=proposal['defensive_fraction'],
                max_total_quanta=45,energy_max_cm=50000.,replicas=16,samples_per_replica=128,batch_size=8,seed=125102602)
            estimates={label:dict(rate_s_1=GOLDEN_RULE_FACTOR*value['mean'],
                statistical_standard_error_s_1=GOLDEN_RULE_FACTOR*max(value['standard_error'],value['iid_standard_error']))
                for label,value in sample['estimates'].items() if label in ('reference','expanded')}
            delta=sample['difference'];change=GOLDEN_RULE_FACTOR*delta['mean']
            se=GOLDEN_RULE_FACTOR*max(delta['standard_error'],delta['iid_standard_error'])
            report.update(completed=True,rates=estimates,difference_s_1=change,
                difference_standard_error_s_1=se,importance=sample,
                paired_change_percent=100*change/estimates['reference']['rate_s_1'])
            write('packet-values.json',dict(occupations=list(cache),values=list(cache.values())))
            stage('paired accuracy control complete',rates=estimates,difference_s_1=change,difference_standard_error_s_1=se)
    except TimeoutError as error:report.update(stopped_at_budget=True,reason=str(error))
    except Exception as error:report.update(failed=True,reason=str(error));raise
    finally:
        report['elapsed_seconds']=time.perf_counter()-start;write('result.json',report);signal.alarm(0)


if __name__=='__main__':main()
