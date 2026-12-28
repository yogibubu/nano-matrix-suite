#!/usr/bin/env python3
"""Paired raw-HO and retained-level controls using the saved native quadrature.

The old and new 2D eigenspaces need not be nested. Their source vectors are
contracted separately from one common HO doorway, using the general tools.
"""
import argparse,hashlib,json,os,resource,signal,socket,sys,time
from pathlib import Path


def embed_block_vectors(source_basis,source_vectors,target_basis):
    import numpy as np
    lookup={tuple(row):i for i,row in enumerate(target_basis)}
    try:rows=[lookup[tuple(row)] for row in source_basis]
    except KeyError as error:raise ValueError('common HO basis must contain every source row') from error
    result=np.zeros((len(target_basis),source_vectors.shape[1]),dtype=source_vectors.dtype)
    result[rows]=source_vectors
    return result


def retained_level_specifications(levels):
    levels=tuple(levels)
    if len(levels)!=3 or not 8<=levels[0]<levels[1]<levels[2]<=28:
        raise ValueError('three increasing retained counts between eight and 28 required')
    return levels


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('campaign','source','overlay','joint','reference','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--energy-controls',type=Path,help='Completed raw6/18 calculation to replay at 34000, 35000 and 36000 cm^-1')
    p.add_argument('--level-controls',type=Path,help='Completed energy replay qualifying the 35000 cm^-1 retained-level controls')
    p.add_argument('--retained-levels',type=int,nargs=3,default=[18,21,24])
    p.add_argument('--level-reference',type=Path,help='Completed retained-level run supplying the first requested spectrum')
    a=p.parse_args()
    if a.energy_controls and a.level_controls:p.error('select either energy or retained-level controls')
    levels_requested=retained_level_specifications(a.retained_levels)
    if (a.level_reference or levels_requested!=(18,21,24)) and not a.level_controls:
        p.error('retained-level options require level controls')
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
    from matrix_trinity.native_pes_hamiltonian import build_native_modal_hamiltonian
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
    from control_joint_native_block import nested_rows
    from run_joint_native_block import safe
    start=time.perf_counter()
    report=dict(completed=False,memory_gib=128,threads=32,dense_driver='evd',
        new_electronic_points=0,new_analytic_potential_evaluations=0,controls=[],stages=[],
        contracted_energy_ceiling_cm=36000.,added_quadrature_order=8,
        raw_ho_occupation_controls=[4,6],retained_level_controls=[15,18],
        shared_native_quadrature_reused=True,quadrature_convergence_certified=False,
        full_five_mode_convergence_certified=False)
    def write(name,data):
        path=a.output/name;tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(safe(data),indent=2,allow_nan=False)+'\n');tmp.replace(path)
    def stage(name,**data):
        row=dict(stage=name,elapsed_seconds=time.perf_counter()-start,**data)
        report['stages'].append(row);write('progress.json',report);print(json.dumps(safe(row)),flush=True)
    def expired(*_):raise TimeoutError('1200 second raw-representation control budget exhausted')
    signal.signal(signal.SIGALRM,expired);signal.alarm(1200)
    try:
        with threadpool_limits(32):
            parent=json.loads((a.joint/'result.json').read_text())
            reference=json.loads((a.reference/'result.json').read_text())
            if not parent['completed'] or not reference['completed']:raise ValueError('completed references required')
            directory=a.campaign/'controls/S0-E50000';info=json.loads((directory/'hamiltonian.json').read_text())
            with np.load(directory/'basis.npz') as data:cb=data['basis'];cf=data['frequencies_cm']
            core=SparseVibrationalHamiltonian(cb,cf,load_npz(directory/'matrix.npz'),info)
            cs=load_gaussian_spectrum(directory/'prepared-spectrum')
            if (core.fingerprint!=parent['core_hamiltonian_sha256'] or cs.hamiltonian_sha256!=core.fingerprint
                    or reference['core_hamiltonian_sha256']!=core.fingerprint):raise ValueError('core identity differs')
            manifest=json.loads((a.source/'paper-models/manifest.json').read_text())
            f=next(r for r in manifest['states'] if r['state']=='S0')
            digest=hashlib.sha256(Path(f['field']).read_bytes()).hexdigest()
            if digest!=parent['field_sha256'] or digest!=reference['field_sha256']:raise ValueError('frozen field differs')
            field=load_native_pic_field(f['field']);plan=CompiledNativeEnergyPlan(field)
            frame_path=a.source/'final/S0/one-dimensional/frame.npz'
            frame_digest=hashlib.sha256(frame_path.read_bytes()).hexdigest()
            identity=json.loads((a.joint/'core-potential-identity-check.json').read_text())
            if not identity['passed'] or identity['expected_identity']['frame_sha256']!=frame_digest:
                raise ValueError('shared frame identity differs')
            with np.load(frame_path) as data:
                xyz0=data['reference_angstrom'];displacements=data['displacements_angstrom'];frequencies=data['frequencies_cm']
            cmodes=np.array([19,21,22]);added=np.array([16,20]);active=np.r_[cmodes,added]
            origin=field.energy(xyz0)
            report.update(field_sha256=digest,frame_sha256=frame_digest,core_hamiltonian_sha256=core.fingerprint)
            def pair_potential(q):
                xyz=xyz0+np.einsum('pm,mac->pac',q,displacements[added])
                report['new_analytic_potential_evaluations']+=len(q)
                return (plan.energies(xyz,workers=32)-origin)*CM_PER_HARTREE
            pairs=[]
            for cap in (4,6):
                h=build_native_modal_hamiltonian(frequencies[added],pair_potential,potential_identifier=digest,
                    maximum_total_quanta=cap,maximum_harmonic_energy_cm=float(cap*max(frequencies[added])+1),
                    quadrature_points=8,maximum_states=64,maximum_grid_points=128,maximum_workspace_bytes=1024**3)
                e,u=eigh(h.dense_matrix_view);pairs.append((h.basis,e,u))
            old_basis,oe,ov=pairs[0];basis,ne,nv=pairs[1]
            with np.load(a.joint/'added-block.npz') as data:
                if not np.array_equal(data['basis'],old_basis):raise ValueError('original added basis differs')
                old_eight=data['energies_cm'];old_vectors=data['eigenvectors']
            ov[:,:8]*=np.sign(np.sum(ov[:,:8]*old_vectors,axis=0))
            if np.max(abs(ov[:,:8]-old_vectors))>1e-10 or max(abs(oe[:8]-old_eight))>1e-8:
                raise ValueError('original low block eigenstates differ')
            oe[:8]=old_eight;ov[:,:8]=old_vectors
            old_embedded=embed_block_vectors(old_basis,ov,basis)
            report['ordered_first15_pair_energy_change_cm']=float(max(abs(ne[:15]-oe[:15])))
            np.savez(a.output/'block-states.npz',common_basis=basis,old_energies_cm=oe,old_vectors=old_embedded,
                new_energies_cm=ne,new_vectors=nv,frequencies_cm=frequencies[added])
            products={};pair_vectors={}
            for label,e,u,levels in [('raw4-levels15',oe,old_embedded,15),
                    ('raw6-levels15',ne,nv,15),('raw6-levels18',ne,nv,18)]:
                products[label]=ContractedModeProduct(cs.energies_cm,cs.eigenvectors,e[:levels],36000.,
                    maximum_states=24000,maximum_workspace_bytes=64*1024**3)
                pair_vectors[label]=u[:,:levels]
            largest=products['raw6-levels18'];used=max(int(p.counts.max()) for p in products.values());nodes=48**3
            if a.energy_controls:
                saved=json.loads((a.energy_controls/'result.json').read_text())
                for key in ('field_sha256','frame_sha256','core_hamiltonian_sha256'):
                    if saved.get(key)!=report[key]:raise ValueError('energy replay identity differs: '+key)
                if not saved['completed'] or saved['contracted_energy_ceiling_cm']!=36000.:
                    raise ValueError('completed 36000 cm^-1 representation control required')
                with np.load(a.energy_controls/'block-states.npz') as data:
                    if (not np.array_equal(data['common_basis'],basis)
                            or not np.allclose(data['new_energies_cm'],ne,rtol=0,atol=1e-8)
                            or not np.allclose(data['new_vectors'],nv,rtol=0,atol=1e-10)):
                        raise ValueError('energy replay block states differ')
                products={f'raw6-levels18-E{energy//1000}':ContractedModeProduct(
                    cs.energies_cm,cs.eigenvectors,ne[:18],float(energy),maximum_states=24000,
                    maximum_workspace_bytes=64*1024**3) for energy in (34000,35000,36000)}
                pair_vectors={label:nv[:,:18] for label in products}
                largest=products['raw6-levels18-E36'];used=int(largest.counts.max())
                report.update(raw_ho_occupation_controls=[6],retained_level_controls=[18],
                    contraction_energy_controls_cm=[34000.,35000.,36000.],saved_joint_matrix_reused=True)
            if a.level_controls:
                saved=json.loads((a.level_controls/'result.json').read_text())
                for key in ('field_sha256','frame_sha256','core_hamiltonian_sha256'):
                    if saved.get(key)!=report[key]:raise ValueError('level control identity differs: '+key)
                if not saved['completed'] or not any(
                        c['reference']=='raw6-levels18-E35' and c['expanded']=='raw6-levels18-E36'
                        and c['estimated_local_control_pass'] for c in saved['controls']):
                    raise ValueError('qualified 35000 to 36000 cm^-1 energy control required')
                with np.load(a.level_controls/'block-states.npz') as data:
                    if (not np.array_equal(data['common_basis'],basis)
                            or not np.allclose(data['new_energies_cm'],ne,rtol=0,atol=1e-8)
                            or not np.allclose(data['new_vectors'],nv,rtol=0,atol=1e-10)):
                        raise ValueError('retained-level block states differ')
                level_reference=a.level_reference or a.level_controls
                ref=json.loads((level_reference/'result.json').read_text())
                if (not ref['completed'] or ref['raw_ho_occupation_controls']!=[6]
                        or ref['added_quadrature_order']!=8
                        or levels_requested[0] not in ref['retained_level_controls']
                        or any(ref.get(key)!=report[key] for key in
                            ('field_sha256','frame_sha256','core_hamiltonian_sha256'))):
                    raise ValueError('completed identical raw6 reference with requested baseline required')
                products={f'raw6-levels{levels}-E35':ContractedModeProduct(
                    cs.energies_cm,cs.eigenvectors,ne[:levels],35000.,maximum_states=28000,
                    maximum_workspace_bytes=64*1024**3) for levels in levels_requested}
                pair_vectors={label:nv[:,:len(product.counts)] for label,product in products.items()}
                largest=products[f'raw6-levels{levels_requested[-1]}-E35'];used=int(largest.counts.max())
                report.update(raw_ho_occupation_controls=[6],retained_level_controls=list(levels_requested),
                    contracted_energy_ceiling_cm=35000.,contraction_energy_controls_cm=[35000.],
                    reference_energy_control=str(a.level_controls),reference_levels=str(level_reference),
                    maximum_contracted_states=28000,saved_joint_matrix_reused=False)
            stage('raw representation spaces',states={k:p.size for k,p in products.items()},
                  first15_pair_energy_change_cm=report['ordered_first15_pair_energy_change_cm'])
            old_functions=np.load((a.energy_controls or a.level_reference or a.level_controls or a.reference)/'core-functions.npy',mmap_mode='r')
            cfunctions=np.lib.format.open_memmap(a.output/'core-functions.npy',mode='w+',dtype=float,shape=(used,nodes))
            reused=min(used,len(old_functions));cfunctions[:reused]=old_functions[:reused]
            def functions(maximum,count=8):
                x,w=roots_hermite(count);v=np.empty((maximum+1,count));v[0]=np.pi**(-.25)
                if maximum:v[1]=np.sqrt(2)*x*v[0]
                for n in range(2,maximum+1):v[n]=np.sqrt(2/n)*x*v[n-1]-np.sqrt((n-1)/n)*v[n-2]
                return v*np.sqrt(w)
            if reused<used:
                core_functions=[functions(int(cb[:,i].max()),48) for i in range(3)]
                core_op=NativeTensorQuadratureOperator(cb,core_functions,np.zeros(nodes),reference=core.matrix_cm,
                    maximum_workspace_bytes=64*1024**3,maximum_batch_size=16)
                for first in range(reused,used,16):
                    last=min(first+16,used)
                    cfunctions[first:last]=core_op.evaluate_grid(cs.eigenvectors[:,first:last]).T
            fp=[functions(int(basis[:,i].max())) for i in range(2)]
            op=NativeTensorQuadratureOperator(basis,fp,np.zeros(64),reference=diags(np.zeros(len(basis))),maximum_workspace_bytes=1024**3)
            pf=op.evaluate_grid(nv[:,:len(largest.counts)]).T
            old_pf=op.evaluate_grid(old_embedded[:,:8]).T
            residual=np.load(a.joint/'joint-residual.npy',mmap_mode='r')
            audit=ContractedModeProduct(cs.energies_cm[:16],cs.eigenvectors[:,:16],oe[:8],34000.)
            audit_h=audit.project_quadrature(cfunctions[:16],old_pf,residual)
            original_counts=np.load(a.joint/'contracted-basis.npz')['counts'];offsets=np.r_[0,np.cumsum(original_counts)]
            original_rows=np.concatenate([offsets[j]+np.arange(16) for j in range(8)])
            original_h=np.load(a.joint/'joint-matrix.npy',mmap_mode='r')
            error=float(np.max(abs(audit_h-original_h[np.ix_(original_rows,original_rows)])))
            if error>1e-7:raise ArithmeticError('common native residual does not reproduce original core/block interactions')
            report['sampled_original_matrix_maximum_difference_cm']=error
            stage('shared quadrature validated',parent_projection_difference_cm=error,reused_core_functions=reused)
            if a.energy_controls:
                h=np.load(a.energy_controls/'largest-matrix.npy',mmap_mode='r')
                if h.shape!=(largest.size,largest.size):raise ValueError('saved raw6 matrix shape differs')
                stage('saved raw6 matrix reused',states=largest.size)
            else:
                h=largest.project_quadrature(cfunctions[:int(largest.counts.max())],pf,residual,
                    progress=lambda data:stage('raw6 projection',**data))
                np.save(a.output/'largest-matrix.npy',h)
            sigma=50/(2*np.sqrt(2*np.log(2)))
            target=next(r['maximum_target_cm'] for r in parent['stages'] if r['stage']=='TI doorway preflight')
            ceiling=target+10*sigma;spectra={}
            baseline='raw6-levels18-E36' if a.energy_controls else 'raw4-levels15'
            saved_spectrum=(a.energy_controls/'raw6-levels18-spectrum.npz' if a.energy_controls
                else a.reference/'levels15-E36-spectrum.npz')
            if a.level_controls:
                baseline=f'raw6-levels{levels_requested[0]}-E35'
                saved_spectrum=level_reference/(baseline+'-spectrum.npz')
            with np.load(saved_spectrum) as data:
                if data['eigenvectors'].shape[0]!=products[baseline].size:raise ValueError('saved representation subspace differs')
                spectra[baseline]=PreparedGaussianSpectrum(data['energies_cm'],data['eigenvectors'],ceiling,baseline,{})
            for label in products:
                if label==baseline:continue
                rows=nested_rows(largest,products[label]);before=time.perf_counter()
                work=np.array(h[np.ix_(rows,rows)],order='F')
                e,u=eigh(work,driver='evd',check_finite=False,overwrite_a=True)
                count=np.searchsorted(e,ceiling,side='right');e=e[:count].copy();u=u[:,:count].copy(order='F');del work
                columns=np.linspace(0,len(e)-1,16,dtype=int);vector=u[:,columns]
                err=float(np.max(np.linalg.norm(h[np.ix_(rows,rows)]@vector-vector*e[columns],axis=0)))
                gram=u.T@vector;gram[columns,np.arange(len(columns))]-=1
                orth=float(np.max(abs(gram)))
                if err>1e-6 or orth>1e-8:raise ArithmeticError('raw-representation eigenspectrum did not qualify')
                np.savez(a.output/(label+'-spectrum.npz'),energies_cm=e,eigenvectors=u)
                spectra[label]=PreparedGaussianSpectrum(e,u,ceiling,label,{})
                stage('raw6 eigenwindow',label=label,states=products[label].size,levels=len(e),
                      seconds=time.perf_counter()-before,sampled_residual_cm=err,sampled_orthogonality_error=orth)
            del h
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
                raise ValueError('source energy origin differs')
            cache={};coupling=(46.6/CM_PER_HARTREE)**2
            def values(occupation):
                key=tuple(map(int,occupation))
                if key not in cache:
                    raw,_=contraction(bath,np.asarray(occupation,int));raw=raw.reshape(len(basis),len(cb))
                    energy=target-oriented.final_frequencies_cm[bath]@occupation;out={}
                    for label,product in products.items():
                        modal=pair_vectors[label].conj().T@raw;packet=product.project(modal.reshape(-1,1))
                        value=spectra[label].evaluate(packet,np.array([energy]),sigma_cm=sigma,tolerance_per_strength=1e-18,workers=32)
                        if not value['accepted'][0]:raise ArithmeticError('raw-representation Gaussian window tail not accepted')
                        out[label]=coupling*float(value['densities_per_cm'][0])
                    cache[key]=out
                    if len(cache)%64==0:
                        write('packet-values.json',dict(occupations=list(cache),values=list(cache.values())))
                        stage('raw representation sampling',unique_packets=len(cache))
                return cache[key]
            proposal=json.loads((a.campaign/'basis-refinement/S0-mode17-cap05/result.json').read_text())['comparisons'][0]['importance']['diagnostics']
            old_bath=np.setdiff1d(np.arange(27),[19,21,22,16]);keep=np.searchsorted(old_bath,bath)
            labels=list(products)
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
                    estimated_absolute_change_upper_s_1=abs(change)+3*se,
                    estimated_local_control_pass=bool(abs(change)+3*se<=1000.),local_threshold_s_1=1000.,importance=sample)
                report['controls'].append(row);stage('raw representation control complete',**{k:v for k,v in row.items() if k!='importance'})
            report['completed']=True
            report['declared_local_controls_passed']=all(c['estimated_local_control_pass'] for c in report['controls'][:2])
    except TimeoutError as error:report.update(stopped_at_budget=True,reason=str(error))
    except Exception as error:report.update(failed=True,reason=str(error));raise
    finally:
        report['elapsed_seconds']=time.perf_counter()-start;write('result.json',report);signal.alarm(0)


if __name__=='__main__':main()
