"""Matched common/standard VCI on one frozen 3D molecular Hamiltonian.

This is NOT the historical C3 model or the full 27-mode molecular FGR.
All inactive common coordinates are fixed at the shared midpoint. Each state
uses its full native function on that slice and its constant projected metric.
No n-mode truncation, new electronic acquisition, or intensity normalization.
"""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh,aslinearoperator
from scipy.special import voigt_profile
from threadpoolctl import threadpool_limits
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_pdvci.basis import harmonic_mode
from matrix_pdvci.operators import ProductOperator,ProductTerm
from matrix_architect.native_pic_field import load_native_pic_field
from matrix_architect.native_energy_plan import CompiledNativeEnergyPlan
from matrix_trinity.native_pes_hamiltonian import build_native_modal_hamiltonian
from matrix_trinity.common_mode_vci import CommonVCIStates
from matrix_trinity.common_mode_rates import common_vci_nonradiative_rate
from matrix_trinity.vibronic_variational import harmonic_overlap_matrix
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel


def oscillator_chart(a,b,linear):
    val,vec=np.linalg.eigh(b);root=(vec*np.sqrt(val))@vec.T
    squared,u=np.linalg.eigh(root@a@root);w=np.sqrt(squared)
    transform=root@u/np.sqrt(w)
    return w,transform,-np.linalg.solve(a,linear)


def state_object(basis,e,u,identity):
    zeros=np.zeros_like(u)
    return CommonVCIStates(basis,e,(u,zeros,zeros),identity,{})


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--shells',type=int,nargs='+',default=[14,18,22])
    parser.add_argument('--quadrature',type=int,default=36)
    parser.add_argument('--source-quadrature',type=int)
    parser.add_argument('--source-shell',type=int,default=12)
    parser.add_argument('--standard-source-shell',type=int,default=12)
    parser.add_argument('--maximum-harmonic-pairs',type=int,default=10000000)
    parser.add_argument('--overlap-method',choices=('matrix','source-first'),default='matrix')
    parser.add_argument('--modes',type=int,nargs=3,default=[14,21,23])
    parser.add_argument('--td',action='store_true')
    parser.add_argument('--source-only',action='store_true',help='Refine and checkpoint sources without rebuilding acceptors')
    parser.add_argument('--maximum-states',type=int,default=8000)
    parser.add_argument('--maximum-grid-points',type=int,default=3000000)
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args();host=platform.node()
    if (args.maximum_harmonic_pairs<1 or not 1<=args.workers<=32
            or not 1<=args.maximum_states<=24000 or not 1<=args.maximum_grid_points<=20000000):
        raise ValueError('positive overlap budget, 1--32 workers and bounded state count required')
    if host not in ('oracle.sns.it','Mac.homenet.telecomitalia.it'):raise RuntimeError('verified compute host required')
    work=Path.cwd();z=np.load(work/'common-native-cuts.npz');meta=json.loads((work/'preparation.json').read_text())
    modes=np.array(args.modes)-1
    if len(set(modes))!=3 or np.any(modes<0) or np.any(modes>=27):raise ValueError('three distinct common modes required')
    if min(args.shells)<args.source_shell:raise ValueError('acceptor shells must contain the common source shell')
    key='-'.join(map(str,args.modes));out=work/f'native-vci-qualified-{key}-q{args.quadrature}-i{args.source_shell}'
    base_output=out
    if args.source_quadrature is not None:
        out=Path(str(out)+f'-sq{args.source_quadrature}-ss{args.standard_source_shell}')
    out.mkdir(exist_ok=True)
    qeq=[-np.linalg.solve(z[s+'_kq_cm'],z[s+'_linear_cm']) for s in ('S0','T1')]
    midpoint=(qeq[0]+qeq[1])/2
    base=z['reference_angstrom']+np.einsum('m,mac->ac',midpoint,z['displacement_angstrom'])
    directions=z['displacement_angstrom'][modes];omega=z['frequencies_cm'][modes]
    sigma=50/np.sqrt(8*np.log(2));gap=-26887.248;coupling=[46.6/CM_PER_HARTREE]
    identity=hashlib.sha256(base.tobytes()+directions.tobytes()+omega.tobytes()).hexdigest()
    plans={};charts={};bmat={}
    for state in ('S0','T1'):
        path=(Path('/local/scratch/home/enzo/matrix_jobs/sati_native_zaff4_repair_20261023/zaff4-final-refinement1/paper-models')/state/'native-field.json'
            if host=='oracle.sns.it' else work/'native-fields'/state/'native-field.json')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=meta['field_hashes'][state]:raise ValueError('frozen field hash changed')
        plans[state]=CompiledNativeEnergyPlan(load_native_pic_field(path))
        a=z[state+'_kq_cm'][np.ix_(modes,modes)];b=z[state+'_kp_cm'][np.ix_(modes,modes)]
        linear=(z[state+'_kq_cm']@midpoint+z[state+'_linear_cm'])[modes]
        charts[state]=oscillator_chart(a,b,linear);bmat[state]=b
    def potential(state,q):
        xyz=base+np.einsum('pm,mac->pac',q,directions)
        return (plans[state].energies(xyz,workers=args.workers)-float(z[state+'_reference_energy_hartree']))*CM_PER_HARTREE
    wi,ci,di=charts['T1'];wf,cf,df=charts['S0']
    dimensionless=np.linalg.solve(cf,ci);shift=np.linalg.solve(cf,di-df)
    j=dimensionless*np.sqrt(wi)[None,:]/np.sqrt(wf)[:,None]
    standard_model=HarmonicVibronicModel(wi,wf,j,shift,gap,np.zeros(3),np.zeros((3,3)))
    report=dict(host=host,scope='fixed 3D common-coordinate slice, inactive coordinates frozen; not historical C3 or all-mode rate',
        modes_1based=args.modes,quadrature=args.quadrature,source_quadrature=args.source_quadrature or args.quadrature,source_shell=args.source_shell,field_hashes=meta['field_hashes'],
        common_chart_identity=identity,source_shells=dict(common=args.source_shell,standard=args.standard_source_shell),gap_final_minus_initial_cm=gap,gaussian_sigma_cm=sigma,SOC_cm=46.6,
        native_function_unchanged=True,kinetic_mixed_terms_retained=True,new_electronic_points=0,runs=[])
    if (out/'result.json').exists():report=json.loads((out/'result.json').read_text())
    def solve(state,representation,shell,ground_only=False):
        label=f'{state}-{representation}-n{shell}';cache=out/(label+'.npz')
        if not cache.exists() and state=='S0' and (base_output/(label+'.npz')).exists():
            cache=base_output/(label+'.npz')
        if cache.exists():
            with np.load(cache) as data:
                return dict(basis=data['basis'],energies=data['energies'],vectors=data['vectors'],
                    seconds=float(data['seconds']),preparation_seconds=float(data['preparation_seconds']),
                    solver_seconds=float(data['solver_seconds']),maximum_residual_cm=float(data['maximum_residual_cm']))
        started=time.perf_counter()
        w,c,d=charts[state] if representation=='standard' else (omega,np.eye(3),np.zeros(3))
        def values(q):return potential(state,d+q@c.T)
        h=build_native_modal_hamiltonian(w,values,potential_identifier=meta['field_hashes'][state]+identity+representation,
            maximum_total_quanta=shell,maximum_harmonic_energy_cm=1e6,
            quadrature_points=(args.source_quadrature or args.quadrature) if ground_only else args.quadrature,
            maximum_states=args.maximum_states,maximum_grid_points=args.maximum_grid_points,maximum_workspace_bytes=16*1024**3,
            batch_size=512,projection_method='tensor',action_only=ground_only)
        matrix=h.operator_cm if ground_only else h.matrix_cm.toarray()
        if representation=='common':
            local=tuple(harmonic_mode(float(x),label=str(i),active_size=shell+1,virtual_size=shell+1) for i,x in enumerate(w))
            terms=[ProductTerm(.5*(bmat[state][i,i]-w[i]),((i,'p_p'),)) for i in range(3)]
            terms += [ProductTerm(bmat[state][i,k],((i,'p'),(k,'p'))) for i in range(3) for k in range(i+1,3)]
            correction=ProductOperator(local,tuple(terms)).sparse_matrix(tuple(map(tuple,h.basis)))
            if np.max(abs(correction.data.imag),initial=0)>1e-10:raise ValueError('real molecular kinetic action required')
            matrix=(matrix+aslinearoperator(correction.real) if ground_only else matrix+correction.real.toarray())
        preparation=time.perf_counter()-started
        with threadpool_limits(limits=args.workers):
            if ground_only:
                e,u=eigsh(matrix,k=1,which='SA',tol=1e-11,maxiter=1000,
                    v0=np.random.default_rng(20261027).normal(size=len(h.basis)))
            else:
                e,u=eigh(matrix,check_finite=False,driver='evr')
        solved=time.perf_counter()-started
        ids=np.unique([0,len(e)-1,int(np.argmin(abs(e-(e[0]-gap))))])
        residual=float(np.max(np.linalg.norm(matrix@u[:,ids]-u[:,ids]*e[ids],axis=0)))
        if residual>1e-5:raise ArithmeticError('finite VCI residual exceeds qualification tolerance')
        result=dict(basis=h.basis,energies=e,vectors=u,seconds=solved,
            preparation_seconds=preparation,solver_seconds=solved-preparation,maximum_residual_cm=residual)
        np.savez_compressed(cache,**result)
        print(json.dumps(dict(stage='VCI solved',state=state,representation=representation,shell=shell,
            size=len(h.basis),seconds=solved,residual_cm=residual)),flush=True)
        return result
    source={rep:solve('T1',rep,args.source_shell if rep=='common' else args.standard_source_shell,True) for rep in ('common','standard')}
    if args.source_only:
        report['source_only'] = True
        report['source_basis_sizes'] = {rep:len(value['basis']) for rep,value in source.items()}
        (out/'result.json').write_text(json.dumps(report,indent=2)+'\n')
        return
    for shell in args.shells:
        if any(row['shell']==shell for row in report['runs']):continue
        pair={};spectra={};grid=np.linspace(-35000,35000,14001)
        for rep in ('common','standard'):
            final=solve('S0',rep,shell);initial=source[rep]
            overlap_started=time.perf_counter()
            f=state_object(final['basis'],final['energies'],final['vectors'],identity+rep)
            if rep=='common':
                initial_wave=initial['vectors'];initial_basis=initial['basis']
            else:
                if args.overlap_method=='source-first':
                    from matrix_trinity.gaussian_source_polynomial import GaussianSourceAmplitude
                    from matrix_trinity.vibronic_harmonic import harmonic_gaussian_generator
                    generator=harmonic_gaussian_generator(standard_model)
                    amplitude=GaussianSourceAmplitude(initial['basis'],initial['vectors'][:,0],final['basis'],
                        maximum_integrals=args.maximum_harmonic_pairs,maximum_workspace_bytes=16*1024**3)
                    initial_wave=amplitude.evaluate(generator['matrix'],generator['linear'],
                        np.exp(generator['log_ground']))[:,None]
                else:
                    overlap,_=harmonic_overlap_matrix(standard_model,initial['basis'],final['basis'],
                        maximum_grid_entries=300000000,maximum_harmonic_pairs=args.maximum_harmonic_pairs)
                    initial_wave=overlap@initial['vectors']
                initial_basis=final['basis']
            initial_state=state_object(initial_basis,initial['energies'],initial_wave,identity+rep)
            overlap_seconds=time.perf_counter()-overlap_started
            rate_started=time.perf_counter()
            rate=common_vci_nonradiative_rate(initial_state,f,electronic_gap_cm=gap,
                coupling_hartree=coupling,gaussian_sigma_cm=sigma)
            strength=rate['lines']['population_weighted_strengths'].ravel()
            lines=rate['lines']['wavenumbers_cm'].ravel()
            spectra[rep]=np.zeros(len(grid))
            for start in range(0,len(lines),128):
                take=slice(start,start+128)
                spectra[rep]+=voigt_profile(grid[:,None]-lines[None,take],sigma,0)@strength[take]
            row=dict(rate_s_1=rate['rate_s_1'],finite_strength_sum=rate['diagnostics']['finite_strength_sum'],
                overlap_method='identity' if rep=='common' else args.overlap_method,
                source_energy_cm=float(initial['energies'][0]),final_ground_energy_cm=float(final['energies'][0]),
                overlap_seconds=overlap_seconds,rate_and_spectrum_seconds=time.perf_counter()-rate_started,
                source_preparation_and_solve_seconds=initial['seconds'],acceptor_preparation_and_solve_seconds=final['seconds'],
                source_states=len(initial['basis']),acceptor_states=len(final['basis']),Duschinsky_used=rep=='standard')
            if args.td:
                try:
                    td=common_vci_nonradiative_rate(initial_state,f,electronic_gap_cm=gap,coupling_hartree=coupling,
                        gaussian_sigma_cm=sigma,method='TD',times_fs=np.arange(16385)*.125)
                    row['TD_rate_s_1']=td['rate_s_1'];row['TI_TD_relative_difference']=abs(td['rate_s_1']-rate['rate_s_1'])/max(abs(rate['rate_s_1']),1e-300)
                except FloatingPointError as error:
                    row['TD_qualified']=False;row['TD_failure']=str(error)
            pair[rep]=row
        denominator=pair['standard']['rate_s_1']
        row=dict(shell=shell,**pair,rate_relative_difference=abs(pair['common']['rate_s_1']-denominator)/max(abs(denominator),1e-300),
            spectral_L1_difference=float(np.sum(abs(spectra['common']-spectra['standard']))/np.sum(abs(spectra['standard']))),
            finite_basis_convergence_certified=False)
        report['runs'].append(row)
        np.savez_compressed(out/f'spectra-n{shell}.npz',grid_cm=grid,common=spectra['common'],standard=spectra['standard'])
        (out/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(row),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
