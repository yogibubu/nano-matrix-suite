"""Checkpoint-based experimental qualification; no new electronic calculations."""
from __future__ import annotations
import argparse,cProfile,hashlib,importlib.util,json,os,platform,statistics,threading,time
from pathlib import Path
from copy import deepcopy
import numpy as np
from threadpoolctl import threadpool_limits
from matrix_numerics.least_squares import CovarianceWhitening
from matrix_rovib import fit_global_lam_spectra,solve_lam_rotation,select_spectral_parameters
from matrix_rovib.lam_fit import (_lam_variable,_apply_lam_variables,track_lam_rotation_states,
    _projected_coupled_factors)
from matrix_rovib.lam_global_fit import _backend,_measure

ROOT=Path(__file__).resolve().parents[2]
CASE=ROOT/'examples/lock/acetone_qm_blind'
CHECKPOINT=ROOT/'docs/reports/lock_acetone_qm_blind_20261018.json'


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def module():
    spec=importlib.util.spec_from_file_location('acetone_existing_model',CASE/'run.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod


def case():
    mod=module();seed,data=mod._inputs(CASE);surface=mod._surface(seed,24)
    reference,observations=mod._bind(surface,data,1,100.)
    source=json.loads(CHECKPOINT.read_text());records=source['fitted']['result']['variables']
    scales=[.01,.01,.01,.05,.03,.05,100000.]
    # Preserve the physical domain declared in the original example, which
    # is not repeated in its older result-only parameter checkpoint.
    bounds=[(.85,1.15)]*3+[(.6,1.4),(.75,1.25),(.5,1.5),(-900000.,900000.)]
    variables=[dict(name=r['name'],path=r['path'],initial=r['value'],scale=scales[k],prior=r['prior'],
                    lower=bounds[k][0],upper=bounds[k][1]) for k,r in enumerate(records)]
    normalized=tuple(_lam_variable(v,surface,k,{}) for k,v in enumerate(variables))
    values=np.array([v['initial'] for v in variables])
    accepted_surface=_apply_lam_variables(surface,normalized,values)
    accepted=solve_lam_rotation(accepted_surface,j_values=tuple(reference.blocks),lam_state_count=36,
        diagonalizer_backend='scipy',workers=1)
    selected={j:set() for j in reference.blocks}
    for row in observations:
        for side in ('lower','upper'):selected[row[side]['J']].add(row[side]['reference_index'])
    mapping,diagnostic=track_lam_rotation_states(reference,accepted,diagnostic_indices=selected,subspace_gap_MHz=1.e-6)
    for i,row in enumerate(observations):
        row['role']='validation' if i%5==2 else 'training'
        for side in ('lower','upper'):
            row[side]['reference_index']=mapping[row[side]['J']][row[side]['reference_index']]
    local=dict(schema='matrix.lock.lam_spectral_fit.v1',lam_states=36,variables=variables,
        observations=observations,options=dict(jacobian_scheme='analytic',basis_response_states=576,
        tracking='overlap',tracking_subspace_gap_MHz=1.e-6,loss='linear',workers=1,
        diagonalizer_backend='scipy',max_nfev=60))
    return surface,local,dict(path=str(CHECKPOINT.relative_to(ROOT)),sha256=hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
        values=values.tolist(),tracking={k:v for k,v in diagnostic.items() if k!='projector_subspaces'},kind='accepted parameter restart; old robust optimizer state is not reused for the Gaussian objective',
        partition='original source-order remainder 2 modulo 5; 35 training and 9 validation rows',
        historical_source_training_rms_MHz=source['fitted']['training']['rms_residual_MHz'],
        historical_source_validation_rms_MHz=source['fitted']['holdout']['rms_residual_MHz'])


def metrics(comparisons):
    return {role:dict(count=len(rows),rms_MHz=float(np.sqrt(np.mean(np.array(rows)**2))))
        for role in ('training','validation')
        for rows in [[r['calculated_minus_observed_MHz'] for r in comparisons if r['role']==role]]}


def global_request(local,names):
    return dict(schema='matrix.lock.global_lam_spectral_fit.v1',datasets=[dict(system='acetone',request=local)],
        variables=[dict(name=v['name'],initial=v['initial'],scale=v['scale'],
            targets=[dict(system='acetone',path=v['path'])]) for v in local['variables'] if v['name'] in names],
        options=dict(workers=1,loss='linear',max_nfev=60))


def fit_case(output):
    previous=json.loads(Path(output).read_text()) if Path(output).exists() else {}
    surface,local,provenance=case();backend=_backend(surface,local)
    x=backend['x0'];pred,raw,_=_measure(backend,x,derivatives=True)
    train=np.array([i for i,o in enumerate(local['observations']) if o['role']=='training'])
    sigma=np.array([o['uncertainty_MHz'] for o in local['observations']])
    whiten=CovarianceWhitening(sigma[train])
    # One declared QM-standard-deviation step for the sensitivity screen.
    scales=np.array([v['prior']['sigma'] for v in local['variables']])
    augmented=np.vstack((whiten.apply(raw[train]),np.diag(1/scales)))
    selection=select_spectral_parameters(whiten.apply(raw[train]),[v['name'] for v in local['variables']],scales,
        augmented_jacobian=augmented,minimum_singular_value=1.)
    names=[v['name'] for v in local['variables']]
    selected=selection['experimental']['conditional_selected_parameters']
    initial_comparisons=[dict(role=o['role'],calculated_minus_observed_MHz=float(p-o['frequency_MHz']))
        for p,o in zip(pred,local['observations'],strict=True)]
    report=dict(schema='matrix.lock.checkpoint_method_comparison.v1',molecule='acetone',provenance=provenance,
        numerical_space=dict(grid=[24,24],lam_states=36,J_max=6),initial=metrics(initial_comparisons),
        selection=selection,selection_policy='local experimental sensitivity >= 1 whitened unit for one QM sigma; all omitted constants explicitly fixed',
        scope='retrospective comparison on a previously defined holdout; Gaussian objective and declared 100 MHz model-error scale, not laboratory accuracy')
    write(output,report);print(json.dumps(dict(stage='checkpoint_loaded',initial=report['initial'],selected=selected)),flush=True)
    for label,registry in [('full',names),('selected',selected)]:
        restarted=deepcopy(local)
        prior=previous.get(label)
        if prior is not None:
            accepted={v['name']:v['value'] for v in prior['result']['variables']}
            for variable in restarted['variables']:
                if variable['name'] in accepted:variable['initial']=accepted[variable['name']]
            components=iter(prior['result']['component_models']['acetone'])
            for observation in restarted['observations']:
                for component in observation.get('components',[observation]):
                    resolved=next(components)
                    for side in ('lower','upper'):component[side].update(resolved[side])
        request=global_request(restarted,registry)
        checkpoint=Path(output).with_suffix(f'.certified.{label}.checkpoint.json')
        request['options'].update(checkpoint_path=str(checkpoint),initial_trust_radius=.1)
        started=time.perf_counter();result=fit_global_lam_spectra({'acetone':surface},request)
        report[label]=dict(metrics=metrics(result['comparisons']),wall_seconds=time.perf_counter()-started,
            starting_values={v['name']:v['initial'] for v in request['variables']},
            continued_from_previous_accepted_parameters=prior is not None,
            result=result,request=request)
        write(output,report)
        print(json.dumps(dict(stage=label,success=result['success'],metrics=report[label]['metrics'],seconds=report[label]['wall_seconds'])),flush=True)
    return report


def fitted_case(report):
    surface,local,provenance=case()
    values=np.array([v['initial'] for v in local['variables']])
    normalized=tuple(_lam_variable(v,surface,k,{}) for k,v in enumerate(local['variables']))
    return _apply_lam_variables(surface,normalized,values),local,provenance


def reduction(input_path,output):
    from matrix_rovib import lam_ordered_effective_hamiltonian,solve_lam_basis
    report=json.loads(Path(input_path).read_text());surface,local,_=fitted_case(report)
    results=[]
    for count in (27,36,45,63,81):
        basis=solve_lam_basis(surface,state_count=count)
        energies=basis.energies_MHz
        # The complete lowest torsional manifold spans all nine translation
        # species. Its closure, not a molecule-name branch, defines the space.
        active=[]
        for sector in np.unique(basis.symmetry_sectors):
            indices=np.flatnonzero(np.asarray(basis.symmetry_sectors)==sector)
            active.append(int(indices[np.argmin(energies[indices])]))
        for order in (2,4,6):
            started=time.perf_counter()
            model=lam_ordered_effective_hamiltonian(surface,dict(variables=[],lam_states=count),
                active_states=active,maximum_order=order,memory_budget_bytes=2*1024**3,maximum_terms=20000)
            checks=[]
            # Fixed physical J, no rescaling of angular operators.
            for j in (1,3,6):
                factors=_projected_coupled_factors(surface,basis.vectors,j,basis)
                full=sum(np.kron(a,b) for a,b in factors)
                exact,u=np.linalg.eigh(full)
                # Select eigenstates by overlap with the retained H0 manifold,
                # without assuming they are the lowest nine rotational roots.
                nrot=2*j+1;p=np.zeros((len(energies),len(active)),complex)
                p[np.array(active),np.arange(len(active))]=1.
                projection=np.kron(p,np.eye(nrot))
                weights=np.sum(abs(projection.conj().T@u)**2,axis=0)
                chosen=np.argsort(weights)[-len(active)*nrot:]
                target=np.sort(exact[chosen]);approx=np.linalg.eigvalsh(model.hamiltonian(j))
                origin_error=float(np.min(np.linalg.eigvalsh(model.hamiltonian(0)))-energies[0])
                error=approx-target-origin_error
                checks.append(dict(J=j,maximum_relative_term_error_MHz=float(np.max(abs(error))),
                    rms_relative_term_error_MHz=float(np.sqrt(np.mean(error**2))),
                    minimum_projector_weight=float(np.min(weights[chosen]))))
            record=dict(lam_states=len(energies),active_states=len(model.active_states),order=order,seconds=time.perf_counter()-started,
                coefficient_count=len(model.coefficients),checks=checks,
                minimum_external_gap_MHz=model.minimum_external_gap_MHz,
                maximum_formal_invariance_residual=max(model.invariance_residual_by_order.values()))
            results.append(record);write(output,dict(schema='matrix.lock.physical_reduction_ladder.v1',records=results,parameter_point='original accepted checkpoint',
                scope='term values relative to one common J=0 origin; no J-dependent centroid adjustment'))
            print(json.dumps(dict(stage='reduction',**record)),flush=True)
    return results


def benchmark(input_path,output,workers):
    import psutil,pstats
    source=json.loads(Path(input_path).read_text());surface,local,_=fitted_case(source)
    process=psutil.Process();rss0=process.memory_info().rss;peak=[rss0];stop=threading.Event()
    def monitor():
        while not stop.wait(.005):peak[0]=max(peak[0],process.memory_info().rss)
    watcher=threading.Thread(target=monitor,daemon=True);watcher.start()
    times=[];snapshots=[];prof=cProfile.Profile()
    try:
        for i in range(3):
            start=time.perf_counter()
            if i==0:prof.enable()
            solved=solve_lam_rotation(surface,j_values=range(7),lam_state_count=36,
                diagonalizer_backend='scipy',workers=workers)
            if i==0:prof.disable()
            times.append(time.perf_counter()-start)
            snapshots.append(np.concatenate([b.energies_MHz for b in solved.blocks.values()]).tolist())
            peak[0]=max(peak[0],process.memory_info().rss)
    finally:stop.set();watcher.join()
    stats=pstats.Stats(prof)
    hottest=sorted(stats.stats.items(),key=lambda item:item[1][3],reverse=True)[:12]
    report=dict(schema='matrix.lock.physical_resource_benchmark.v1',workers=workers,blas_threads=1,
        seconds=times,median_seconds=statistics.median(times),rss_baseline_bytes=rss0,
        sampled_peak_rss_bytes=peak[0],incremental_sampled_peak_bytes=peak[0]-rss0,
        platform=platform.platform(),logical_cpus=os.cpu_count(),
        profiles=[dict(file=k[0],line=k[1],function=k[2],calls=v[1],total_seconds=v[2],cumulative_seconds=v[3]) for k,v in hottest],
        energy_snapshots_MHz=snapshots,parameter_point='original accepted checkpoint',scope='three independent native spectrum solves; first solve profiled, import and checkpoint setup excluded; sampled RSS is not a hard memory bound')
    write(output,report);print(json.dumps({k:report[k] for k in ('workers','median_seconds','sampled_peak_rss_bytes')}),flush=True)
    return report


def audit_assignments(input_path,output):
    source=json.loads(Path(input_path).read_text());surface,local,_=case()
    variables=tuple(_lam_variable(v,surface,k,{}) for k,v in enumerate(local['variables']))
    initial=np.array([v['initial'] for v in local['variables']])
    reference=solve_lam_rotation(_apply_lam_variables(surface,variables,initial),
        j_values=range(7),lam_state_count=36,diagonalizer_backend='scipy',workers=1)
    observed={j:set() for j in reference.blocks}
    for row in local['observations']:
        for side in ('lower','upper'):observed[row[side]['J']].add(row[side]['reference_index'])
    report={}
    for label in ('full','selected'):
        values=initial.copy();names=[v['name'] for v in local['variables']]
        for value in source[label]['result']['variables']:values[names.index(value['name'])]=value['value']
        current=solve_lam_rotation(_apply_lam_variables(surface,variables,values),
            j_values=range(7),lam_state_count=36,diagonalizer_backend='scipy',workers=1)
        mapping,diagnostic=track_lam_rotation_states(reference,current,
            diagnostic_indices=observed,subspace_gap_MHz=1.e-6)
        mismatch=0
        for row,resolved in zip(local['observations'],source[label]['result']['component_models']['acetone'],strict=True):
            for side in ('lower','upper'):
                expected=mapping[row[side]['J']][row[side]['reference_index']]
                mismatch+=int(expected!=resolved[side]['reference_index'])
        report[label]=dict(endpoint_assignment_mismatches=mismatch,
            **{k:v for k,v in diagnostic.items() if k!='projector_subspaces'})
    write(output,dict(schema='matrix.lock.assignment_endpoint_audit.v1',records=report,
        scope='independent endpoint projector matching against the accepted checkpoint; not an exhaustive path-crossing proof'))
    print(report,flush=True)


def audit_jacobian(input_path,output):
    """Independent central differences at the final selected parameter point."""
    from scipy.optimize._numdiff import approx_derivative
    source=json.loads(Path(input_path).read_text())
    surface,request,_=case()
    names=[v['name'] for v in request['variables']]
    for value in source['selected']['result']['variables']:
        request['variables'][names.index(value['name'])]['initial']=value['value']
    backend=_backend(surface,request);point=backend['x0']
    _,analytic,_=_measure(backend,point,derivatives=True)
    steps=np.array([v['scale'] for v in request['variables']])*1.e-4
    numerical=approx_derivative(lambda x:_measure(backend,x,derivatives=False)[0],
        point,method='3-point',abs_step=steps)
    rows=[i for i,row in enumerate(request['observations']) if row['role']=='training']
    errors=np.linalg.norm(analytic[rows]-numerical[rows],axis=0)/np.maximum(
        np.linalg.norm(numerical[rows],axis=0),1.e-20)
    report=dict(schema='matrix.lock.native_response_audit.v1',response_states=576,names=names,
        parameter_values=point.tolist(),difference_steps=steps.tolist(),relative_errors=errors.tolist(),
        analytic=analytic.tolist(),numerical=numerical.tolist(),
        input_sha256=hashlib.sha256(Path(input_path).read_bytes()).hexdigest())
    write(output,report);print(dict(zip(names,errors.tolist())),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('phase',choices=('case','reduction','benchmark','jacobian','assignments'))
    parser.add_argument('--input',type=Path);parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--workers',type=int,default=1);args=parser.parse_args()
    with threadpool_limits(limits=1):
        if args.phase=='case':fit_case(args.out)
        elif args.phase=='reduction':reduction(args.input,args.out)
        elif args.phase=='jacobian':audit_jacobian(args.input,args.out)
        elif args.phase=='assignments':audit_assignments(args.input,args.out)
        else:benchmark(args.input,args.out,args.workers)

if __name__=='__main__':main()
