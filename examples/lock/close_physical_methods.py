"""Bounded closure audits at saved parameter points; never refit validation rows."""
from __future__ import annotations
import argparse,cProfile,importlib.util,json,pstats,time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from matrix_rovib import solve_lam_rotation
from matrix_rovib.lam_global_fit import _backend,_measure
from matrix_rovib.lam_qualification import converge_lam_basis
from matrix_rovib.closure_diagnostics import diagnose_spectral_fit,grouped_spectral_residuals,retained_space_continuity

ROOT=Path(__file__).resolve().parents[2]
REPORTS=ROOT/'docs/reports'
INPUT=REPORTS/'lock_consolidation_acetone_20261019.json'
spec=importlib.util.spec_from_file_location('consolidation',Path(__file__).with_name('consolidate_physical_methods.py'))
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)


def restart(label):
    source=json.loads(INPUT.read_text());surface,request,_=mod.case()
    values={v['name']:v['value'] for v in source[label]['result']['variables']}
    for v in request['variables']:
        if v['name'] in values:v['initial']=values[v['name']]
    for row,resolved in zip(request['observations'],source[label]['result']['component_models']['acetone'],strict=True):
        for side in ('lower','upper'):row[side].update(resolved[side])
    return surface,request,source


def diagnosis(output):
    seed,data=mod.module()._inputs(mod.CASE);reports={}
    for label in ('full','selected'):
        surface,request,source=restart(label);b=_backend(surface,request);x=b['x0'].copy()
        pred,j,_=_measure(b,x,derivatives=True)
        roles=[r['role'] for r in request['observations']];train=np.array([r=='training' for r in roles])
        sigma=np.array([r['uncertainty_MHz'] for r in request['observations']]);y=np.array([r['frequency_MHz'] for r in request['observations']])
        names=[v['name'] for v in request['variables']]
        free=list(range(len(x))) if label=='full' else [names.index(v['name']) for v in source['selected']['result']['variables']]
        center=np.array([v['prior']['value'] for v in request['variables']]);prior_sigma=np.array([v['prior']['sigma'] for v in request['variables']])
        residual=np.r_[(pred-y)[train]/sigma[train],(x-center)/prior_sigma]
        jac=np.vstack((j[train]/sigma[train,None],np.diag(1/prior_sigma)))[:,free]
        diagnostic=diagnose_spectral_fit(residual,jac,x[free],b['lower'][free],b['upper'][free],b['scales'][free],
            data_count=int(train.sum()),parameter_names=[names[i] for i in free])
        # Test the same feasible GN direction at bounded fractions, without
        # accepting steps or changing the archived optimizer state.
        direction=np.zeros(len(x));direction[free]=diagnostic['stationarity']['parameter_step']
        line=[];objective=float(residual@residual)
        reference=b['predict'](x)[2]
        for alpha in (1.e-8,1.e-6,.001,.01,.1):
            z=x+alpha*direction;p,_,_=_measure(b,z,derivatives=False)
            rr=np.r_[(p-y)[train]/sigma[train],(z-center)/prior_sigma]
            current=b['predict'](z)[2]
            continuity=retained_space_continuity(reference.basis.vectors,current.basis.vectors)
            line.append(dict(fraction=alpha,objective=float(rr@rr),change=float(rr@rr-objective),
                maximum_line_change_MHz=float(np.max(abs(p-pred))),
                maximum_linearization_error_MHz=float(np.max(abs(p-pred-alpha*j@direction))),
                retained_space=continuity))
        families=[f"symmetry {r['symmetry']}; dJ={r['upper']['J']-r['lower']['J']}" for r in data['lines']]
        reports[label]=dict(diagnostic=diagnostic,feasible_direction_checks=line,
            objective=objective,groups=grouped_spectral_residuals(y,pred,sigma,roles,families),
            laboratory_groups=grouped_spectral_residuals(y,pred,[r['experimental_uncertainty_MHz'] for r in data['lines']],roles,families))
    mod.write(output,dict(schema='matrix.lock.closure_case_diagnosis.v1',records=reports,
        scope='fixed checkpoint diagnostics; no optimized parameters, holdout selection, or new operators'))
    print({k:v['diagnostic']['stationarity']['classification'] for k,v in reports.items()},flush=True)


def precision(output):
    _,data=mod.module()._inputs(mod.CASE)
    surface,request,_=restart('selected')
    policy=dict(axes=['grid','lam_states','response_states'],maximum_grid_sizes=[42,42],
        growth_factor=1.25,maximum_lam_states=180,maximum_response_states=1764,maximum_rounds=8,
        frequency_budget_MHz=[.01*r['experimental_uncertainty_MHz'] for r in data['lines']])
    started=time.perf_counter();q=converge_lam_basis(surface,request,policy)
    mod.write(output,dict(schema='matrix.lock.closure_precision.v1',policy=policy,report=q.report,
        seconds=time.perf_counter()-started,final_grid=list(q.surface.grid_shape),final_lam_request=q.request['lam_states'],
        final_response_request=q.request['options']['basis_response_states'],
        scope='bounded diagnostic at the saved selected point; no refit or new QC information'))
    print(dict(converged=q.report['converged'],seconds=time.perf_counter()-started),flush=True)


def profile(output,workers=1):
    surface,_,_=mod.fitted_case({});prof=cProfile.Profile();times=[]
    for i in range(7):
        start=time.perf_counter()
        if i==0:prof.enable()
        solved=solve_lam_rotation(surface,j_values=range(7),lam_state_count=36,diagonalizer_backend='scipy',workers=workers)
        if i==0:prof.disable()
        times.append(time.perf_counter()-start)
    stats=pstats.Stats(prof)
    rows=sorted(stats.stats.items(),key=lambda item:item[1][3],reverse=True)[:45]
    import resource,sys
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    mod.write(output,dict(schema='matrix.lock.closure_dispatch_profile.v1',seconds=times,workers=workers,
        process_peak_rss_bytes=int(peak if sys.platform=='darwin' else peak*1024),
        profiles=[dict(file=k[0],line=k[1],function=k[2],calls=v[1],own=v[2],cumulative=v[3]) for k,v in rows],
        energies_MHz={str(j):b.energies_MHz.tolist() for j,b in solved.blocks.items()},
        scope='serial, BLAS1, no sampling thread; first repetition profiled'))
    print(times,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['diagnosis','precision','profile']);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=1);a=p.parse_args()
    with threadpool_limits(limits=1):
        if a.phase=='profile':profile(a.out,a.workers)
        else:globals()[a.phase](a.out)
if __name__=='__main__':main()
