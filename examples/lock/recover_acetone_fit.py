"""Checkpoint continuation with independently controlled Galerkin/Fourier spaces."""
from __future__ import annotations
import argparse,importlib.util,json,time
from copy import deepcopy
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from matrix_rovib import fit_global_lam_spectra
from matrix_rovib.lam_qualification import _evaluate,refine_lam_grid
from matrix_rovib.lam_fit import _apply_lam_variables,_lam_variable

ROOT=Path(__file__).resolve().parents[2];REPORTS=ROOT/'docs/reports'
spec=importlib.util.spec_from_file_location('closure',Path(__file__).with_name('close_physical_methods.py'))
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)


def remap(request,context):
    out=deepcopy(request);it=iter(context['observations'])
    for row in out['observations']:
        for item in row.get('components',[row]):
            resolved=next(it)
            for side in ('lower','upper'):
                item[side]=dict(J=resolved[side].J,reference_index=resolved[side].reference_index)
    return out


def precision(output):
    base,request,source=mod.restart('full');started=time.perf_counter()
    variables=tuple(_lam_variable(v,base,k,{}) for k,v in enumerate(request['variables']))
    values=np.array([v['initial'] for v in request['variables']])
    fixed=_apply_lam_variables(base,variables,values)
    empty=deepcopy(request);empty['variables']=[]
    empty['levels_per_j']=128;empty['options'].update(basis_response_states=0)
    before=_evaluate(fixed,empty);current_surface=fixed;records=[]
    steps=[(42,18,n) for n in (180,240,300,360,450)]+[(54,18,450),(54,21,450),(54,24,450)]
    for grid,cutoff,count in steps:
        surface=refine_lam_grid(fixed,(grid,grid));candidate=deepcopy(empty)
        candidate['lam_states']=count;candidate['options']['fourier_cutoffs']=[cutoff,cutoff]
        other=_evaluate(surface,candidate,reference=(before['solved'],current_surface,before['context']))
        change=other['frequency']-before['frequency']
        record=dict(grid=grid,cutoff=cutoff,requested_lam=count,actual_lam=len(other['solved'].basis.energies_MHz),
                    maximum_change_MHz=float(np.max(abs(change))),changes_MHz=change.tolist(),
                    frequencies_MHz=other['frequency'].tolist(),seconds=time.perf_counter()-started)
        records.append(record);print({k:v for k,v in record.items() if k not in ('changes_MHz','frequencies_MHz')},flush=True)
        empty=remap(candidate,other['context']);before=other;current_surface=surface
        restart=deepcopy(empty);restart['variables']=deepcopy(request['variables']);restart['options'].update(lam_contraction='fixed',jacobian_scheme='analytic')
        mod.mod.write(output,dict(schema='matrix.lock.acetone_recovery_precision.v1',records=records,
            restart_request=restart,source_checkpoint='lock_consolidation_acetone_20261019.json:full',
            scope='fixed full-trial physical values; tracked frequency refinements, no fitting'))


def fit(input_path,output):
    saved=json.loads(Path(input_path).read_text());base,_,_=mod.restart('full')
    request=deepcopy(saved['restart_request'])
    grid=saved['records'][-1]['grid'];base=refine_lam_grid(base,(grid,grid))
    names=[v['name'] for v in request['variables']]
    global_request=mod.mod.global_request(request,names)
    global_request['options'].update(max_nfev=80,initial_trust_radius=.1,
        checkpoint_path=str(Path(output).with_suffix('.checkpoint.json')))
    started=time.perf_counter();result=fit_global_lam_spectra({'acetone':base},global_request)
    mod.mod.write(output,dict(schema='matrix.lock.acetone_recovery_fit.v1',result=result,
        metrics=mod.mod.metrics(result['comparisons']),request=global_request,grid=grid,seconds=time.perf_counter()-started))
    print(dict(success=result['success'],message=result['message'],metrics=mod.mod.metrics(result['comparisons']),seconds=time.perf_counter()-started),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['precision','fit']);p.add_argument('--input',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    with threadpool_limits(limits=1):
        if a.phase=='precision':precision(a.out)
        else:fit(a.input,a.out)
if __name__=='__main__':main()
