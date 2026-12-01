#!/usr/bin/env python3
"""Run analytic nonlinear profiles and QM-width sensitivity from a saved fit."""
from pathlib import Path
import argparse
import json
import hashlib
import time
from threadpoolctl import threadpool_limits
from matrix_rovib import read_lam_rotation_surface,fit_lam_assigned_spectrum
from matrix_rovib.fit_identifiability import profile_and_predicate_sensitivity


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('surface','request','checkpoint','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--max-nfev',type=int,default=24);p.add_argument('--profile-count',type=int,default=2)
    a=p.parse_args();request=json.loads(a.request.read_text());cp=json.loads(a.checkpoint.read_text())
    bypath={v['path']:v['value'] for v in cp['variables']}
    if set(bypath)!={v['path'] for v in request['variables']}:raise ValueError('checkpoint registry differs')
    for v in request['variables']:v['initial']=bypath[v['path']]
    request['observations']=cp['observations'];opts=request['options']
    opts.update(max_nfev=1,method='trust_region',convergence=dict(mode='statistical',joint_tolerance=.1,line_tolerance=.01))
    for key in ('checkpoint_path','linearization_path','iteration_trace_path'):opts.pop(key,None)
    if cp.get('optimizer_state'):opts['optimizer_state']=cp['optimizer_state']
    for key in ('k_contraction_states','k_contraction_reference_values','primitive_basis','fourier_cutoffs'):
        if cp.get(key) is not None:opts[key]=cp[key]
    source={k:dict(path=str(getattr(a,k)),sha256=hashlib.sha256(getattr(a,k).read_bytes()).hexdigest()) for k in ('surface','request','checkpoint')}
    resume=None
    if a.output.exists():
        resume=json.loads(a.output.read_text())
        if resume['source']!=source:raise ValueError('saved diagnostic does not match the input artifacts')
    started=time.perf_counter()
    def progress(report):
        payload=dict(report,source=source,wall_seconds=time.perf_counter()-started)
        temp=a.output.with_suffix('.tmp');temp.write_text(json.dumps(payload,indent=2)+'\n');temp.replace(a.output)
        print(json.dumps(dict(profiles=len(report['profiles']),qm_scans=len(report['qm_width_sensitivity']),complete=report['complete'])),flush=True)
    def callback(*args,**kwargs):
        return profile_and_predicate_sensitivity(*args,**kwargs,profile_count=a.profile_count,max_nfev=a.max_nfev,
            initial_radius=opts.get('optimizer_state',{}).get('trust_radius',.1),progress=progress,resume=resume)
    with threadpool_limits(limits=1):
        result=fit_lam_assigned_spectrum(read_lam_rotation_surface(a.surface),request,postfit_diagnostic=callback).to_dict()
    if not result['success']:raise RuntimeError('baseline fit no longer passes stationarity')
    print(json.dumps(dict(baseline_status=result['status'],complete=result['postfit_analysis']['complete'])),flush=True)


if __name__=='__main__':main()
