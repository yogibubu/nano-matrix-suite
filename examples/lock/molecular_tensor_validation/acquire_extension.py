"""Restartable LINK/GDV acquisition; only missing, unique geometries are run."""
from __future__ import annotations
import argparse
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor,as_completed
from dataclasses import asdict
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import threading
import time
import numpy as np


def geometry_key(xyz):
    xyz=np.asarray(xyz,float)
    distance=np.linalg.norm(xyz[:,None,:]-xyz[None,:,:],axis=2)
    return hashlib.sha256(np.round(distance,9).astype('<f8').tobytes()).hexdigest()


def atomic_json(path,payload):
    temporary=path.with_suffix('.partial.json')
    temporary.write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n');os.replace(temporary,path)


def validate_acquisition_budget(new_points,limit):
    if isinstance(limit,bool) or not isinstance(limit,int) or limit<0:
        raise ValueError('an explicit nonnegative integer acquisition budget is required')
    if new_points>limit:
        raise ValueError(f'acquisition requires {new_points} new geometries; budget is {limit}; no jobs submitted')


def prepare_recovery(plan,record,*,control_indices=(),max_new_points):
    """Allocate one explicit recovery attempt plus independent known controls."""
    result=deepcopy(plan);output=deepcopy(record)
    keys=[geometry_key(s['geometry_angstrom']) for s in plan['samples']]
    values=output['energies_hartree'];controls=deepcopy(record.get('independent_recovery_controls',{}))
    for index in control_indices:
        if isinstance(index,bool) or not isinstance(index,int) or not 0<=index<len(values) or values[index] is None:
            raise ValueError('controls must identify known sample energies')
        key=keys[index];reference=values[index]
        if any(value is not None and abs(value-reference)>1e-8 for k,value in zip(keys,values,strict=True) if k==key):
            raise ValueError('inconsistent known control geometry')
        controls[key]=dict(sample_index=index,energy_hartree=reference)
    for i,key in enumerate(keys):
        if key in controls:values[i]=None
    known={key for key,value in zip(keys,values,strict=True) if value is not None}
    missing=set(keys)-known
    validate_acquisition_budget(len(missing),max_new_points)
    history=result.get('adaptive_acquisition_history',[])
    if not history:
        raise ValueError('recovery requires a budgeted campaign manifest')
    total=history[0]['total_budget'];used=sum(h['new_points'] for h in history)
    validate_acquisition_budget(used+len(missing),total)
    result['adaptive_acquisition_history']=[*history,dict(stage='explicit SCF recovery with known-energy controls',
        total_budget=total,new_points=len(missing),cut_ids=[])]
    output['independent_recovery_controls']=controls
    return result,output


def gaussian_numerical_route(*,intrep=False,method='B3LYP',basis='def2TZVP'):
    # Specify the electronic model explicitly: old LINK versions treat the
    # slash in IOp(7/127=...) as if a method/basis token had been supplied.
    route=f'#p {method}/{basis} EmpiricalDispersion=GD3BJ'
    if intrep:
        route+=' SCF=(Conver=8,IntRep) Integral=UltraFineGrid IOp(7/127=8)'
    return route


def assess_recovery_controls(plan,record,*,absolute_tolerance_hartree=1e-7):
    """Compare independent controls without fitting an energy offset or scale."""
    if not np.isfinite(absolute_tolerance_hartree) or absolute_tolerance_hartree<=0:
        raise ValueError('a positive finite energy consistency tolerance is required')
    observed={geometry_key(s['geometry_angstrom']):value for s,value in
              zip(plan['samples'],record['energies_hartree'],strict=True) if value is not None}
    rows=[]
    for key,control in record.get('independent_recovery_controls',{}).items():
        value=observed.get(key);delta=None if value is None else value-control['energy_hartree']
        rows.append(dict(geometry_key=key,reference_energy_hartree=control['energy_hartree'],
            observed_energy_hartree=value,difference_hartree=delta,
            qualified=bool(delta is not None and abs(delta)<=absolute_tolerance_hartree)))
    return dict(schema='matrix.lock.qc_recovery_consistency.v1',qualified=bool(rows and all(r['qualified'] for r in rows)),
        absolute_tolerance_hartree=absolute_tolerance_hartree,controls=rows,
        scope='independent scalar-energy consistency only; no electronic-method accuracy claim')


def run(args):
    # The adapter is a source snapshot beside this runner. Its relative imports
    # use the installed LINK scan engine; no remote checkout is modified.
    import matrix_link
    from matrix_link.scan import QMScanBackend
    adapter_path=Path(__file__).with_name('point_calculators.py')
    spec=importlib.util.spec_from_file_location('matrix_link._qualification_points',adapter_path)
    adapter=importlib.util.module_from_spec(spec);sys.modules[spec.name]=adapter;spec.loader.exec_module(adapter)
    plan_path=args.directory/'sampling_plan.json';source_path=args.directory/'initial_energies.json'
    output=args.directory/'energies.json';status=args.directory/'status.json'
    plan=json.loads(plan_path.read_text());initial=json.loads(source_path.read_text())
    identity=hashlib.sha256(plan_path.read_bytes()).hexdigest()
    record=json.loads(output.read_text()) if output.exists() else initial
    if output.exists() and record.get('sampling_sha256')!=identity:raise ValueError('changed sampling input cannot resume the campaign')
    values=record['energies_hartree'];keys=[geometry_key(s['geometry_angstrom']) for s in plan['samples']]
    known={};representative={}
    for key,value,sample in zip(keys,values,plan['samples'],strict=True):
        representative.setdefault(key,sample['geometry_angstrom'])
        if value is not None:
            if key in known and abs(known[key]-value)>1e-8:raise ValueError('inconsistent known energies for an identical geometry')
            known[key]=value
    missing=[key for key in representative if key not in known]
    limit=getattr(args,'max_new_points',None)
    validate_acquisition_budget(len(missing),limit)
    intrep=getattr(args,'scf_intrep',False)
    # IntRep changes the SCF representation, preserving the final-tier
    # integration grid and convergence gates explicitly in the route.
    route=gaussian_numerical_route(intrep=intrep)
    backend=QMScanBackend(name='gdv',method='B3LYP',basis='def2TZVP',
        route=route,executable=args.gdv,processors=args.processors,
        memory_gb=args.memory_gb,timeout=args.point_timeout,gradient_mode='energy',
        gaussian_accuracy_tier='protocol' if intrep else 'final')
    from matrix_link.scan import _gaussian_route
    if 'B3LYP/def2TZVP'.casefold() not in _gaussian_route(backend).casefold():
        raise ValueError('generated route lost its explicitly requested electronic model; no jobs submitted')
    local=threading.local();failures={};completed=0;started=time.time()
    def evaluate(key):
        if not hasattr(local,'calculator') or getattr(args,'cold_start',False):
            local.calculator=adapter.GaussianPointCalculator(backend,plan['symbols'],args.directory/'points')
        return float(local.calculator.evaluate(np.asarray(representative[key])).energy_hartree)
    def save(state):
        energies=[known.get(key) for key in keys]
        atomic_json(output,dict(initial,energies_hartree=energies,sampling_sha256=identity,
            source='frozen existing GDV samples plus same-method domain extension',
            failed_geometry_keys=failures,backend=asdict(backend)))
        atomic_json(status,dict(state=state,started_unix=started,elapsed_seconds=time.time()-started,
            unique_initial_missing=len(missing),completed_unique=completed,failed_unique=len(failures),
            max_new_points=limit,
            known_sample_count=sum(v is not None for v in energies),sample_count=len(energies),
            sampling_sha256=identity,link_engine=matrix_link.__file__,workers=args.workers,processors_per_job=args.processors))
    save('running')
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(evaluate,key):key for key in missing}
        for future in as_completed(futures):
            key=futures[future]
            try:known[key]=future.result()
            except Exception as exc:failures[key]=str(exc)
            completed+=1;save('running')
            print(json.dumps(dict(completed=completed,total=len(missing),failures=len(failures))),flush=True)
    save('completed' if not failures else 'completed_with_failures')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--directory',type=Path,required=True)
    parser.add_argument('--gdv',required=True);parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--processors',type=int,default=2);parser.add_argument('--memory-gb',type=int,default=2)
    parser.add_argument('--max-new-points',type=int,required=True,help='hard cap checked before any electronic job')
    parser.add_argument('--point-timeout',type=int,default=180)
    parser.add_argument('--scf-intrep',action='store_true',help='explicit SCF representation at unchanged final numerical accuracy')
    parser.add_argument('--cold-start',action='store_true',help='do not pass a checkpoint between different geometries')
    args=parser.parse_args()
    if min(args.workers,args.processors,args.memory_gb,args.point_timeout)<1:parser.error('positive resource limits required')
    run(args)
