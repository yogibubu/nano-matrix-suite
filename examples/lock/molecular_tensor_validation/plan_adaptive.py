"""Create a small, restartable acquisition batch under a cumulative QC cap."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from matrix_gf import plan_tabulated_refinement
from extend_sampling import extend_one_mode_sampling
from acquire_extension import assess_recovery_controls


def plan_batch(plan_path,energy_path,report_path,out,*,batch_points=48,total_budget=120,
               domain_factors=(4/3,5/3,2.),shape_points=2):
    out=Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError('use an empty output directory; an existing acquisition must not be overwritten')
    plan=json.loads(Path(plan_path).read_text());record=json.loads(Path(energy_path).read_text())
    qualification=json.loads(Path(report_path).read_text())
    for path in (plan_path,energy_path):
        if qualification['source_sha256'].get(str(path))!=hashlib.sha256(Path(path).read_bytes()).hexdigest():
            raise ValueError('qualification does not match the current samples and energies')
    history=plan.get('adaptive_acquisition_history',[])
    if history and total_budget!=history[0]['total_budget']:
        raise ValueError('the cumulative budget cannot change within a campaign')
    used=sum(h['new_points'] for h in history)
    if batch_points<0 or total_budget<used:
        raise ValueError('invalid cumulative acquisition budget')
    if record.get('independent_recovery_controls'):
        consistency=assess_recovery_controls(plan,record)
        if not consistency['qualified']:
            decision=dict(schema='matrix.gf.budgeted_tabulated_acquisition.v1',
                stopped=True,stop_reason='independent_qc_controls_failed',
                qc_consistency=consistency,selected=[],deferred=[],planned_new_points=0,
                cumulative_new_points=used,total_budget=total_budget,remaining_budget=total_budget-used,
                scope='no acquisition manifest produced; inconsistent or missing controls require resolution')
            out.mkdir(parents=True,exist_ok=True)
            (out/'decision.json').write_text(json.dumps(decision,indent=2,allow_nan=False)+'\n')
            print(json.dumps(dict(stopped=True,reason=decision['stop_reason'],planned_new_points=0)))
            return decision
    attempted={identity for h in history for identity in h['cut_ids']}
    cuts=[];lookup={}
    for result in qualification['cuts']:
        key=(result['component'],result['path_index']);identity=f'{key[0]}:{key[1]}'
        if result.get('pending') or identity in attempted:
            continue
        rows=sorted((s['dimensionless_transverse_coordinates'][0],v) for s,v in zip(plan['samples'],record['energies_hartree'],strict=True)
                    if s['component']==key[0] and s['path_index']==key[1] and v is not None)
        q,e=np.asarray(rows).T
        declaration=next(c for c in plan['components'] if c['component']==key[0])
        cuts.append(dict(id=identity,family=str(key[0]),coordinates=q,
            potential=(e-e[q==0][0])*219474.6313705,
            kinetic_coefficient=.5*declaration['frequencies_cm-1'][key[1]],qualification=result['numerical']))
        lookup[identity]=key
    with threadpool_limits(limits=1):
        decision=plan_tabulated_refinement(cuts,max_points=min(batch_points,total_budget-used),
            domain_factors=domain_factors,shape_points=shape_points)
    requests={lookup[row['id']]:row['coordinates'] for row in decision['selected']}
    extended,energies=extend_one_mode_sampling(plan,record,requests=requests)
    added=len(extended['samples'])-len(plan['samples'])
    if added!=decision['planned_new_points']:
        raise ValueError('the acquisition decision differs from the generated manifest')
    entry=dict(total_budget=total_budget,new_points=added,
        cut_ids=[row['id'] for row in decision['selected']],
        source_sha256={str(p):hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in (plan_path,energy_path,report_path)})
    extended['adaptive_acquisition_history']=[*history,entry]
    decision.update(cumulative_new_points=used+added,total_budget=total_budget,
        remaining_budget=total_budget-used-added,previously_attempted=sorted(attempted))
    out.mkdir(parents=True,exist_ok=True)
    for name,value in [('sampling_plan.json',extended),('initial_energies.json',energies),('decision.json',decision)]:
        (out/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:decision[k] for k in ('planned_new_points','cumulative_new_points','remaining_budget')}))
    return decision


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--energies',type=Path,required=True)
    parser.add_argument('--qualification',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--batch-points',type=int,default=48);parser.add_argument('--total-budget',type=int,default=120)
    parser.add_argument('--domain-factors',type=float,nargs='+',default=[4/3,5/3,2.])
    parser.add_argument('--shape-points',type=int,default=2)
    args=parser.parse_args()
    plan_batch(args.plan,args.energies,args.qualification,args.out,batch_points=args.batch_points,total_budget=args.total_budget,
        domain_factors=args.domain_factors,shape_points=args.shape_points)
