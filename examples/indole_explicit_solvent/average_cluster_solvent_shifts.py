"""Population averages of complete, state-assigned explicit-solvent results."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def average(clusters,points,methods=('MC','TDA')):
    groups=json.loads((clusters/'representatives.json').read_text())['groups']
    weights=np.array([g['probability'] for g in groups])
    assert len(groups)==6 and np.all(weights>0) and abs(weights.sum()-1)<1e-12
    result={}
    for method in methods:
        files=[points/'vacuum'/method/'result.json']+[points/g['id']/method/'result.json' for g in groups]
        if not all(p.exists() for p in files):
            result[method]=dict(status='PENDING',missing=[str(p) for p in files if not p.exists()]);continue
        records=[json.loads(p.read_text()) for p in files]
        if not all(r['status']=='PASS' and r['assignment']['accepted'] for r in records):
            result[method]=dict(status='UNQUALIFIED',reason='At least one state assignment is not accepted');continue
        vacuum=np.array([records[0]['excitation_energies_ev'][s] for s in ['Lb','La']])
        solution=np.array([[r['excitation_energies_ev'][s] for s in ['Lb','La']] for r in records[1:]])
        shifts=solution-vacuum
        mean=weights@shifts
        spread=np.sqrt(weights@((shifts-mean)**2))
        result[method]=dict(status='PASS',vacuum_excitation_ev=dict(zip(['Lb','La'],vacuum.tolist())),mean_shift_ev=dict(zip(['Lb','La'],mean.tolist())),population_weighted_spread_ev=dict(zip(['Lb','La'],spread.tolist())),mean_solution_excitation_ev=dict(zip(['Lb','La'],(weights@solution).tolist())),mean_La_minus_Lb_gap_shift_ev=float(mean[1]-mean[0]),clusters=[dict(id=g['id'],population=float(w),Lb_shift_ev=float(d[0]),La_shift_ev=float(d[1])) for g,w,d in zip(groups,weights,shifts,strict=True)])
    return dict(status='PASS' if all(r['status']=='PASS' for r in result.values()) else 'PENDING',methods=result,population_sum=float(weights.sum()),continuum=False,spread_is_not_statistical_uncertainty=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('clusters',type=Path);p.add_argument('points',type=Path);p.add_argument('output',type=Path);args=p.parse_args()
    result=average(args.clusters,args.points)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    temporary=args.output.with_suffix('.tmp');temporary.write_text(json.dumps(result,indent=2)+'\n');temporary.replace(args.output)
    with args.output.with_suffix('.csv').open('w',newline='') as stream:
        writer=csv.writer(stream,lineterminator='\n');writer.writerow(['method','cluster','population','Lb_shift_eV','La_shift_eV'])
        for method,r in result['methods'].items():
            if r['status']=='PASS':
                for g in r['clusters']:writer.writerow([method,g['id'],g['population'],g['Lb_shift_ev'],g['La_shift_ev']])
                writer.writerow([method,'WEIGHTED_MEAN',1.,r['mean_shift_ev']['Lb'],r['mean_shift_ev']['La']])
    print(json.dumps({method:r['status'] for method,r in result['methods'].items()}),flush=True)


if __name__=='__main__':main()
