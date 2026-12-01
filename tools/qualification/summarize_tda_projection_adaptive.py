#!/usr/bin/env python3
"""Aggregate final Oracle comparisons, requiring current source hashes."""
from pathlib import Path
import csv,hashlib,json
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'docs/reports/tda_projection_adaptive_20261022'


def main():
    cases={};rows=[]
    for name in ('uracil','pyridine','pyrrole'):
        d=json.loads((OUT/name/'result.json').read_text())
        if not d['complete']:raise RuntimeError(f'{name}: incomplete')
        for file,h in d['source_sha256'].items():
            if hashlib.sha256((ROOT/file).read_bytes()).hexdigest()!=h:raise RuntimeError(f'{name}: source mismatch {file}')
        cases[name]=d
        for key,n in [('adaptive',12),('adaptive_five',5)]:
            a=d[key];last=a['history'][-1]
            rows.append(dict(system=name,roots=n,converged=a['converged'],reason=a['reason'],window_ev=last['window_ev'],virtuals=last['virtual_count'],candidates=last['candidate_count'],full_space=last['full_space'],maximum_energy_difference_from_full_ev=max(map(abs,a['full_energy_differences_ev']),default=None)))
    guards=json.loads((OUT/'tracking_guards.json').read_text())
    result=dict(complete=True,protocol=json.loads((OUT/'protocol.json').read_text()),cases=cases,adaptive_summary=rows,tracking_guards=guards,maximum_full_model_energy_change_ev=max(d['full_model_energy_difference_ev'] for d in cases.values()),maximum_projection_error_hartree=max([d['noncanonical_projection_error_hartree'] for d in cases.values()]+[w['projection_max_error_hartree'] for d in cases.values() for w in d['windows']]),maximum_diagonal_error_hartree=max(w['diagonal_max_error_hartree'] for d in cases.values() for w in d['windows']),maximum_residual_hartree=max([d['full_residual_hartree'] for d in cases.values()]+[w['max_residual_hartree'] for d in cases.values() for w in d['windows']]),minimum_galerkin_rank_shift_ev=min(w['min_rank_energy_change_ev'] for d in cases.values() for w in d['windows']))
    (OUT/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    with (OUT/'adaptive.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps({k:v for k,v in result.items() if k not in ('protocol','cases','tracking_guards')},indent=2))

if __name__=='__main__':main()
