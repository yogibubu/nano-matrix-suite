#!/usr/bin/env python3
"""Summarize fixed-parameter validation and preserve all missing assignments."""
import csv
import json
from pathlib import Path
import statistics
import sys
import summarize_tda_uracil_application as u

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'docs/reports/tda_frozen_validation_20261022'
MODELS=('original','selected','std2_20')


def stats(rows):
    common=[r for r in rows if all(k in r['predictions'] for k in MODELS)]
    result={'requested':len(rows),'assigned_selected':sum(r['resolved'] for r in rows),'common':len(common)}
    for k in MODELS:
        errors=[r['predictions'][k]['error_ev'] for r in common]
        result[k]={'mae_ev':statistics.mean(map(abs,errors)) if errors else None,
                   'bias_ev':statistics.mean(errors) if errors else None,
                   'max_abs_error_ev':max(map(abs,errors),default=None),
                   'above_0p5_ev':sum(abs(e)>.5 for e in errors),
                   'above_1_ev':sum(abs(e)>1 for e in errors),
                   'worst_states':[dict(system=r['system'],case=r['case'],target=r['target'],family=r['family'],state=r['state'],tbe_ev=r['tbe_ev'],**r['predictions'][k]) for r in sorted(common,key=lambda r:abs(r['predictions'][k]['error_ev']),reverse=True)[:3]]}
    result['regressions_over_0p10_ev']=[{'case':r['case'],'target':r['target'],'family':r['family'],
        'original_error_ev':r['predictions']['original']['error_ev'],
        'selected_error_ev':r['predictions']['selected']['error_ev']} for r in common
        if abs(r['predictions']['selected']['error_ev'])-abs(r['predictions']['original']['error_ev'])>.1]
    return result


def main():
    manifest=json.loads((OUT/'manifest.json').read_text());allrows=[];cases={};systems={}
    for item in manifest['systems']:
        system=item['system'];u.OUT=OUT/system
        if '--basis-overlap' in sys.argv:u.cross_basis()
        oldargv=sys.argv;sys.argv=[sys.argv[0]]
        u.main();sys.argv=oldargv
        p=u.OUT/'summary.json';d=json.loads(p.read_text())
        d['note']='High-level correlated vertical-energy references. Fixed lambda=.9; no refit. Intensities are LR-CCSD or LR-CC3 theoretical references; no experimental band maximum is treated as vertical energy.'
        for row in d['rows']:row.update(system=system,case=system+'_'+row['case'])
        p.write_text(json.dumps(d,indent=2)+'\n')
        allrows.extend(d['rows']);cases.update({system+'_'+name:value for name,value in d['cases'].items()})
        systems[system]=dict(basis_checks=d['basis_checks'],max_residual_hartree=d['max_residual_hartree'])
    groups={}
    for basis in ('aug-cc-pVDZ','aug-cc-pVTZ'):
        rows=[r for r in allrows if r['basis']==basis];groups[basis]=stats(rows)
        groups[basis]['families']={f:stats([r for r in rows if r['family']==f]) for f in ('npi','ppi','rydberg')}
        groups[basis]['molecules']={s:stats([r for r in rows if r['system']==s]) for s in systems}
    basis_common=[]
    for left in allrows:
        if left['basis']!='aug-cc-pVDZ':continue
        right=next((r for r in allrows if r['system']==left['system'] and r['basis']=='aug-cc-pVTZ' and r['target']==left['target']),None)
        basis_ok=any(x['target']==left['target'] and x.get('resolved',True) for x in systems[left['system']]['basis_checks'])
        if right and basis_ok and all(k in r['predictions'] for r in (left,right) for k in MODELS):
            basis_common.append((left,right))
    basis_cohort={basis:stats([pair[i] for pair in basis_common]) for i,basis in enumerate(('aug-cc-pVDZ','aug-cc-pVTZ'))}
    payload=dict(manifest=manifest,cases=cases,groups=groups,systems=systems,rows=allrows,basis_common_target_cohort=basis_cohort,
                 note='Fresh molecule validation of frozen imported-reference model. No tuning. Compare common states only and report coverage separately. DZ and TZ statistics are separate, not independent replications.')
    (OUT/'summary.json').write_text(json.dumps(payload,indent=2)+'\n')
    with (OUT/'states.csv').open('w',newline='') as f:
        fields=['system','case','basis','target','family','state','tbe_ev','resolved','selected_root']+[f'{k}_{p}' for k in MODELS for p in ('energy_ev','error_ev','strength')]
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in allrows:
            record={k:r[k] for k in fields if k in r}
            for k in MODELS:
                for p in ('energy_ev','error_ev','strength'):record[f'{k}_{p}']=r['predictions'].get(k,{}).get(p)
            w.writerow(record)
    lines=['# Frozen imported-reference validation','','Parameters: original Ohno J/K, a_response=0.9*a_ground. No fitting.','',
           'Systems: '+', '.join(systems)+'. Every singlet target in the frozen QUEST records is retained. Per-target correlated TBE methods and LR-CC intensity levels are recorded in each protocol; neither refers to experimental band maxima. '+manifest['scope'],'',
           '| Basis / molecule | Common / requested | Original MAE / eV | Selected MAE / eV | std2 MAE / eV |',
           '| --- | ---: | ---: | ---: | ---: |']
    for basis,g in groups.items():
        for s,v in [('ALL',g),*g['molecules'].items()]:
            fmt=lambda k:f"{v[k]['mae_ev']:.4f}" if v[k]['mae_ev'] is not None else 'unavailable'
            lines.append(f"| {basis} / {s} | {v['common']} / {v['requested']} | {fmt('original')} | {fmt('selected')} | {fmt('std2_20')} |")
    lines+=['','## Maximum errors (primary diagnostic)','','Maximum errors below apply to the common assigned subset. Missing assignments prevent claiming an error bound for every requested state. No parameter is changed.','','| Basis / molecule | Original max / eV | Selected max / eV | std2 max / eV |','| --- | ---: | ---: | ---: |']
    for basis,g in groups.items():
        for name,v in [('ALL',g),*g['molecules'].items()]:
            fmt=lambda k:f"{v[k]['max_abs_error_ev']:.4f}" if v[k]['max_abs_error_ev'] is not None else 'unavailable'
            lines.append(f"| {basis} / {name} | {fmt('original')} | {fmt('selected')} | {fmt('std2_20')} |")
    for basis,g in groups.items():
        lines+=['',f'### Worst states: {basis}','']
        for k in MODELS:
            for r in g[k]['worst_states']:lines.append(f"- {k}: {r['system']}, QUEST target {r['target']} {r['state']} / {r['family']}, TBE {r['tbe_ev']:.4f} eV, prediction {r['energy_ev']:.4f} eV, signed error {r['error_ev']:+.4f} eV.")
    lines+=['','## Transition families','','| Basis / family | Common / requested | Original MAE / eV | Selected MAE / eV | std2 MAE / eV |','| --- | ---: | ---: | ---: | ---: |']
    for basis,g in groups.items():
        for family,v in g['families'].items():
            fmt=lambda k:f"{v[k]['mae_ev']:.4f}" if v[k]['mae_ev'] is not None else 'unavailable'
            lines.append(f"| {basis} / {family} | {v['common']} / {v['requested']} | {fmt('original')} | {fmt('selected')} | {fmt('std2_20')} |")
    lines+=['','The means are conditional on successful assignment. Unresolved valence targets limit the coverage and may affect apparent accuracy; no global superiority is claimed. Individual regressions greater than 0.10 eV remain:','']
    for basis,g in groups.items():
        for r in g['regressions_over_0p10_ev']:lines.append(f"- {r['case']}, QUEST target {r['target']} ({r['family']}): signed error {r['original_error_ev']:+.4f} -> {r['selected_error_ev']:+.4f} eV.")
    lines+=['','## Basis comparison on the same targets','']
    for basis,g in basis_cohort.items():lines.append(f"- {basis}: {g['common']} common targets with reliable cross-basis transition-density matching; selected MAE {g['selected']['mae_ev']:.4f} eV." if g['common'] else f"- {basis}: no common cohort evaluated yet.")
    lines+=['','## State-level data','','All requested targets, missing assignments and energy/intensity predictions are in `states.csv` and `summary.json`. No nearest-reference-energy assignment is used. Exact symmetry and fixed character thresholds/family ordinals are used. Cs projectors include atom permutations; standard yz-plane C2v cases use strict irrep equality. See per-molecule protocols for details.','',
            '## Numerical scope','','All final spectra retain every supplied virtual. Reduced 50/100 eV windows are diagnostics against the full result, not universal cutoffs. Per-state energy, oscillator strength and overlap criteria determine acceptance. Cross-basis transition-density overlaps audit correspondence; they are not determinant overlaps. std2 cutoffs 15/20 eV refer to configuration screening, not the virtual windows.','']
    for name,c in cases.items():lines.append(f"- {name}: {c['assigned']}/{c['expected']} selected assignments; full virtuals {c['full_virtual_count']}; accepted reduced window {c['accepted_reduced_window_ev']} eV.")
    lines+=['','## Reproduction','','Run `tools/qualification/qualify_tda_frozen_validation.py --system SYSTEM` on Oracle. Raw reference, eigenvector NPZ files, SCF checkpoints and std2 logs remain in `/example/compute-workspace/MATRIX-runs/'+OUT.name.replace('_','-')+'-v1`. Run the same script with `--refresh-assignments` to apply the documented Cs projector classifier to archived vectors. Summarize on Oracle with `summarize_tda_frozen_validation.py --basis-overlap`, then copy JSON/CSV here. No production derivatives are changed.','',
            'QUEST source: https://github.com/pfloos/QUESTDB/tree/460482bcc6231dab41fe32188dc43959a7c2bdaa ; redistributed reference inputs under CC BY-SA 4.0 (license included).','']
    (OUT/'README.md').write_text('\n'.join(lines))
    print(json.dumps(groups,indent=2))

if __name__=='__main__':
    if '--pyridine-pyrrole' in sys.argv:OUT=ROOT/'docs/reports/tda_pyridine_pyrrole_20261022'
    main()
