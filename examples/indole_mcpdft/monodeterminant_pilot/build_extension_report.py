"""Validate and report the full 55-case user-approved basis extension."""
import argparse
import csv
import json
from pathlib import Path

from build_basis_comparison_report import statistics,sha


def main():
    p=argparse.ArgumentParser()
    p.add_argument('jun',type=Path)
    p.add_argument('canonical',type=Path)
    p.add_argument('extended',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    jun=json.loads(args.jun.read_text())
    canonical=json.loads(args.canonical.read_text())
    extended=json.loads(args.extended.read_text())
    assert extended['request']['basis']=='3F12-extended'
    assert jun['request']['models']==extended['request']['models']==canonical['request']['models']
    assert len(extended['atomization_rows'])==len(extended['statistics_common_molecules'])==55
    models=['PBE0','PBE20_C100']
    for model in models:
        for name,old in canonical['scf_results'][model].items():
            assert extended['scf_results'][model][name]==old
        for name,point in extended['scf_results'][model].items():
            assert point['converged'] and point['fock_commutator_norm']<1e-4
            assert point['parameters']['parallel']==point['parameters']['antiparallel']==1.
    assert jun['request']['geometry_and_thermochemistry_records']==extended['request']['geometry_and_thermochemistry_records']
    rows={r['molecule']:r for r in extended['atomization_rows']}
    summary=[]
    for label,report in [('jun-cc-pVTZ',jun),('3F12-extended',extended)]:
        summary.append(dict(basis=label,statistics={m:statistics(report['atomization_rows'],m) for m in models},
                            improved=sum(abs(r[models[1]]['error_kcal_mol'])<abs(r[models[0]]['error_kcal_mol']) for r in report['atomization_rows'])))
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'summary.json').write_text(json.dumps(dict(cohorts=summary,canonical_points_reused_unchanged=100,
        new_scf_points=34,jun_sha256=sha(args.jun),canonical_sha256=sha(args.canonical),extended_sha256=sha(args.extended)),indent=2))
    table=[r'\begin{tabular}{llrrrr}',r'\toprule',r'Basis & Model & $N$ & MAE & RMSE & Bias\\',r'\midrule']
    for cohort in summary:
        for model in models:
            s=cohort['statistics'][model]
            label='PBE0' if model=='PBE0' else r'20\% HF'
            table.append(f"{cohort['basis']} & {label} & {s['n']} & {s['MAE']:.3f} & {s['RMSE']:.3f} & {s['signed_mean']:+.3f}"+r'\\')
    table.extend([r'\bottomrule',r'\end{tabular}'])
    (args.output/'summary_table.tex').write_text('\n'.join(table)+'\n')
    full=[r'\begin{longtable}{lrrrrr}',r'\toprule',r'Case & Reference & jun/PBE0 & jun/20\% & ext./PBE0 & ext./20\%\\',r'\midrule\endhead']
    with (args.output/'comparison.csv').open('w',newline='') as stream:
        writer=csv.writer(stream,lineterminator='\n')
        writer.writerow(['molecule','reference_kcal_mol','jun_PBE0_error','jun_PBE20_error','extended_PBE0_error','extended_PBE20_error'])
        for row in jun['atomization_rows']:
            name=row['molecule']; other=rows[name]
            assert abs(row['reference_atomization_kcal_mol']-other['reference_atomization_kcal_mol'])<1e-10
            # Independent reconstruction of the new atomizations from energies.
            import re
            elements=re.findall(r'[A-Z][a-z]?',extended['request']['geometry_and_thermochemistry_records'][name]['symbols'])
            for model in models:
                points=extended['scf_results'][model]
                value=(sum(points[e]['energy_hartree'] for e in elements)-points[name]['energy_hartree'])*627.5094740631
                assert abs(value-other[model]['atomization_kcal_mol'])<1e-9
            values=[row[m]['error_kcal_mol'] for m in models]+[other[m]['error_kcal_mol'] for m in models]
            writer.writerow([name,row['reference_atomization_kcal_mol']]+values)
            full.append(r'\texttt{'+name.replace('_',r'\_')+'} & '+f"{row['reference_atomization_kcal_mol']:.3f}"+' & '+' & '.join(f'{v:+.3f}' for v in values)+r'\\')
    full.extend([r'\bottomrule',r'\end{longtable}'])
    (args.output/'full_table.tex').write_text('\n'.join(full)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
