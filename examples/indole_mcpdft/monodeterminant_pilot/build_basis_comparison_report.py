"""Lightweight JSON/CSV/TeX reporting; no electronic calculations or fitting."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

MODELS=('PBE0','PBE20_C100')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def statistics(rows,model):
    values=[row[model]['error_kcal_mol'] for row in rows]
    return dict(n=len(values),MAE=sum(abs(x) for x in values)/len(values),
                RMSE=math.sqrt(sum(x*x for x in values)/len(values)),
                signed_mean=sum(values)/len(values),maximum=max(abs(x) for x in values))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('jun',type=Path)
    parser.add_argument('f12',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    jun=json.loads(args.jun.read_text())
    f12=json.loads(args.f12.read_text())
    assert jun['request']['basis']=='jun-cc-pVTZ'
    assert f12['request']['basis']=='3F12-'
    assert set(jun['request']['models'])==set(f12['request']['models'])==set(MODELS)
    assert jun['request']['models']==f12['request']['models']
    assert all(v['parallel']==v['antiparallel']==1. for v in jun['request']['models'].values())
    jun_rows={r['molecule']:r for r in jun['atomization_rows']}
    f12_rows={r['molecule']:r for r in f12['atomization_rows']}
    assert len(jun_rows)==55 and len(f12_rows)==42
    assert all(all(r[m] is not None for m in MODELS) for r in list(jun_rows.values())+list(f12_rows.values()))
    for name in f12_rows:
        assert jun['request']['geometry_and_thermochemistry_records'][name]==f12['request']['geometry_and_thermochemistry_records'][name]
        assert abs(jun_rows[name]['reference_atomization_kcal_mol']-f12_rows[name]['reference_atomization_kcal_mol'])<1e-10
    cohorts=[('jun, full G2-1',list(jun_rows.values())),
             ('jun, shared subset',[jun_rows[n] for n in f12_rows]),
             ('3F12-, shared subset',list(f12_rows.values()))]
    summary=[]
    for label,rows in cohorts:
        summary.append(dict(label=label,statistics={m:statistics(rows,m) for m in MODELS},
                            molecules_improved_with_20_percent=sum(abs(r['PBE20_C100']['error_kcal_mol'])<abs(r['PBE0']['error_kcal_mol']) for r in rows)))
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'basis_comparison_summary.json').write_text(json.dumps(dict(jun_sha256=sha(args.jun),
        f12_sha256=sha(args.f12),report_driver_sha256=sha(Path(__file__)),cohorts=summary,
        scope='Fixed 20% exchange/full PBE correlation versus original PBE0. No parameter tuning; compare bases only on the common 42 molecules.'),indent=2))
    with (args.output/'atomization_comparison.csv').open('w',newline='') as stream:
        columns=['molecule','reference_kcal_mol','jun_PBE0_error','jun_PBE20_error','3F12_PBE0_error','3F12_PBE20_error']
        writer=csv.DictWriter(stream,fieldnames=columns,lineterminator='\n')
        writer.writeheader()
        for name,row in jun_rows.items():
            other=f12_rows.get(name)
            writer.writerow(dict(molecule=name,reference_kcal_mol=row['reference_atomization_kcal_mol'],
                jun_PBE0_error=row['PBE0']['error_kcal_mol'],jun_PBE20_error=row['PBE20_C100']['error_kcal_mol'],
                **{'3F12_PBE0_error':other['PBE0']['error_kcal_mol'] if other else '',
                   '3F12_PBE20_error':other['PBE20_C100']['error_kcal_mol'] if other else ''}))
    table=[r'\begin{tabular}{llrrrrr}',r'\toprule',
           r'Set / basis & Model & $N$ & MAE & RMSE & Bias & Max.\\',r'\midrule']
    for cohort in summary:
        for model in MODELS:
            s=cohort['statistics'][model]
            model_label='PBE0' if model=='PBE0' else r'20\% HF'
            table.append(f"{cohort['label']} & {model_label} & {s['n']} & {s['MAE']:.3f} & {s['RMSE']:.3f} & {s['signed_mean']:+.3f} & {s['maximum']:.3f}"+r'\\')
        table.append(r'\addlinespace')
    table.extend([r'\bottomrule',r'\end{tabular}'])
    (args.output/'summary_table.tex').write_text('\n'.join(table)+'\n')
    full=[r'\begin{longtable}{lrrrrr}',r'\toprule',
          r'Case & Reference & jun/PBE0 & jun/20\% & 3F12-/PBE0 & 3F12-/20\%\\',
          r'\midrule\endhead']
    for name,row in jun_rows.items():
        values=[f"{row[m]['error_kcal_mol']:+.3f}" for m in MODELS]
        other=f12_rows.get(name)
        values += [f"{other[m]['error_kcal_mol']:+.3f}" if other else '---' for m in MODELS]
        label=name.replace('_',r'\_')
        full.append(r'\texttt{'+label+'} & '+f"{row['reference_atomization_kcal_mol']:.3f}"+' & '+' & '.join(values)+r'\\')
    full.extend([r'\bottomrule',r'\end{longtable}'])
    (args.output/'full_table.tex').write_text('\n'.join(full)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
