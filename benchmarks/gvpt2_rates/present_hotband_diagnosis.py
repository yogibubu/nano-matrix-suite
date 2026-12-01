"""Summarize same-field hot-band controls without fitting molecular data."""
from pathlib import Path
import argparse
import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--quantum-control', type=Path, required=True)
    parser.add_argument('--selection-control', type=Path, required=True)
    parser.add_argument('--local-reference', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--closure-status', type=Path)
    args = parser.parse_args()
    paths = [args.baseline, args.quantum_control, args.selection_control, args.local_reference]
    reports = [json.loads(path.read_text()) for path in paths]
    labels = [r['label'] for r in reports[0]['sequences']]
    if any([r['label'] for r in report['sequences']] != labels for report in reports):
        raise ValueError('sequence assignments differ between comparisons')
    computed = np.array([[r['spacing_cm'] for r in report['sequences']] for report in reports])
    experiment = np.array([r['experimental_spacing_cm'] for r in reports[0]['sequences']])
    args.output.mkdir(parents=True, exist_ok=True)
    names = ['GVPT2 q3', 'GVPT2 q4', 'GVPT2 wider selection', 'Local dressed polyads']
    rows = []
    for i, label in enumerate(labels):
        rows.append(dict(sequence=label, experiment_cm=experiment[i], **{
            key:float(computed[j,i]) for j,key in enumerate(('gvpt2_q3_cm','gvpt2_q4_cm','gvpt2_wider_cm','local_polyad_cm'))}))
    with (args.output/'diagnosis_table.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    figure, axes = plt.subplots(1, 2, figsize=(8,4.4), layout='constrained')
    position = np.arange(len(labels))
    for j in (0,2,3):
        axes[0].scatter(computed[j],position+(j-1)*.09,label=names[j],s=24)
    axes[0].scatter(experiment,position-.17,marker='D',color='black',label='Experiment',s=20)
    axes[0].set(yticks=position,yticklabels=labels,xlabel='Hot-band spacing (cm$^{-1}$)')
    axes[0].invert_yaxis()
    axes[0].legend(fontsize=7)
    axes[0].axvline(0,color='.7',lw=.7)
    axes[1].barh(position-.16,computed[2]-computed[0],height=.3,label='Wider selection')
    axes[1].barh(position+.16,computed[3]-computed[0],height=.3,label='Local dressed polyads')
    axes[1].set(yticks=position,yticklabels=labels,xlabel='Change from baseline (cm$^{-1}$)')
    axes[1].invert_yaxis()
    axes[1].axvline(0,color='.7',lw=.7)
    axes[1].legend(fontsize=7)
    figure.savefig(args.output/'diagnosis.pdf')
    figure.savefig(args.output/'diagnosis.png',dpi=180)
    summary = dict(inputs=dict(zip(names,map(str,paths))),
        rms_errors_cm=dict(zip(names,np.sqrt(np.mean((computed-experiment)**2,axis=1)).tolist())),
        maximum_changes_from_baseline_cm=dict(zip(names,np.max(abs(computed-computed[0]),axis=1).tolist())),
        sequences=rows,
        scope='Fixed source field. Quantum and resonance-selection controls plus a finite local second-order dressed reference. Does not isolate electronic-structure errors from missing force constants or full VCI effects.')
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    lines=['# Same-field hot-band diagnosis: '+reports[0]['input']['molecule'],'',
        'All spacings are in cm⁻¹. The '+reports[0]['input']['method']+' '+reports[0]['input']['coordinate_system']+' field is unchanged; no shifts or fitted molecular parameters are used.','',
        '| Sequence | Experiment | GVPT2 q3 | GVPT2 q4 | Wider selection | Local dressed polyads |',
        '|---|---:|---:|---:|---:|---:|']
    for row in rows:
        lines.append('| '+row['sequence']+' | '+' | '.join(f'{v:+.4f}' for k,v in row.items() if k!='sequence')+' |')
    lines += ['', '## RMS errors', '']
    lines += [f'- {name}: {value:.6f}' for name,value in summary['rms_errors_cm'].items()]
    lines += ['', '## Interpretation', '',
        'The local calculation retains every available cubic and quartic coupling inside each selected target polyad. External cubic states enter through a symmetric second-order Löwdin self-energy. Separate nonresonant polyads remain separate. This retains all supplied modes through the source field and external contractions.', '',
        'The local reference diagnoses treatment dependence; it is not a full converged VCI. Semidiagonal quartic acquisition and the external second-order approximation remain common limitations. The baseline kernel regression is absent from every comparison.', '',
        'The local reference has a maximum external cubic coupling/gap ratio of '+str(reports[3]['maximum_external_cubic_mixing'])+'. The finite local result is not designated globally converged.', '',
        'The largest finite local change is '+str(float(np.max(abs(computed[3]-computed[0]))))+' cm^-1. Consequently, the present residual cannot be assigned exclusively to the electronic functional/basis.', '',
        'Wrong-sign sequences in the local reference: '+', '.join(label for label, observed, calculated in zip(labels, experiment, computed[3]) if observed*calculated<0)+'.', '']
    if args.closure_status is not None:
        status=json.loads(args.closure_status.read_text())
        summary['closure_status']=status
        lines += ['## External-space closure attempts', '', *[item['result'] for item in status['attempts']], '']
    if all('hot_A_s_inverse' in row for row in reports[3]['sequences']):
        rate_rows = []
        for baseline, local in zip(reports[0]['sequences'], reports[3]['sequences']):
            rate_rows.append(dict(sequence=baseline['label'],
                baseline_A_s_inverse=baseline['hot_A_s_inverse'],
                local_A_s_inverse=local['hot_A_s_inverse'],
                A_change_percent=100*(local['hot_A_s_inverse']/baseline['hot_A_s_inverse']-1),
                baseline_area_ratio=baseline['net_absorption_area_ratio_hot_over_cold'],
                local_area_ratio=local['net_absorption_area_ratio_hot_over_cold']))
        with (args.output/'probabilities_table.csv').open('w') as handle:
            writer=csv.DictWriter(handle,fieldnames=list(rate_rows[0]))
            writer.writeheader()
            writer.writerows(rate_rows)
        summary['transition_probabilities']=rate_rows
        (args.output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
        lines += ['## Transition probabilities', '',
            'The comparison recomputes the local eigenvectors and the second-order dipole contractions with matching internal/external exclusions. It does not obtain probabilities by replacing frequencies alone. Both columns are predictions, not measured absolute Einstein coefficients.', '',
            '| Sequence | Baseline A (s^-1) | Local A (s^-1) | Change (%) |',
            '|---|---:|---:|---:|']
        for row in rate_rows:
            lines.append(f"| {row['sequence']} | {row['baseline_A_s_inverse']:.6f} | {row['local_A_s_inverse']:.6f} | {row['A_change_percent']:+.3f} |")
        lines += ['', 'A reduced kernel should be qualified against a frozen, explicitly identified reference table. It should not be refitted to absorb these changes of the molecular reference model.', '']
    (args.output/'REPORT.md').write_text('\n'.join(lines))
    print(json.dumps({k:summary[k] for k in ('rms_errors_cm','maximum_changes_from_baseline_cm')},indent=2))


if __name__ == '__main__':
    main()
