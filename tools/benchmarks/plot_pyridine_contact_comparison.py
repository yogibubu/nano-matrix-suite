"""Plot verified pyridine contact and optical-only areas on their common scale."""
from pathlib import Path
import json
import platform
import sys
import csv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main(root):
    if platform.node() not in {'oracle.sns.it', 'neo.sns.it'}:
        raise RuntimeError('Run the numerical comparison on an authorized compute host')
    reference = json.loads((root/'reference.json').read_text())
    contact = json.loads((root/'contact-sers-comparison.json').read_text())
    optical = json.loads((root/'sers-comparison.json').read_text())
    if not contact['electronic_contact'] or contact['extra_metal_field']:
        raise ValueError('Inconsistent quantum/optical partition')
    if len(contact.get('intensity_controls', [])) != 2 or not all(
            c['passed'] for c in contact['intensity_controls']):
        raise ValueError('The independently recomputed contact areas are not qualified')
    bands = reference['wilson']
    models = ['No metal field', 'MOUSE atomic charge/dipole',
              'Full quantum molecule-metal']
    names = ['Isolated molecule', 'Optical environment only', 'Quantum molecule–metal']
    colors = ['#9aa4af', '#197d88', '#b25c37']
    records = optical['rows'] + contact['rows']
    rows = []
    for metal in ('Ag', 'Au'):
        for band in bands:
            entries = []
            for model in models:
                matches = [r for r in records if r['metal'] == metal and
                           r['band'] == band and r['model'] == model and
                           r['channel'] == 'normal-normal']
                if len(matches) != 1:
                    raise ValueError('Missing or duplicated normal-channel result')
                entries.append(matches[0])
            if not all(np.isfinite(r['area']) and r['area'] > 0 for r in entries):
                raise ValueError('Nonpositive or nonfinite area')
            r = dict(metal=metal,band=band,frequency_cm=entries[0]['frequency_cm'])
            for key, entry in zip(('isolated','optical','quantum'), entries, strict=True):
                r[key+'_area'] = entry['area']
                r[key+'_relative'] = entry['relative']
                r[key+'_real_area'] = entry['area_real_tensor']
            r['quantum_to_optical_area'] = r['quantum_area']/r['optical_area']
            rows.append(r)
    plt.rcParams.update({'font.size':9,'pdf.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False})
    fig,axes = plt.subplots(2,2,figsize=(9,6.1),layout='constrained')
    for i, metal in enumerate(('Ag','Au')):
        subset = [r for r in rows if r['metal']==metal]
        for j, suffix in enumerate(('area','relative')):
            ax=axes[i,j]
            for k, (key,name,color) in enumerate(zip(
                    ('isolated','optical','quantum'),names,colors,strict=True)):
                ax.bar(np.arange(4)+(k-1)*.25,[r[key+'_'+suffix] for r in subset],
                       width=.24,label=name,color=color)
            ax.set(xticks=np.arange(4),xticklabels=bands,xlabel='Pyridine band',
                   title=f'Pyridine / {metal}$_{{20}}$',
                   ylabel='Area / common scale' if j==0 else 'Band 1 = 100')
            if j==0:
                all_values=[r[k+'_area'] for r in subset for k in ('isolated','optical','quantum')]
                if max(all_values)/min(all_values)>100:
                    ax.set_yscale('log')
                else:
                    ax.ticklabel_format(axis='y',style='sci',scilimits=(-2,3))
            if i==0 and j==1:
                ax.legend(frameon=False,fontsize=8)
    fig.savefig(root/'pyridine_contact_comparison.pdf')
    fig.savefig(root/'pyridine_contact_comparison.png',dpi=180)
    (root/'contact-optical-comparison.json').write_text(json.dumps(dict(
        scope='Frozen molecular coordinates, fixed metal nuclei; same optical and vibrational prefactors',
        rows=rows,intensity_controls=contact['intensity_controls']),indent=2)+'\n')
    with (root/'contact-optical-comparison.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    lines=[r'\begin{table}[!htbp]',r'\centering',
           r'\caption{Pyridine line areas and band-1-normalized ratios at 514.5~nm in the normal--normal channel. Both models retain the same molecular geometry and modes.}',
           r'\label{tab:contact}',r'\begin{tabular}{llrrrr}',r'\toprule',
           r' & & \multicolumn{2}{c}{Common-scale area} & \multicolumn{2}{c}{Band 1 = 100}\\',
           r'Metal & Band & Optical only & Quantum & Optical only & Quantum\\',r'\midrule']
    for r in rows:
        lines.append(f"{r['metal']} & {r['band']} & {r['optical_area']:.5g} & {r['quantum_area']:.5g} & {r['optical_relative']:.3f} & {r['quantum_relative']:.3f}"+r'\\')
    lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    (root/'contact_table.tex').write_text('\n'.join(lines)+'\n')
    print(json.dumps(rows,indent=2),flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]))
