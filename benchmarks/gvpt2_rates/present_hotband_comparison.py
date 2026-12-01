"""Render assigned hot-band spacings and separately label predicted areas."""
from pathlib import Path
import argparse
import json

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def mode(label):
    return '\\nu_{'+label[2:]+'}' if label.startswith('nu') and label[2:].isdigit() else label


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--comparison', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    report = json.loads(args.comparison.read_text())
    cases = report['sequences']
    args.output.mkdir(exist_ok=True,parents=True)
    labels = ['$'+mode(row['carrier'])+';'+mode(row['spectator'])+'$' for row in cases]
    positions = np.arange(len(cases))
    predicted = np.array([r['spacing_cm'] for r in cases])
    measured = np.array([r['experimental_spacing_cm'] for r in cases])
    areas = np.array([r['net_absorption_area_ratio_hot_over_cold'] for r in cases])
    plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig, ax = plt.subplots(1,2,figsize=(7.2,max(2.8,.3*len(cases)+1.)),layout='constrained')
    ax[0].scatter(measured,positions-.08,color='#333333',marker='D',label='Experiment',s=22,zorder=3)
    ax[0].scatter(predicted,positions+.08,color='#287889',label='Direct GVPT2',s=26,zorder=3)
    for j, a, b in zip(positions,measured,predicted):
        ax[0].plot([a,b],[j,j],color='.7',linewidth=.8)
    ax[0].axvline(0,color='.8',linewidth=.7)
    ax[0].set(yticks=positions,yticklabels=labels,xlabel='Hot-band spacing (cm$^{-1}$)')
    ax[0].invert_yaxis()
    ax[0].legend(fontsize=8,loc='best')
    ax[0].set_title('(a) Measured and calculated spacings',loc='left',fontsize=9)
    ax[1].barh(positions,areas,color='#287889',height=.55)
    ax[1].set(yticks=positions,yticklabels=labels,xlabel='Hot / fundamental integrated absorption')
    ax[1].invert_yaxis()
    ax[1].set_title(f"(b) Predicted area ratios at {cases[0]['temperature_K']:g} K",loc='left',fontsize=9)
    fig.savefig(args.output/'hotband_comparison.pdf')
    fig.savefig(args.output/'hotband_comparison.png',dpi=180)
    slash=chr(92)
    table=[r'\begin{tabular}{lrrrrr}',r'\toprule',
        r'Sequence & $\Delta_{\rm exp}$ & $\Delta_{\rm QM}$ & Error & $A_{\rm hot}$ (s$^{-1}$) & $R_{300}$ '+slash*2,r'\midrule']
    for row,label in zip(cases,labels):
        table.append(' & '.join([label,f"{row['experimental_spacing_cm']:+.2f}",f"{row['spacing_cm']:+.3f}",
            f"{row['spacing_error_cm']:+.3f}",f"{row['hot_A_s_inverse']:.4f}",
            f"{row['net_absorption_area_ratio_hot_over_cold']:.3f}"])+r' '+slash*2)
    table.extend([r'\bottomrule',r'\end{tabular}'])
    (args.output/'comparison_table.tex').write_text('\n'.join(table)+'\n')


if __name__=='__main__':
    main()
