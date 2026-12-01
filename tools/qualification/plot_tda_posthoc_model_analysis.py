#!/usr/bin/env python3
"""Plot sigma descriptor diagnostics and grouped validation without training errors."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--input',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args();d=json.loads(args.input.read_text())
fig,axes=plt.subplots(1,2,figsize=(9.5,3.5),layout='constrained')
colours={'cyclic':'#377eb8','aromatic_cation':'#984ea3','carbene_silylene':'#e41a1c'}
for family,label in [('cyclic','Cyclic systems'),('aromatic_cation','Aromatic cation'),('carbene_silylene','Carbenes / silylenes')]:
 rows=[r for r in d['rows'] if r['family']=='spi' and r['chemical_family']==family]
 axes[0].scatter([r['gap_ev'] for r in rows],[r['required_shift_ev'] for r in rows],label=label,color=colours[family],s=35)
a,b=d['sigma_fits']['affine'];x=np.linspace(1,5.8,100)
axes[0].plot(x,a+b*(x-5.),'--',color='.4',lw=1,label='Affine fit (descriptive)')
axes[0].set(xlabel='TDA-weighted orbital gap (eV)',ylabel='Reference - original energy (eV)',title='14 sigma targets in 11 molecules')
axes[0].legend(fontsize=8);axes[0].grid(alpha=.2)
xx=np.arange(2)
for offset,model,label,colour in [(-.18,'constant','Constant sigma shift','#377eb8'),(.18,'affine','Gap-dependent sigma shift','#e41a1c')]:
 values=[d[key][model]['mae_ev'] for key in ('leave_one_molecule_out','leave_one_family_out')]
 bars=axes[1].bar(xx+offset,values,width=.34,label=label,color=colour)
 axes[1].bar_label(bars,fmt='%.3f',padding=3,fontsize=9)
axes[1].set_xticks(xx,['Leave one molecule out','Leave one family out'])
axes[1].set(ylabel='Cross-validated MAE (eV)',title='Equal molecular regression weights',ylim=(0,2.5))
axes[1].legend(fontsize=8);axes[1].grid(axis='y',alpha=.2);axes[1].set_axisbelow(True)
args.output.parent.mkdir(parents=True,exist_ok=True)
for ext in ('pdf','png'):fig.savefig(args.output.with_suffix('.'+ext),dpi=220)
plt.close(fig)
