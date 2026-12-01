#!/usr/bin/env python3
"""Plot the frozen-parameter holdout without hiding unqualified targets."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--input',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
data=json.loads(args.input.read_text())
fig,axes=plt.subplots(1,3,figsize=(10.5,3.25),sharey=True,layout='constrained')
for ax,family,title,color in zip(axes,('npi','ppi','spi'),(r'$n\rightarrow\pi^*$',r'$\pi\rightarrow\pi^*$',r'$\sigma\rightarrow\pi^*$'),('#377eb8','#4daf4a','#e41a1c')):
 rows=[r for r in data['rows'] if r['family']==family and r['assigned']]
 for r in rows:
  ax.scatter(r['reference_ev'],r['error_ev'],s=45,facecolors=color if r['automatic_eligible'] else 'none',edgecolors=color,linewidths=1.4)
 ax.axhline(0.,color='.25',lw=.9)
 ax.set_title(f"{title}\n{len(rows)} states; MAE {data['families'][family]['corrected_ev']['mae_ev']:.3f} eV",fontsize=11)
 ax.set_xlabel('QUEST reference energy (eV)')
 ax.set_ylim(-4.1,1.35)
 ax.grid(alpha=.2)
axes[0].set_ylabel('Corrected energy - QUEST (eV)')
axes[2].annotate('Diazirine',xy=(7.271,-3.706489),xytext=(5.6,-3.1),arrowprops=dict(arrowstyle='-',color='.3'),fontsize=9)
fig.suptitle('Frozen energy endpoints; 19 independent molecules\nFilled: automatic pi* criterion passed; open: unresolved',fontsize=11)
args.output.parent.mkdir(parents=True,exist_ok=True)
for extension in ('pdf','png'):
 fig.savefig(args.output.with_suffix('.'+extension),dpi=220)
plt.close(fig)
