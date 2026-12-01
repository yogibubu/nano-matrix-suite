#!/usr/bin/env python3
"""Plot common-state correlated vertical-energy errors without energy fitting."""
import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path(__file__).resolve().parents[2]/'docs/reports/tda_frozen_validation_20261022'
if '--pyridine-pyrrole' in sys.argv:OUT=OUT.parent/'tda_pyridine_pyrrole_20261022'
d=json.loads((OUT/'summary.json').read_text())
systems=[x['system'] for x in d['manifest']['systems']]
models=[('original',r'Original $\lambda=1$','#777777'),('selected',r'Selected $\lambda=0.9$','#2458a5'),('std2_20','std2','#c55a11')]
fig,axes=plt.subplots(2,len(systems),figsize=(3.1*len(systems),5.8),sharey=True,layout='constrained')
for i,basis in enumerate(('aug-cc-pVDZ','aug-cc-pVTZ')):
 for j,system in enumerate(systems):
  ax=axes[i,j];rows=[r for r in d['rows'] if r['system']==system and r['basis']==basis];common=[r for r in rows if all(k in r['predictions'] for k,_,_ in models)]
  ax.axhline(0,color='black',lw=.8);ax.axhspan(-.1,.1,color='#dddddd',alpha=.5)
  for k,label,color in models:
   for family,marker in [('npi','^'),('ppi','o'),('rydberg','s')]:
    subset=[r for r in common if r['family']==family]
    ax.scatter([r['tbe_ev'] for r in subset],[r['predictions'][k]['error_ev'] for r in subset],s=34,marker=marker,facecolors='none',edgecolors=color,lw=1.25)
  ax.set(title=f'{system.capitalize()} / '+('AVDZ' if i==0 else 'AVTZ')+f'\n{len(common)}/{len(rows)} common targets',xlabel='QUEST vertical energy / eV')
  if j==0:ax.set_ylabel('Calculated - QUEST / eV')
  ax.grid(alpha=.15)
from matplotlib.lines import Line2D
handles=[Line2D([],[],color=c,marker='o',mfc='none',ls='',label=l) for _,l,c in models]
handles += [Line2D([],[],color='black',marker=m,mfc='none',ls='',label=l) for m,l in [('^',r'$n\pi^*$'),('o',r'$\pi\pi^*$'),('s','Rydberg')]]
fig.legend(handles=handles,loc='outside lower center',ncol=6 if len(systems)==3 else 3,frameon=False,fontsize=9)
fig.suptitle('Frozen model: identical PBE0 orbitals across response methods; no refit',fontsize=11)
for ext in ('png','pdf'):fig.savefig(OUT/f'vertical_energy_errors.{ext}',dpi=180)
