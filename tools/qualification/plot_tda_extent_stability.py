#!/usr/bin/env python3
"""Publication figure for the fixed-parameter extent stability study."""
from pathlib import Path
import json
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'docs/reports/tda_extent_stability_20261022'
s=json.loads((OUT/'summary.json').read_text())
plt.rcParams.update({'font.size':9,'axes.linewidth':.8})
f,ax=plt.subplots(1,2,figsize=(7.2,2.9),layout='constrained')
colors={'pyridine':'#1f5a99','pyrrole':'#d05a36','uracil':'#2b8c6b'}
for system in colors:
 for basis,style in [('avdz','--'),('avtz','-')]:
  rr=[r for r in s['virtual_groups'] if r['system']==system and r['basis']==basis]
  ax[0].semilogy([r['window_ev'] for r in rr],[max(1e-6,r['max_abs_energy_change_ev']) for r in rr],style,marker='o',markersize=3,color=colors[system],label=f'{system}, {"AVDZ" if basis=="avdz" else "AVTZ"}')
ax[0].axhline(.05,color='.45',lw=.8,ls=':');ax[0].set(xlabel='Virtual window above HOMO / eV',ylabel='Maximum tracked Rydberg shift / eV',title='a  Truncation at fixed basis')
handles,labels=ax[0].get_legend_handles_labels()
f.legend(handles,labels,frameon=False,fontsize=7,ncol=3,loc='lower center',bbox_to_anchor=(.5,-.14))
ax[0].grid(axis='y',color='.9')
bases=['avdz','avtz','extra'];x=list(range(3))
for key,label,color in [('baseline_ev',r'$\beta=0$','#999999'),('energy_ev',r'Default $\beta=0.5$','#1f5a99')]:
 ax[1].plot(x,[s['uracil_diagnostics'][b][key]-6.052 for b in bases],'o-',label=label,color=color)
ax[1].axhline(0,color='.4',lw=.8);ax[1].set_xticks(x,['AVDZ','AVTZ','AVDZ + ET']);ax[1].set(ylabel='Tracked uracil error / eV',title='b  Basis and extra diffuse control');ax[1].legend(frameon=False,fontsize=8);ax[1].grid(axis='y',color='.9')
for ext in ('pdf','png'):f.savefig(OUT/f'extent_stability.{ext}',dpi=300,bbox_inches='tight')
