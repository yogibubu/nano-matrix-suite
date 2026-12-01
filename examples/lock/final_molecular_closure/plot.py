#!/usr/bin/env python3
"""Render the frozen molecular qualification from its CSV/JSON evidence."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out',type=Path,required=True)
target=parser.parse_args().out
r=json.loads((target/'report.json').read_text())
rows=list(csv.DictReader((target/'residuals.csv').open()))
mask=np.array([p['role']=='validation' for p in rows])
obs=np.array([float(p['observed_MHz']) for p in rows])
init=np.array([float(p['QM_MHz']) for p in rows])-obs
final=np.array([float(p['residual_MHz']) for p in rows])
changes=np.array([float(p['numerical_change_MHz']) for p in rows])
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,ax=plt.subplots(2,2,figsize=(10,7.2),constrained_layout=True)
for m,label,color in [(~mask,'Training','#225e9c'),(mask,'Held out','#d16b12')]:
 ax[0,0].scatter(obs[m]/1000,np.maximum(abs(init[m]),1e-10),facecolors='none',edgecolors=color,s=28,label=label+' QM')
 ax[0,0].scatter(obs[m]/1000,np.maximum(abs(final[m]),1e-10),color=color,s=15,label=label+' refined')
 ax[0,1].scatter(obs[m]/1000,final[m],color=color,s=22,label=label)
 ax[1,1].scatter(obs[m]/1000,np.maximum(abs(changes[m]),1e-12),color=color,s=22)
ax[0,0].set(yscale='log',xlabel='Observed frequency (GHz)',ylabel='Absolute residual (MHz)',title='(a) QM prediction and refinement');ax[0,0].legend(fontsize=7,ncol=2)
ax[0,1].axhline(0,color='black',lw=.6);ax[0,1].axhspan(-.1,.1,color='grey',alpha=.25,label='Experimental uncertainty')
ax[0,1].set(xlabel='Observed frequency (GHz)',ylabel='Refined residual (MHz)',title='(b) Residual physical-model error');ax[0,1].legend(fontsize=7)
parameters=r['parameters'];ax[1,0].bar(range(7),[x['QM_displacement_sigma'] for x in parameters],color=['#b82e35' if x['active_bound'] else '#225e9c' for x in parameters])
ax[1,0].set_xticks(range(7),['A','B','C','F',r'$\rho_a$',r'$V_3$',r'$V_6$']);ax[1,0].set(ylabel='Displacement / declared QM sigma',title='(c) Physical parameter shifts');ax[1,0].axhline(0,color='black',lw=.6)
ax[1,1].axhline(.01,color='black',ls='--',lw=.8,label='Numerical budget: 0.01 MHz');ax[1,1].set(xlabel='Observed frequency (GHz)',ylabel='Absolute numerical change (MHz)',yscale='log',title='(d) Full spaces: 48 to 72 grid points');ax[1,1].legend(fontsize=7)
fig.savefig(target/'qualification.pdf');fig.savefig(target/'qualification.png',dpi=170);plt.close(fig)
