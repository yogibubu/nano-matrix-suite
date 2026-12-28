"""Plot stored perturbative coefficients; no new molecular calculation."""
import argparse,json
from pathlib import Path
from full_metric_benchmark_common import require_compute_host
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--fluoro-results',type=Path);p.add_argument('--interference',action='store_true')
a=p.parse_args();require_compute_host()
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42})
fig,axes=plt.subplots(1,2,figsize=(10.5,3.4));colors=['#287f8c','#ce613b']
labels=['Rectilinear','Curvilinear'];x=np.arange(3)
for k,chart in enumerate(['rectilinear','curvilinear']):
 h=json.loads((a.campaign/'water_production'/f'HDO_fine_{chart}.json').read_text())['H31']
 vals=[h[q]['imag'][2] for q in ['bare','induced','pre_elimination']]
 axes[0].bar(x+(k-.5)*.32,vals,width=.32,color=colors[k],label=labels[k])
 if not a.interference:
  d=json.loads(((a.fluoro_results/f'{chart}_HW_closed.json') if a.fluoro_results else (a.campaign/f'{chart}_HW_normalised.json')).read_text())['rows']
  chosen=[]
  for mode,rotor in [(0,0),(3,0),(4,2)]:
   parent=[int(i==mode) for i in range(12)]
   r=next(r for r in d if r['parent']==parent and r['rotor_level']==rotor)
   chosen.append(100*(r['HW_factor']-1))
  axes[1].bar(x+(k-.5)*.32,chosen,width=.32,color=colors[k])
for ax in axes:
 ax.axhline(0,color='#244658',lw=.7);ax.spines[['top','right']].set_visible(False)
axes[0].set_xticks(x,['Direct','Induced','Sum']);axes[0].set_ylabel(r'$\mathrm{Im}\,K_c\; (\mathrm{cm}^{-1})$')
axes[0].set_title('(a) HDO: direct and induced terms',fontsize=11);axes[0].legend(frameon=False,fontsize=9)
if a.interference:
 if a.fluoro_results is None:raise ValueError('stored closed amplitudes required for the interference figure')
 d=json.loads((a.fluoro_results/'perturbative_closure_qualification.json').read_text())
 rows=sorted((r for r in d['rows'] if sum(r['parent'])==2),key=lambda r:r['rotor_level'])
 if len(rows)!=2:raise ValueError('exactly the two recorded overtone components are required')
 values=np.array([[z[1]*1000 for z in r['signed_amplitude_orders_C_D']] for r in rows])
 display=np.column_stack((values,values.sum(axis=1)))
 barcolors=['#287f8c','#ce613b','#9582a8','white']
 names=['Borrowed fundamental',r'First-order response',r'Second-order response','Total amplitude']
 for i in range(4):
  axes[1].bar(np.arange(2)+(i-1.5)*.18,display[:,i],width=.17,
   color=barcolors[i],edgecolor='#244658' if i==3 else barcolors[i],linewidth=1.,label=names[i])
 axes[1].set_xticks([0,1],[r'$\tau=0$',r'$\tau=1$'])
 axes[1].set_ylim(-.17,1.16)
 for i,text in enumerate(['Destructive','Constructive']):axes[1].text(i,1.07,text,ha='center',fontsize=9)
 axes[1].set_xlabel('Resolved overtone component')
 axes[1].set_ylabel(r'$\mathrm{Im}\,M\; (10^{-3}\,\mathrm{D})$')
 axes[1].set_title('(b) Vinyl fluoride: interference of amplitudes',fontsize=11)
 axes[1].legend(frameon=False,fontsize=8,ncol=2,loc='upper center',bbox_to_anchor=(.5,-.22))
else:
 axes[1].set_xticks(x,['485','943','970']);axes[1].set_xlabel(r'Harmonic parent frequency ($\mathrm{cm}^{-1}$)')
 axes[1].set_ylabel(r'$100(F_{\rm HW}-1)\; (\%)$');axes[1].set_title('(b) Vinyl fluoride: fundamental lines',fontsize=11)
fig.tight_layout(rect=(0,.07 if a.interference else 0,1,1));a.output.parent.mkdir(parents=True,exist_ok=True)
fig.savefig(a.output.with_suffix('.pdf'));fig.savefig(a.output.with_suffix('.png'),dpi=220)
