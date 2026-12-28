"""Plot the portable fixed-photon results without electronic/nuclear recomputation."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.constants import physical_constants
from matrix_sparks.execution import require_compute_host

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
a=p.parse_args();require_compute_host();a.output.mkdir(parents=True,exist_ok=True)
s=json.loads((a.data/'summary.json').read_text()); ev=physical_constants['Hartree energy in eV'][0]
fig,axes=plt.subplots(1,2,figsize=(7.0,2.9),layout='constrained',gridspec_kw={'width_ratios':[1.25,1]})
colors={'Harmonic':'#356ea3','ZAFF_DVR':'#218568'}
labels={'Harmonic':'Harmonic','ZAFF_DVR':'ZAFF/DVR'}
x=np.linspace(12.30,13.40,3000);sigma=.015
states=[[0,0,0],[1,0,0],[0,1,0],[0,0,1],[2,0,0]]
for name in colors:
    with np.load(a.data/f'{name}-lines.npz') as f:
        binding=f['transition_energies_hartree']*ev; strength=f['cross_sections_Mb'][0,3]
        broadened=np.exp(-.5*((x[:,None]-binding[None,:])/sigma)**2)@strength/(sigma*np.sqrt(2*np.pi))
    axes[0].plot(x,broadened,color=colors[name],lw=1.3,label=labels[name])
    bands=s['models'][name]['bands']; rows=[next(b for b in bands if b['target']==t) for t in states]
    offset=-.055 if name=='Harmonic' else .055
    axes[1].scatter(np.arange(5)+offset,[b['beta'] for b in rows],color=colors[name],s=24,
        marker='o' if name=='Harmonic' else 's',label=labels[name])
axes[0].set(xlabel='Binding energy / eV',ylabel='Cross-section density / Mb eV$^{-1}$')
axes[0].text(.03,.96,'(a) Photon energy 21.218 eV',transform=axes[0].transAxes,va='top',fontsize=9)
axes[0].legend(frameon=False,fontsize=8,loc='upper right')
axes[1].set(xticks=np.arange(5),xticklabels=['000','100','010','001','200'],ylabel='Anisotropy parameter $\\beta$',ylim=(0,1.5))
axes[1].text(.03,.96,'(b) Assigned vibronic lines',transform=axes[1].transAxes,va='top',fontsize=9)
axes[1].axhline(0,color='.7',lw=.6);axes[1].set_xlabel('Ionic state: bend, symmetric, antisymmetric')
for ax in axes:ax.spines[['top','right']].set_visible(False);ax.tick_params(labelsize=8)
for ext in ['pdf','png']:fig.savefig(a.output/f'water_fixed_photon.{ext}',dpi=200)
