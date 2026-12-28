from pathlib import Path
import hashlib,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[2]/'docs/research/mr_pbe/pyridine_mc_nac_20261225/MC_VG_control'
a=json.loads((root/'comparison.json').read_text());factor=8065.54393734921
data={s:np.loadtxt(root/f'{s}_VG_full27.csv',delimiter=',',skiprows=1)for s in ['npi','pipi']}
scale=data['pipi'][:,1].max()
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,ax=plt.subplots(figsize=(11,5.5));fig.subplots_adjust(left=.1,right=.975,bottom=.21,top=.81)
for s,color,mult,label in [('npi','#2369a1',20,r'$n\pi^*$ (×20)'),('pipi','#cf6627',1,r'$\pi\pi^*$')]:
 d=data[s];x=d[:,0]/factor;y=d[:,1]/scale*mult
 ax.plot(x,y,color=color,lw=1.6,label=label);ax.fill_between(x,y,0,color=color,alpha=.09)
 origin=a['states'][{'npi':'B1','pipi':'B2'}[s]]['MC_VG_origin_ev'];ax.axvline(origin,color=color,ls=(0,(3,4)),lw=.9,alpha=.65)
 ax.annotate(f'0–0: {origin:.3f} eV',(origin,1.08),ha='center',color=color,fontsize=10)
ax.set(xlim=(4.2,5.9),ylim=(0,1.2),xlabel='Photon energy / eV',ylabel='Relative dipole-strength density')
ax.set_yticks([0,.25,.5,.75,1.]);ax.grid(axis='y',alpha=.15);ax.legend(loc='upper right',frameon=False)
fig.suptitle('Pyridine: uncoupled vertical gradient',y=.975,fontsize=18,fontweight='semibold')
fig.text(.5,.885,'MC-DFT energies + H20 nuclear field  ·  Franck–Condon  ·  300 K',ha='center',color='#444444')
fig.text(.1,.085,'27 harmonic modes; Gaussian σ = 50 cm⁻¹. The nπ* band is multiplied by 20.',fontsize=10,color='#444444')
fig.text(.1,.038,'MC-DFT vertical energies; coupling to A₂ and DVR are not included.',fontsize=10,color='#444444')
for ext in ['png','pdf','svg']:fig.savefig(root/f'pyridine_vertical_gradient_MC.{ext}',dpi=180)
report={'model':'harmonic VG 27 modes, uncoupled','temperature_K':300,'sigma_cm':50,'intensity_display_factors':{'npi':20,'pipi':1},'normalization':'one common factor; explicit x20 display factor for weak npi band','source_sha256':{s:hashlib.sha256((root/f'{s}_VG_full27.csv').read_bytes()).hexdigest()for s in data},'MC_alignment':True,'DVR_included':False,'nonadiabatic_couplings_included':False}
(root/'MC_figure_provenance.json').write_text(json.dumps(report,indent=2)+'\n')
print(root/'pyridine_vertical_gradient_MC.png')
