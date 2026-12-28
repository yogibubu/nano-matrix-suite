import json,socket
from pathlib import Path
import numpy as np
assert socket.getfqdn().lower()=='mac-2.homenet.telecomitalia.it'
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
base=Path('/Users/vincenzobarone/CodexRuns/vrc-tst-20261105/oh_methanol/electronic_completion/frozen_energy');d=np.load(base/'resolved_qualified_14_refined/resolved.npz');s=json.loads((base/'qualified_flux_summary.json').read_text());plt.rcParams.update({'font.family':'sans-serif','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,ax=plt.subplots(1,2,figsize=(6.5,2.6),layout='constrained');e=d['energy_cm'];j=d['j'];m=(e<=4000);n=(j<=200);z=np.ma.masked_less_equal(d['crp'][n][:,m],0);im=ax[0].pcolormesh(e[m],j[n],z,norm=LogNorm(),cmap='viridis',shading='auto',rasterized=True);ax[0].set(xlabel=r'$E$ / cm$^{-1}$',ylabel=r'$J$',title='(a) Variational entrance state sum');fig.colorbar(im,ax=ax[0],label=r'$N(E,J)$',pad=.02)
t=np.array(s['temperature_K']);cap=np.array(s['capture_rate_cm3_molecule_s']);se=np.array(s['standard_error']);can=np.array(s['canonical_positive_flux_cm3_molecule_s']);ax[1].plot(t,can*1e9,'s--',color='#999999',label='Canonical positive flux');ax[1].errorbar(t,cap*1e9,yerr=2*se*1e9,fmt='o-',color='#12647d',capsize=3,label=r'Thermal average of $N(E,J)$');ax[1].set(xlabel=r'$T$ / K',ylabel=r'Coefficient / $10^{-9}$ cm$^3$ molecule$^{-1}$ s$^{-1}$',title='(b) OH + methanol, acquired field');ax[1].legend(frameon=False,fontsize=7,loc='best');fig.savefig(base/'mcpdft_capture_flux.pdf');fig.savefig(base/'mcpdft_capture_flux.png',dpi=220);plt.close(fig)
