"""Display the extraction checks, without presenting them as final products."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
with np.load('water_product_distribution_comparison.npz') as q:
 x=q['translational_energy_eV'];y=q['signed_binned_distributions'];energies=q['photon_eV']
index=int(np.argmin(abs(energies-10.2)));dx=x[1]-x[0]
y=gaussian_filter1d(y,.05/dx,axis=-1)/dx
fig,axes=plt.subplots(2,1,figsize=(6.4,5.5),sharex=True,layout='constrained')
for iw,color,label in [(0,'#b35f21','0.050 eV'),(1,'#168a88','0.025 eV')]:
 axes[0].plot(x,y[iw,2,index],color=color,lw=1.5,label=f'Energy half width: {label}')
for ir,color,label in [(1,'#7253a0','5 bohr'),(2,'#168a88','6 bohr')]:
 axes[1].plot(x,y[1,ir,index],color=color,lw=1.5,label=f'Extraction distance: {label}')
for label,ax in zip(('(a)','(b)'),axes):
 ax.set_ylabel('Conditional current density / eV$^{-1}$')
 ax.legend(frameon=False,fontsize=8,loc='upper right')
 ax.text(.02,.95,label,transform=ax.transAxes,ha='left',va='top')
 ax.spines[['top','right']].set_visible(False)
ax.set_xlim(0,5);ax.set_xlabel('Translational energy / eV')
axes[0].set_title('Extraction checks at 10.2 eV photon energy',fontsize=11)
fig.savefig('water_product_extraction_checks.pdf');fig.savefig('water_product_extraction_checks.png',dpi=200)
