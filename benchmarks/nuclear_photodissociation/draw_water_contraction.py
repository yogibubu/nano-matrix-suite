"""Fixed-input complete versus contracted water absorption figure."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

with np.load('water_contraction_comparison.npz') as q:
 x=q['photon_eV'];full=q['full'];curves={k:q[k] for k in q.files if k not in ('photon_eV','full')}
take=(x>=8.6)&(x<=10.8);peak=max(full[take])
fig,(a,b)=plt.subplots(2,1,figsize=(6.8,5.3),sharex=True,layout='constrained',gridspec_kw={'height_ratios':[3,1]})
a.plot(x,full/1e-18,color='.2',lw=1.9,label='Complete fragment basis: 74 functions')
for label,color,style in [('24','#168a88','--'),('32','#b35f21',':')]:
 if label not in curves:continue
 a.plot(x,curves[label]/1e-18,color=color,ls=style,lw=1.4,label=f'Contracted fragment basis: {label} functions')
 b.plot(x,100*(curves[label]-full)/peak,color=color,ls=style,lw=1.3)
a.set_ylabel('Absorption cross section / Mb');a.legend(frameon=False,fontsize=8)
a.text(.97,.95,'(a)',transform=a.transAxes,ha='right',va='top')
b.axhline(0,color='.6',lw=.7);b.set_ylabel('Difference / %\nof complete peak');b.set_xlabel('Photon energy / eV')
b.text(.97,.92,'(b)',transform=b.transAxes,ha='right',va='top');b.set_xlim(8.6,10.8)
for ax in (a,b):ax.spines[['top','right']].set_visible(False)
fig.savefig('water_contraction.pdf');fig.savefig('water_contraction.png',dpi=220)
