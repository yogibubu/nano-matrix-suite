"""Fixed-input convergence and unshifted water B/D absorption comparison."""
from pathlib import Path
import argparse,json
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.integrate import trapezoid
from scipy.constants import physical_constants
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matrix_trinity.spectral_metrics import spectral_profile_distances

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--sigma',type=float,choices=(.1,.15),default=.15)
args=parser.parse_args()
root=Path('.')
a=np.load(root/'optical_j48/optical_td.npz');b=np.load(root/'optical_j64/optical_td.npz')
x=b['photons_eV'];s=b['cross_section_cm2'];coarse=a['cross_section_cm2']
if args.sigma==.15:
 with np.load('water_absorption_sigma015.npz') as wider:
  x=wider['photons_eV'];s=wider['cross_section_cm2'];coarse=wider['angular48_cross_section_cm2']
ra=json.loads((root/'optical_j48/optical_td.json').read_text());rb=json.loads((root/'optical_j64/optical_td.json').read_text())
data=np.loadtxt('H2O_Leiden.txt');energy=1239.841984/data[:,0]
idx=np.argsort(energy);energy=energy[idx];cross=data[idx,1]
grid=np.arange(6.,13.,.002)
# Broaden strength (sigma/omega), matching the model's pre-omega Gaussian.
measured=grid*gaussian_filter1d(np.interp(grid,energy,cross/energy),args.sigma/.002,mode='nearest')
experiment=np.interp(x,grid,measured)
window=(x>=8.6)&(x<=10.8)
report=dict(window_eV=[8.6,10.8],gaussian_sigma_eV=args.sigma,energy_shift_eV=0.,intensity_scale_fitted=False,
 angular_profile_max_relative_difference=float(max(abs(s[window]-coarse[window]))/max(s[window])),
 angular_integrated_strength_relative_difference=float(abs(trapezoid(s[window]-coarse[window],x[window]))/trapezoid(s[window],x[window])),
 angular_peak_shift_eV=float(x[window][np.argmax(s[window])]-x[window][np.argmax(coarse[window])]),
 experimental_source='Leiden H2O compilation; original Mota/Fillion and other source references are retained in the downloaded header',
 experiment_contains_C_band=True,model_states=['X','B','D','Eprime'],
 model_peak_eV=float(x[np.argmax(s)]),computed_spectrum='Coherent four-state spin-free J=1/parity-odd response from J=0 ground state',
 final_norm_relative_difference=rb['norm_relative_difference'],
 correlation_tail_fraction=float(abs(b['correlation'][-1]/b['correlation'][0])
  *np.exp(-.5*(args.sigma/physical_constants['Hartree energy in eV'][0]*b['times_au'][-1])**2)),
 measured_window_peak_eV=float(x[window][np.argmax(experiment[window])]),
 absolute_window_area_ratio=float(trapezoid(s[window],x[window])/trapezoid(experiment[window],x[window])))
if min(s[window])>=0:
 report['shape_comparison_with_measured_total']=spectral_profile_distances(x[window],experiment[window],s[window])
report['scope']='Measured total includes C-X near 124 nm; the supplied model covers B/D optical amplitudes. No fitted shift, scale or missing C contribution is inserted.'
Path('optical_comparison.json').write_text(json.dumps(report,indent=2)+'\n')
fig,(ax,err)=plt.subplots(2,1,figsize=(7.1,5.9),sharex=True,gridspec_kw={'height_ratios':[3,1]},layout='constrained')
ax.plot(x,experiment/1e-18,color='.32',lw=1.5,label='Measured total absorption, broadened')
ax.plot(x,coarse/1e-18,color='#48a5a3',ls='--',lw=1.5,label='Four-state model, 48 angular functions')
ax.plot(x,s/1e-18,color='#253c78',lw=1.9,label='Four-state model, 64 angular functions')
ax.axvline(1239.841984/124.,color='.6',ls=':',lw=1)
ax.text(1239.841984/124.,.79*ax.get_ylim()[1],'C band in measured total',ha='center',va='bottom',fontsize=8)
ax.set_ylabel('Absorption cross section / Mb');ax.legend(frameon=False,fontsize=8,loc='upper left')
ax.text(.97,.97,'(a)',transform=ax.transAxes,ha='right',va='top',fontsize=10)
err.plot(x,100*(s-coarse)/max(s[window]),color='#253c78',lw=1.2)
err.axhline(0,color='.6',lw=.7);err.set_ylabel('Difference / %\nof peak');err.set_xlabel('Photon energy / eV')
err.text(.97,.93,'(b)',transform=err.transAxes,ha='right',va='top',fontsize=10)
err.set_xlim(8.6,10.8)
for panel in (ax,err):panel.spines[['top','right']].set_visible(False)
fig.savefig('water_absorption.pdf');fig.savefig('water_absorption.png',dpi=220)
print(json.dumps(report,indent=2))
