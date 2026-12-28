"""Fixed-resolution angular, radial, temporal and box tests from saved packets."""
import json
from pathlib import Path
import numpy as np
from scipy.constants import physical_constants
from scipy.integrate import trapezoid
from matrix_sparks.nuclear_continuum import nuclear_density_from_correlation,photodissociation_cross_section

HtoeV=physical_constants['Hartree energy in eV'][0]
bohr_cm=physical_constants['Bohr radius'][0]*100
photons=np.linspace(7.5,12.2,471)
window=(photons>=8.6)&(photons<=10.8)
sigma=.15

def spectrum(name,duration):
 with np.load(Path(name)/'optical_td.npz') as a:
  take=a['times_au']<=duration
  t=a['times_au'][take];c=a['correlation'][take]
  if abs(t[-1]-duration)>1e-8:raise ValueError('Requested endpoint unavailable')
 damped=c*np.exp(-.5*(sigma/HtoeV*t)**2)
 rho=nuclear_density_from_correlation(t,damped[:,None],photons/HtoeV)[:,0]
 return photodissociation_cross_section(photons/HtoeV,rho,polarization_factor=1.)*bohr_cm**2

def compare(a,b):
 x=photons[window];a=a[window];b=b[window]
 return dict(maximum_difference_over_reference_peak=float(max(abs(a-b))/max(a)),
  absolute_profile_L1_over_reference_area=float(trapezoid(abs(a-b),x)/trapezoid(a,x)),
  relative_area_change=float(abs(trapezoid(a-b,x))/trapezoid(a,x)),
  peak_shift_eV=float(x[np.argmax(b)]-x[np.argmax(a)]))

final=spectrum('optical_j64',1200)
tests={
 'angular_48_to_64':compare(final,spectrum('optical_j48',1200)),
 'radial_order_6_to_7':compare(spectrum('optical_j48',800),spectrum('optical_radial7',800)),
 'duration_800_to_1200':compare(final,spectrum('optical_j64',800)),
 'box_10_to_12_bohr':compare(spectrum('optical_j48',800),spectrum('optical_box10',800))}
# Practical observable criterion, fixed here before reading the controls.
passed=all(v['maximum_difference_over_reference_peak']<.01 and v['relative_area_change']<.01
 and abs(v['peak_shift_eV'])<=.02 for v in tests.values())
report=dict(gaussian_sigma_eV=sigma,window_eV=[8.6,10.8],tests=tests,
 stopping_criterion=dict(profile_peak_fraction=.01,relative_area=.01,peak_eV=.02),
 passed=passed,peak_eV=float(photons[np.argmax(final)]),peak_cross_section_cm2=float(max(final)),
 scope='Broadened absorption only; product-state flux and unsmoothed resonance convergence are separate observables.')
Path('optical_grid_convergence.json').write_text(json.dumps(report,indent=2)+'\n')
np.savez('water_absorption_sigma015.npz',photons_eV=photons,cross_section_cm2=final,
 angular48_cross_section_cm2=spectrum('optical_j48',1200))
print(json.dumps(report,indent=2))
