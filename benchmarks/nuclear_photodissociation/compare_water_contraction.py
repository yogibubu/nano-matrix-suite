"""Identical-field complete/contracted broadened absorption comparison."""
import json
from pathlib import Path
import numpy as np
from scipy.constants import physical_constants
from scipy.integrate import trapezoid
from matrix_sparks.nuclear_continuum import nuclear_density_from_correlation,photodissociation_cross_section

HeV=physical_constants['Hartree energy in eV'][0];bohr=physical_constants['Bohr radius'][0]*100
with np.load('optical_j48/optical_td.npz') as q:
 t=q['times_au'];take=t<=800;t=t[take];c=q['correlation'][take];x=q['photons_eV']
rho=nuclear_density_from_correlation(t,(c*np.exp(-.5*(.15/HeV*t)**2))[:,None],x/HeV)[:,0]
reference=photodissociation_cross_section(x/HeV,rho,polarization_factor=1.)*bohr**2
take=(x>=8.6)&(x<=10.8);records=[];profiles={}
for folder in sorted(Path('.').glob('contraction[0-9]*')):
 if not (folder/'contraction.json').exists():continue
 r=json.loads((folder/'contraction.json').read_text())
 with np.load(folder/'contracted_optical.npz') as q:y=q['cross_section_cm2']
 r.update(maximum_profile_difference_over_full_peak=float(max(abs(y[take]-reference[take]))/max(reference[take])),
 relative_window_area_difference=float(abs(trapezoid(y[take]-reference[take],x[take]))/trapezoid(reference[take],x[take])))
 records.append(r);profiles[str(r['retained'])]=y
report=dict(window_eV=[8.6,10.8],sigma_eV=.15,duration_au=800,records=records,
 identical_potential_and_optical_source=True,coefficient_renormalization=False)
Path('water_contraction_comparison.json').write_text(json.dumps(report,indent=2)+'\n')
np.savez_compressed('water_contraction_comparison.npz',photon_eV=x,full=reference,**profiles)
print(json.dumps(report,indent=2))
