#!/usr/bin/env python3
"""Fresh off-grid GDV points, excluded from the joint ZAFF4 calibration."""
import acquire_native_zaff_holdouts as driver
from concurrent.futures import ThreadPoolExecutor
import json,hashlib
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_gaussian.modes import gaussian_cartesian_modes_to_mass_weighted
from matrix_trinity.native_pes_variational import native_modal_displacements_angstrom
from matrix_chem import BOHR_TO_ANGSTROM
records=[]
for state,path in [('S0',driver.S0_FCHK),('T1',driver.T1_FCHK)]:
 raw=read_gaussian_fchk(path);xyz=raw.cartesian_coordinates_bohr*BOHR_TO_ANGSTROM
 modes=gaussian_cartesian_modes_to_mass_weighted(raw.normal_modes,raw.masses_amu).reshape(27,-1,3)
 dx=native_modal_displacements_angstrom(raw.harmonic_frequencies_cm,modes,raw.masses_amu)
 common=dict(state=state,atomic_numbers=raw.atomic_numbers.tolist(),electronic_method='B3LYP/6-31+G(d)',memory_GB=128,threads=8,geometry_source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),data_role='independent; excluded from current local/nonlocal fit')
 if state=='T1':
  for mode in [4,9,13]:
   for q in [-2.25,2.25]:records.append(dict(common,name=f'{state}_validation_mode{mode}_q{q:+g}',xyz_angstrom=(xyz+q*dx[mode-1]).tolist(),mode_1based=mode,dimensionless_amplitude=q))
 else:
  for sign in [-1,1]:records.append(dict(common,name=f'S0_validation_mixed_{sign:+d}',xyz_angstrom=(xyz+sign*(1.25*dx[14]-.75*dx[20])).tolist(),mode_1based=[15,21],dimensionless_amplitude=[sign*1.25,-sign*.75]))
(driver.OUT/'independent-validation-manifest.json').write_text(json.dumps(dict(schema='matrix.architect.native_zaff_independent_validation.v1',points=records),indent=2)+'\n')
with ThreadPoolExecutor(max_workers=2):
 with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(driver.run_point,records))
print('Fresh off-grid validation points complete',flush=True)
