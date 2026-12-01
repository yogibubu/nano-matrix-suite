#!/usr/bin/env python3
"""Acquire new mixed S0 controls after explicit adaptive calibration expansion."""
import argparse,json,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import acquire_native_zaff_holdouts as driver
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_gaussian.modes import gaussian_cartesian_modes_to_mass_weighted
from matrix_trinity.native_pes_variational import native_modal_displacements_angstrom
from matrix_chem import BOHR_TO_ANGSTROM
p=argparse.ArgumentParser();p.add_argument('--data-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
old=args.data_root.resolve()/'gdv_holdouts';output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
old_manifest=json.loads((old/'independent-validation-manifest.json').read_text())
extra=[dict(r,data_role='adaptive calibration after failure of the preceding field') for r in old_manifest['points'] if r['state']=='S0']
(output/'calibration-extra.json').write_text(json.dumps(dict(points=extra),indent=2)+'\n')
records=[dict(r,result_npz=str(old/r['name']/'result.npz')) for r in old_manifest['points'] if r['state']=='T1']
raw=read_gaussian_fchk(driver.S0_FCHK);xyz=raw.cartesian_coordinates_bohr*BOHR_TO_ANGSTROM
modes=gaussian_cartesian_modes_to_mass_weighted(raw.normal_modes,raw.masses_amu).reshape(27,-1,3)
dx=native_modal_displacements_angstrom(raw.harmonic_frequencies_cm,modes,raw.masses_amu)
new=[]
for q15 in (-.75,.75):
 for q21 in (-.5,.5):
  name=f'S0_repair_validation_q15{q15:+g}_q21{q21:+g}'
  new.append(dict(name=name,state='S0',atomic_numbers=raw.atomic_numbers.tolist(),xyz_angstrom=(xyz+q15*dx[14]+q21*dx[20]).tolist(),mode_1based=[15,21],dimensionless_amplitude=[q15,q21],electronic_method='B3LYP/6-31+G(d)',memory_GB=128,threads=8,geometry_source_sha256=hashlib.sha256(driver.S0_FCHK.read_bytes()).hexdigest(),data_role='new independent control; excluded from repaired calibration'))
records.extend(dict(r,result_npz=str(output/r['name']/'result.npz')) for r in new)
(output/'independent-validation-manifest.json').write_text(json.dumps(dict(schema='matrix.architect.native_zaff_independent_validation.v1',preceding_failed_S0_controls_reclassified=True,points=records),indent=2)+'\n')
driver.OUT=output
reference=output/'S0_reference'
if not reference.exists():reference.symlink_to(old/'S0_reference',target_is_directory=True)
with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(driver.run_point,new))
print('New S0 controls and unchanged independent T1 controls ready',flush=True)
