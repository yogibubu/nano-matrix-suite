#!/usr/bin/env python3
"""Independent GDV E/G/analytic-H validation points for the native composite PES.

No optimization or replacement of previous harmonic/anharmonic jobs. Two jobs
maximum, each with 128 GB; checkpoint guesses follow the verified B3LYP state.
"""
from pathlib import Path
import sys,socket,json,hashlib,subprocess,os
from concurrent.futures import ThreadPoolExecutor
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from matrix_gaussian.fchk import read_gaussian_fchk,lower_to_symmetric
from matrix_gaussian.modes import gaussian_cartesian_modes_to_mass_weighted
from matrix_trinity.native_pes_variational import native_modal_displacements_angstrom
from matrix_chem import BOHR_TO_ANGSTROM
from matrix_chem.topology.elements import atomic_symbol
from composite_frequency_fgr_proxy import S0_FCHK,T1_FCHK
if socket.gethostname().split('.')[0]!='oracle':raise RuntimeError('Oracle required')
OUT=ROOT/'native_zaff_4pyrone_20261023/gdv_holdouts';OUT.mkdir(parents=True,exist_ok=True)
GDV=Path('/example/compute-workspace/gaussian_versions/gdv.j32/gdv')
checks={'S0':Path('/example/compute-workspace/matrix/jobs/20261022-063034-gdv32-4pyrone_S0_B3LYP_631plusGd_opt_vpt2/4pyrone_S0_B3LYP_631plusGd.chk'),'T1':Path('/example/compute-workspace/matrix/jobs/20261022-083023-gdv32-4pyrone_T1_B3LYP_631plusGd_C2v_opt_vpt2/4pyrone_T1_B3LYP_631plusGd_C2v_opt_vpt2.chk')}

def run_point(record):
 state=record['state'];directory=OUT/record['name'];directory.mkdir(exist_ok=True)
 request=directory/'request.json';payload=json.dumps(record,sort_keys=True,indent=2)+'\n'
 if request.exists() and request.read_text()!=payload:raise RuntimeError('immutable GDV request differs')
 request.write_text(payload)
 result=directory/'result.npz'
 if result.exists():return record['name']
 if (directory/'point.gjf').exists():
  previous=(directory/'point.log').read_text(errors='replace') if (directory/'point.log').exists() else ''
  if 'Normal termination of Gaussian' not in previous:raise RuntimeError('incomplete existing GDV point requires inspection: '+record['name'])
 else:
  old=checks[state] if record['name'].endswith('_reference') else OUT/f'{state}_reference/point.chk'
  if not old.exists():raise FileNotFoundError(old)
  route='#p '+('U' if state=='T1' else '')+'B3LYP/6-31+G(d) Freq=NoRaman Guess=Read NoSymm Int=UltraFine SCF=(XQC,MaxCycle=512)'
  lines=[f'%oldchk={old}','%chk=point.chk','%mem=128GB','%nprocshared=8',route,'','Independent native ZAFF holdout; fixed geometry','',f'0 {3 if state=="T1" else 1}']
  lines.extend(f'{atomic_symbol(int(z))} {r[0]:.15f} {r[1]:.15f} {r[2]:.15f}' for z,r in zip(record['atomic_numbers'],record['xyz_angstrom']))
  (directory/'point.gjf').write_text('\n'.join(lines)+'\n\n')
  scratch=directory/'scratch';scratch.mkdir(exist_ok=True)
  env=dict(os.environ,GAUSS_SCRDIR=str(scratch))
  with (directory/'launcher.log').open('wb') as log:subprocess.run([str(GDV/'gdv'),'point.gjf'],cwd=directory,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=7200)
 log=(directory/'point.log').read_text(errors='replace')
 if 'Normal termination of Gaussian' not in log or log.rfind('Error termination')>log.rfind('Normal termination of Gaussian'):raise RuntimeError('GDV failed '+record['name'])
 subprocess.run([str(GDV/'formchk'),'point.chk','point.fchk'],cwd=directory,check=True,stdout=subprocess.DEVNULL)
 data=read_gaussian_fchk(directory/'point.fchk')
 original=np.asarray(record['xyz_angstrom']);returned=data.cartesian_coordinates_bohr*BOHR_TO_ANGSTROM
 if np.max(abs(original-returned))>1e-6:raise RuntimeError('GDV changed the fixed Cartesian frame')
 np.savez_compressed(result,energy_hartree=data.total_energy_hartree,gradient_hartree_per_bohr=data.cartesian_gradient_hartree_per_bohr,hessian_hartree_per_bohr2=lower_to_symmetric(data.cartesian_hessian_lower),xyz_angstrom=returned)
 print(record['name'],'completed',flush=True)
 return record['name']

if __name__=='__main__':
 records=[]
 for state,path,modes,amplitudes in [('S0',S0_FCHK,[15,21],[-2.,2.]),('T1',T1_FCHK,[4,9,13],[-3.,-1.5,1.5,3.])]:
  raw=read_gaussian_fchk(path);xyz=raw.cartesian_coordinates_bohr*BOHR_TO_ANGSTROM
  mw=gaussian_cartesian_modes_to_mass_weighted(raw.normal_modes,raw.masses_amu).reshape(27,-1,3)
  dx=native_modal_displacements_angstrom(raw.harmonic_frequencies_cm,mw,raw.masses_amu)
  common=dict(state=state,atomic_numbers=raw.atomic_numbers.tolist(),electronic_method='B3LYP/6-31+G(d)',memory_GB=128,threads=8,geometry_source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
  records.append(dict(common,name=f'{state}_reference',xyz_angstrom=xyz.tolist(),mode_1based=None,dimensionless_amplitude=0.))
  for mode in modes:
   for q in amplitudes:
    records.append(dict(common,name=f'{state}_mode{mode}_q{q:+g}',xyz_angstrom=(xyz+q*dx[mode-1]).tolist(),mode_1based=mode,dimensionless_amplitude=q))
 (OUT/'manifest.json').write_text(json.dumps(dict(schema='matrix.architect.native_zaff_independent_holdouts.v1',maximum_concurrent_jobs=2,memory_GB_each=128,points=records),indent=2)+'\n')
 with ThreadPoolExecutor(max_workers=2) as pool:
  list(pool.map(run_point,[r for r in records if r['mode_1based'] is None]))
  list(pool.map(run_point,[r for r in records if r['mode_1based'] is not None]))
 print('All independent GDV points complete',flush=True)
