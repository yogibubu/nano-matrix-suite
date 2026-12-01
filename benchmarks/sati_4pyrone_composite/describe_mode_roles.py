#!/usr/bin/env python3
"""Describe saved 4-pyrone modes and harmonic accepting-state activity."""
import json,resource,socket,sys,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from composite_frequency_fgr_proxy import S0_FCHK,T1_FCHK,RESULTS,aligned_model_inputs
from run_wang_landau_fgr import json_safe
from matrix_gaussian.fchk import read_gaussian_fchk,BOHR_TO_ANGSTROM
from matrix_gaussian.modes import gaussian_cartesian_modes_to_mass_weighted
from matrix_trinity.vibronic_mode_diagnostics import normal_mode_motion_diagnostics,harmonic_final_occupation_moments
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel,harmonic_gaussian_generator
if socket.gethostname().split('.')[0]!='oracle':raise RuntimeError('Oracle required')
resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
output=RESULTS/'mode_role_diagnostics.json'
if output.exists():raise FileExistsError(output)
s,t=map(read_gaussian_fchk,(S0_FCHK,T1_FCHK));radii={1:.31,6:.76,8:.66}
bonds=[]
for i in range(len(s.atomic_numbers)):
 for j in range(i):
  distance=np.linalg.norm(s.cartesian_coordinates_bohr[i]-s.cartesian_coordinates_bohr[j])*BOHR_TO_ANGSTROM
  if .2<distance<1.23*(radii[int(s.atomic_numbers[i])]+radii[int(s.atomic_numbers[j])]):bonds.append((i,j))
records=[]
for label,f in (('S0',s),('T1',t)):
 modes=gaussian_cartesian_modes_to_mass_weighted(f.normal_modes,f.masses_amu)
 records.append(dict(surface=label,**normal_mode_motion_diagnostics(f.cartesian_coordinates_bohr,f.masses_amu,modes,f.harmonic_frequencies_cm,bonds)))
j,k,*_=aligned_model_inputs(s,t)
model=HarmonicVibronicModel(s.harmonic_frequencies_cm,t.harmonic_frequencies_cm,j,np.sqrt(t.harmonic_frequencies_cm)*k,26887.248070151978,np.zeros(3),np.zeros((3,27))).emission_model()
moments=harmonic_final_occupation_moments(harmonic_gaussian_generator(model),27)
report=dict(schema='matrix.sati.mode_role_diagnostics.v1',execution_host=socket.gethostname(),atomic_numbers=s.atomic_numbers,
 bonds_1based=[(i+1,j+1) for i,j in bonds],surfaces=records,s0_harmonic_accepting_wavepacket=moments,
 source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (S0_FCHK,T1_FCHK)},
 no_chemical_ped_claimed=True,no_per_mode_rate_decomposition_claimed=True)
output.write_text(json.dumps(json_safe(report),indent=2,allow_nan=False)+'\n')
for item in records:
 chosen=[19,20,22,23] if item['surface']=='S0' else [4,9,10,13,19,20,23]
 for row in item['modes']:
  if row['mode_1based'] in chosen:print(item['surface'],row,flush=True)
print('S0 mean occupations',moments['mean_occupation'],flush=True)
