#!/usr/bin/env python3
"""Acquire a larger T1 field and qualify local states with the general solver."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from composite_frequency_fgr_proxy import T1_FCHK,B3_T1_FCHK,RESULTS
from run_variational_overlaps import projected_field
from run_wang_landau_fgr import json_safe
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_trinity.vibronic_local_states import solve_local_quartic_ground_state
from matrix_trinity.vibronic_variational import FiniteVibrationalStates
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--active-t1',type=int,nargs='+',required=True)
parser.add_argument('--ho-cutoff',type=int,default=12)
parser.add_argument('--cases',nargs='+',default=['5:39','6:47','7:55','6:55'])
args=parser.parse_args()
rev,b3=map(read_gaussian_fchk,(T1_FCHK,B3_T1_FCHK))
log=B3_T1_FCHK.parent/'4pyrone_T1_B3LYP_631plusGd_C2v_opt_vpt2.log'
active=np.array(args.active_t1)-1
field,transport=projected_field(b3,rev,log,active)
key=hashlib.sha256(field.cubic_cm.tobytes()+field.quartic_cm.tobytes()+field.frequencies_cm.tobytes()).hexdigest()
label='_'.join(map(str,args.active_t1)); cases=[]; states=[]
output=RESULTS/f't1_local_{label}_qualification_ho{args.ho_cutoff}.json'
for case in args.cases:
 width,points=case.split(':'); width=float(width); points=int(points)
 name=f't1_local_{label}_L{width:g}_grid{points}_ho{args.ho_cutoff}.npz'
 path=RESULTS/name
 if path.exists():
  with np.load(path,allow_pickle=False) as data:
   if str(data['field_sha256'])!=key: raise ValueError('saved field checksum mismatch')
   state=FiniteVibrationalStates(data['basis'],data['energies_cm'],data['eigenvectors'],data['frequencies_cm'],json.loads(str(data['diagnostics_json'])))
  info=state.diagnostics
  if (info['half_width_dimensionless']!=width or info['grid_points_per_axis']!=points or info['maximum_total_quanta']!=args.ho_cutoff): raise ValueError('saved local grid/projection controls mismatch')
 else:
  state=solve_local_quartic_ground_state(field,half_width=width,grid_points=points,maximum_total_quanta=args.ho_cutoff,maximum_grid_points=12_000_000)
  np.savez_compressed(path,basis=state.basis,energies_cm=state.energies_cm,eigenvectors=state.eigenvectors,frequencies_cm=state.frequencies_cm,diagnostics_json=np.array(json.dumps(json_safe(state.diagnostics))),field_sha256=np.array(key))
 cases.append(dict(file=name,state_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),**state.diagnostics)); states.append(state)
 comparisons=[dict(reference=cases[1]['file'],expanded=c['file'],energy_change_cm=float(s.energies_cm[0]-states[1].energies_cm[0]),squared_wavefunction_overlap=float(abs(np.vdot(states[1].eigenvectors[:,0],s.eigenvectors[:,0]))**2)) for c,s in zip(cases[2:],states[2:])]
 passed=len(cases)>=4 and all(abs(c['energy_change_cm'])<1e-3 and 1-c['squared_wavefunction_overlap']<1e-8 for c in comparisons) and all(c['outer_box_probability']<1e-7 for c in cases[1:])
 report=dict(schema='matrix.sati.t1_local_state_qualification.v1',active_t1_modes_1based=args.active_t1,field_sha256=key,local_state_numerical_controls_passed=passed,accepted_local_state_files=[c['file'] for c in cases[1:]] if passed else [],cases=cases,comparisons=comparisons,transport=transport,potential_modified=False,global_bound_state_claimed=False,source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (T1_FCHK,B3_T1_FCHK,log)})
 output.write_text(json.dumps(json_safe(report),indent=2,allow_nan=False)+'\n')
 print(name,float(state.energies_cm[0]),'outer',state.diagnostics['outer_box_probability'],'HO norm',state.diagnostics['ho_projection_retained_norm'],'passed',passed,flush=True)
