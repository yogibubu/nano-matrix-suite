#!/usr/bin/env python3
"""Paired finite spectral probes for a new S0 mode, on an identical HO basis.

The remaining spectator configurations are fixed, not sampled. These probes
are conditional FGR contributions, not a total molecular rate or a basis
convergence certificate. Reference and expanded retain the same five-mode
quadratic frame; only pure/mixed anharmonic terms involving the new mode vary.
"""
import argparse
import hashlib
import json
import resource
import socket
import sys
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from composite_frequency_fgr_proxy import RESULTS,S0_FCHK,T1_FCHK,aligned_model_inputs
from run_wang_landau_fgr import json_safe
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_trinity.vibronic_active_audit import retain_anharmonic_modes
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
from matrix_trinity.vibronic_variational import FiniteVibrationalStates,embed_variational_states
from matrix_trinity.vibronic_local_states import truncate_local_ground_state_projection
from matrix_trinity.vibronic_vpt2 import SAMVPT2Field
from matrix_trinity.vibronic_sparse import build_sparse_quartic_hamiltonian,SparseSpectatorObservable
from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--mode',type=int,default=15)
p.add_argument('--energy',type=float,default=30000.)
args=p.parse_args()
if socket.gethostname().split('.')[0]!='oracle':raise RuntimeError('Oracle required')
resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
out=RESULTS/f's0_add{args.mode}_E{args.energy:g}_conditional_probe.json'
if out.exists():raise FileExistsError(out)
source=RESULTS/'remaining_mode_blocks'/f's0_core_plus_{args.mode:02d}.npz'
with np.load(source,allow_pickle=False) as d:
 active=d['active_modes_1based']-1
 field=SAMVPT2Field(**{k:d[k].item() if d[k].ndim==0 else d[k] for k in d.files if k!='active_modes_1based'})
core=[i for i,m in enumerate(active+1) if m!=args.mode]
reference=retain_anharmonic_modes(field,np.array(core))
initialpath=RESULTS/'t1_local_10_19_20_23_L6_grid47_ho12.npz'
with np.load(initialpath,allow_pickle=False) as d:
 initial=FiniteVibrationalStates(d['basis'],d['energies_cm'],d['eigenvectors'],d['frequencies_cm'],json.loads(str(d['diagnostics_json'])))
initial=truncate_local_ground_state_projection(initial,8)
s,t=map(read_gaussian_fchk,(S0_FCHK,T1_FCHK));j,k,*_=aligned_model_inputs(s,t)
initial=embed_variational_states(initial,t.harmonic_frequencies_cm,np.array([9,18,19,22]))
model=HarmonicVibronicModel(s.harmonic_frequencies_cm,t.harmonic_frequencies_cm,j,np.sqrt(t.harmonic_frequencies_cm)*k,26887.248070151978,np.zeros(3),np.zeros((3,27)))
report=dict(schema='matrix.sati.s0_mode_conditional_probe.v1',status='running',
 execution_host=socket.gethostname(),memory_limit_bytes=128*1024**3,
 active_modes_1based=active+1,added_mode_1based=args.mode,energy_bound_cm=args.energy,
 maximum_total_quanta=40,full_molecular_rate_qualified=False,
 total_rate_computed=False,finite_basis_convergence_certified=False,
 initial_state_sha256=hashlib.sha256(initialpath.read_bytes()).hexdigest(),
 field_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),models=[])
start=time.monotonic()
def save():
 report['elapsed_seconds']=time.monotonic()-start
 out.write_text(json.dumps(json_safe(report),indent=2,allow_nan=False)+'\n')
with threadpool_limits(limits=4,user_api='blas'):
 hamiltonians=[]
 for label,f in (('reference',reference),('expanded',field)):
  begin=time.monotonic()
  h=build_sparse_quartic_hamiltonian(f,maximum_total_quanta=40,
   maximum_harmonic_energy_cm=args.energy,maximum_states=300000,
   maximum_nonzeros=100000000,maximum_sparse_bytes=8*1024**3)
  hamiltonians.append(h)
  print(label,'sparse matrix',h.diagnostics,'seconds',time.monotonic()-begin,flush=True)
  save()
 href,ham=hamiltonians
 if not np.array_equal(href.basis,ham.basis):raise ArithmeticError('paired finite bases differ')
 for label,h in (('reference',href),('expanded',ham)):
  observer=SparseSpectatorObservable(model,initial,h,active,[46.6/CM_PER_HARTREE,0,0],
   gaussian_sigma_cm=50/(2*np.sqrt(2*np.log(2))),matrix_zero_tolerance=1e-5,
   maximum_grid_entries=1000000000,maximum_harmonic_pairs=200000000,
   maximum_moment_grid_entries=1000000000,cache_gaussian_components=True,
   total_filter_tolerance_s_1=1.,maximum_matvec_work=1000000000000,workers=4)
  rows=np.zeros((3,len(observer.spectator_modes)),int)
  index=list(observer.spectator_modes).index(13)
  rows[:,index]=[0,4,8]
  item=dict(label=label,hamiltonian_sha256=h.fingerprint,basis_size=len(h.basis),cases=[])
  report['models'].append(item);save()
  for row in rows:
   begin=time.monotonic();value=float(observer.anharmonic(row[None,:])[0]*GOLDEN_RULE_FACTOR)
   bound=float(observer.filter_error_estimate(row[None,:])[0]*GOLDEN_RULE_FACTOR)
   item['cases'].append(dict(spectator_mode14_quanta=int(row[index]),
    all_other_spectators_zero=True,conditional_rate_s_1=value,
    filter_error_bound_s_1=bound,elapsed_seconds=time.monotonic()-begin))
   print(label,item['cases'][-1],flush=True);save()
  observer.close()
 report['paired_changes']=[dict(spectator_mode14_quanta=a['spectator_mode14_quanta'],
  conditional_rate_change_s_1=b['conditional_rate_s_1']-a['conditional_rate_s_1'],
  combined_filter_error_bound_s_1=a['filter_error_bound_s_1']+b['filter_error_bound_s_1'])
  for a,b in zip(report['models'][0]['cases'],report['models'][1]['cases'])]
 report['status']='Conditional fixed-basis mode-inclusion probes complete; total rate and basis controls pending';save()
