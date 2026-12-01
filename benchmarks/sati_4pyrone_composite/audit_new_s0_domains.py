#!/usr/bin/env python3
"""Actual spectator tails for the two five-mode finite inclusion controls."""
import argparse,hashlib,json,resource,socket,sys,time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from composite_frequency_fgr_proxy import RESULTS,S0_FCHK,T1_FCHK
from run_wang_landau_fgr import json_safe
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_trinity.vibronic_active_audit import retain_anharmonic_modes,gaussian_spectator_tail_bounds
from matrix_trinity.vibronic_mkl import lowest_eigenvalue_inertia_bracket
from matrix_trinity.vibronic_vpt2 import SAMVPT2Field
from matrix_trinity.vibronic_sparse import build_sparse_quartic_hamiltonian
from matrix_trinity.vibronic_variational import FiniteVibrationalStates,embed_variational_states,gaussian_number_moment
from matrix_trinity.vibronic_local_states import truncate_local_ground_state_projection
from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mkl-library');a=p.parse_args()
if socket.gethostname().split('.')[0]!='oracle':raise RuntimeError('Oracle required')
resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
out=RESULTS/'s0_five_mode_spectator_domains.json'
if out.exists():raise FileExistsError(out)
start=time.monotonic();report=dict(schema='matrix.sati.five_mode_domain_bounds.v1',status='running',execution_host=socket.gethostname(),memory_limit_bytes=128*1024**3,models=[],full_molecular_rate_qualified=False)
def save():
 report['elapsed_seconds']=time.monotonic()-start;out.write_text(json.dumps(json_safe(report),indent=2,allow_nan=False)+'\n')
s,t=map(read_gaussian_fchk,(S0_FCHK,T1_FCHK))
initialpath=RESULTS/'t1_local_10_19_20_23_L6_grid47_ho12.npz'
with np.load(initialpath,allow_pickle=False) as d:initial=FiniteVibrationalStates(d['basis'],d['energies_cm'],d['eigenvectors'],d['frequencies_cm'],json.loads(str(d['diagnostics_json'])))
initial=embed_variational_states(truncate_local_ground_state_projection(initial,8),t.harmonic_frequencies_cm,np.array([9,18,19,22]))
with np.load(RESULTS/'sparse_sampling_gaussian_generator_original.npz',allow_pickle=False) as d:m=d['matrix'].copy();l=d['linear'];logground=float(d['log_ground'])
m[(~np.eye(54,dtype=bool))&(abs(m)<=1e-5)]=0
with threadpool_limits(limits=4,user_api='blas'):
 norm=gaussian_number_moment(m,l,logground,initial,maximum_grid_entries=1000000000)
 for mode in (15,21):
  path=RESULTS/'remaining_mode_blocks'/f's0_core_plus_{mode:02d}.npz'
  with np.load(path,allow_pickle=False) as d:
   active=d['active_modes_1based']-1;field=SAMVPT2Field(**{k:d[k].item() if d[k].ndim==0 else d[k] for k in d.files if k!='active_modes_1based'})
  spectators=np.setdiff1d(np.arange(27),active);weights=np.zeros(27);weights[spectators]=.75
  moment=gaussian_number_moment(m,l,logground,initial,final_log_weights=weights,maximum_grid_entries=1000000000)
  for label,f in [('reference',retain_anharmonic_modes(field,np.flatnonzero(active!=mode-1))),('expanded',field)]:
   h=build_sparse_quartic_hamiltonian(f,maximum_total_quanta=40,maximum_harmonic_energy_cm=30000.,maximum_states=300000,maximum_nonzeros=100000000,maximum_sparse_bytes=8*1024**3)
   bracket=(lowest_eigenvalue_inertia_bracket(h,a.mkl_library,tolerance_cm=.02,workers=4) if a.mkl_library else dict(lower_bound_cm=h.spectral_interval_cm[0],method='positive-diagonal-similarity Gershgorin enclosure',bounds_include_roundoff_enclosure=False))
   origin=26887.248070151978+initial.energies_cm[0]-.5*s.harmonic_frequencies_cm[spectators].sum()-bracket['lower_bound_cm']
   bounds=gaussian_spectator_tail_bounds(norm_squared=norm['moment'],exponential_number_moment=moment['moment'],number_tilt=.75,maximum_total_quanta=45,energy_edge_cm=26113.876978447453,vibronic_origin_upper_cm=float(origin),gaussian_sigma_cm=50/(2*np.sqrt(2*np.log(2))),rate_prefactor=GOLDEN_RULE_FACTOR*(46.6/CM_PER_HARTREE)**2)
   record=dict(added_mode_1based=mode,label=label,hamiltonian_sha256=h.fingerprint,basis_size=len(h.basis),active_modes_1based=active+1,spectator_modes_1based=spectators+1,field_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),initial_state_sha256=hashlib.sha256(initialpath.read_bytes()).hexdigest(),lowest_root_bracket=bracket,origin_upper_bound_cm=origin,transformed_norm=norm,number_moment=moment,domain=dict(max_total_quanta=45,energy_max_cm=26113.876978447453),**bounds)
   report['models'].append(record);save();print(mode,label,'origin',origin,'bounds',bounds,flush=True)
 report['status']='Actual finite five-mode spectator tail bounds complete; basis and active-space convergence excluded';save()
