#!/usr/bin/env python3
"""Bound the omitted spectator domain for the reported four/four-mode model."""
import hashlib,json,resource,socket,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from composite_frequency_fgr_proxy import S0_FCHK,T1_FCHK,RESULTS
from run_wang_landau_fgr import json_safe
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_trinity.vibronic_variational import FiniteVibrationalStates,embed_variational_states,gaussian_number_moment
from matrix_trinity.vibronic_local_states import truncate_local_ground_state_projection
from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR
from matrix_gf.harmonic import CM_PER_HARTREE
if socket.gethostname().split('.')[0]!='oracle':raise RuntimeError('Oracle required')
resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
output=RESULTS/'current_four_mode_spectator_domain.json'
if output.exists():raise FileExistsError(output)
source=RESULTS/'t1_sparse_add20_S0E42k_residual1024_seed853051.json'
report=json.loads(source.read_text())
s,t=map(read_gaussian_fchk,(S0_FCHK,T1_FCHK))
state=RESULTS/'t1_local_10_19_20_23_L6_grid47_ho12.npz'
with np.load(state,allow_pickle=False) as d:
 local=FiniteVibrationalStates(d['basis'],d['energies_cm'],d['eigenvectors'],d['frequencies_cm'],json.loads(str(d['diagnostics_json'])))
local=truncate_local_ground_state_projection(local,8)
initial=embed_variational_states(local,t.harmonic_frequencies_cm,np.array([9,18,19,22]))
with np.load(RESULTS/'sparse_sampling_gaussian_generator_original.npz',allow_pickle=False) as d:
 m=d['matrix'].copy();l=d['linear'];logground=float(d['log_ground'])
m[(~np.eye(54,dtype=bool))&(abs(m)<=1e-5)]=0
spectators=np.array(report['diagnostics'][1]['spectator_modes'])
weights=np.zeros(27);weights[spectators]=.75
norm=gaussian_number_moment(m,l,logground,initial,maximum_grid_entries=64000000)
moment=gaussian_number_moment(m,l,logground,initial,final_log_weights=weights,maximum_grid_entries=64000000)
sigma=50/(2*np.sqrt(2*np.log(2)));factor=GOLDEN_RULE_FACTOR*(46.6/CM_PER_HARTREE)**2
spectral_lower=report['diagnostics'][1]['spectral_interval_cm'][0]
origin_upper=26887.248070151978+initial.energies_cm[0]-.5*s.harmonic_frequencies_cm[spectators].sum()-spectral_lower
edge=report['domain']['energy_max_cm']
if edge<=origin_upper:raise ValueError('energy edge does not exceed the enclosed origin')
peak=1/(np.sqrt(2*np.pi)*sigma)
occupation=factor*peak*moment['moment']*np.exp(-46*.75)
energy=factor*peak*np.exp(-.5*((edge-origin_upper)/sigma)**2)*norm['moment']
result=dict(schema='matrix.sati.current_spectator_domain.v1',execution_host=socket.gethostname(),
 active_s0_modes_1based=[19,20,22,23],active_t1_modes_1based=[10,19,20,23],initial_projection_cutoff=8,
 domain=report['domain'],spectator_modes_1based=(spectators+1).tolist(),transformed_norm=norm,number_moment=moment,
 final_active_spectral_lower_bound_cm=spectral_lower,origin_upper_bound_cm=origin_upper,
 occupation_tail_bound_s_1=float(occupation),energy_tail_bound_s_1=float(energy),combined_omitted_rate_bound_s_1=float(occupation+energy),
 initial_state_sha256=hashlib.sha256(state.read_bytes()).hexdigest(),model_key=report['model_keys'][1],
 source_report_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
 bounds_include_roundoff_enclosure=False,full_molecular_rate_qualified=False,
 scope='Fixed finite Hamiltonian and HO8 local state, declared thresholded Gaussian; Chernoff occupation bound and Gaussian energy tail using a Gershgorin spectral enclosure. No interval-arithmetic rounding enclosure; active-space, force-field and basis errors excluded.')
output.write_text(json.dumps(json_safe(result),indent=2,allow_nan=False)+'\n')
print(json.dumps(dict(occupation=occupation,energy=energy,total=occupation+energy)),flush=True)
