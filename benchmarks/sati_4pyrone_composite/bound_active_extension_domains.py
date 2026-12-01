#!/usr/bin/env python3
"""Apply general number-moment bounds to the declared active-space controls."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
from scipy.special import voigt_profile
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from composite_frequency_fgr_proxy import S0_FCHK,T1_FCHK,RESULTS,aligned_model_inputs
from run_wang_landau_fgr import json_safe
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel,harmonic_gaussian_generator
from matrix_trinity.vibronic_variational import FiniteVibrationalStates,embed_variational_states,gaussian_number_moment
from matrix_trinity.vibronic_local_states import truncate_local_ground_state_projection
from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR
from matrix_gf.harmonic import CM_PER_HARTREE
base=json.loads((RESULTS/'t1_local_spectator_domain_audit.json').read_text())
reference=json.loads((RESULTS/'t1_local_add20_ho8_8k_seed111448.json').read_text())
s,t=map(read_gaussian_fchk,(S0_FCHK,T1_FCHK));j,k,*_=aligned_model_inputs(s,t)
model=HarmonicVibronicModel(s.harmonic_frequencies_cm,t.harmonic_frequencies_cm,j,np.sqrt(t.harmonic_frequencies_cm)*k,reference['electronic_gap_cm-1'],np.zeros(3),np.zeros((3,27))).emission_model()
g=harmonic_gaussian_generator(model);matrix=g['matrix'].copy();matrix[(~np.eye(54,dtype=bool))&(abs(matrix)<=1e-5)]=0
path=RESULTS/'t1_local_10_19_20_23_L6_grid47_ho12.npz'
with np.load(path,allow_pickle=False) as d:
 local=FiniteVibrationalStates(d['basis'],d['energies_cm'],d['eigenvectors'],d['frequencies_cm'],json.loads(str(d['diagnostics_json'])))
local=truncate_local_ground_state_projection(local,8)
initial=embed_variational_states(local,t.harmonic_frequencies_cm,np.array([9,18,19,22]))
weights=np.zeros(27);weights[np.array(reference['diagnostics']['spectator_modes'])]=.75
norm=gaussian_number_moment(matrix,g['linear'],g['log_ground'],initial,maximum_grid_entries=64_000_000)
moment=gaussian_number_moment(matrix,g['linear'],g['log_ground'],initial,final_log_weights=weights,maximum_grid_entries=64_000_000)
sigma=50/(2*np.sqrt(2*np.log(2)));factor=GOLDEN_RULE_FACTOR*(46.6/CM_PER_HARTREE)**2
edge=reference['importance']['diagnostics']['energy_max_cm']; origin=reference['diagnostics']['vibronic_origin_cm']
cap_bound=factor*voigt_profile(0,sigma,0)*moment['moment']*np.exp(-46*.75)
energy_bound=factor*voigt_profile(edge-origin,sigma,0)*norm['moment']
report=dict(schema='matrix.sati.active_extension_domain_bounds.v1',initial_extension=dict(active_t1_modes_1based=[10,19,20,23],projection_cutoff=8,transformed_norm=norm,number_moment=moment,occupation_tail_bound_s_1=cap_bound,energy_tail_bound_s_1=energy_bound,combined_omitted_rate_bound_s_1=cap_bound+energy_bound,source_state_sha256=hashlib.sha256(path.read_bytes()).hexdigest()),final_extension=[])
for energy in (30,34):
 file=RESULTS/f't1_local_s0_add19_E{energy}k_levels6000_setup.json'
 if not file.exists():continue
 d=json.loads(file.read_text())
 if 'diagnostics' not in d:continue
 origin=d['diagnostics']['vibronic_origin_cm']
 if origin>=edge:raise ValueError('expanded active origin exceeds the energy cutoff')
 eb=factor*voigt_profile(edge-origin,sigma,0)*base['thresholded_generator_norm']['moment']
 cb=base['adopted_domain_occupation_tail_bound']['rate_tail_upper_bound_s_1']
 report['final_extension'].append(dict(file=file.name,occupation_tail_bound_s_1=cb,energy_tail_bound_s_1=eb,combined_omitted_rate_bound_s_1=cb+eb,occupation_bound_is_conservative=True,justification='initial wavefunction and Gaussian generator unchanged; the new spectator set is a subset of the reference spectator set'))
joint_file=RESULTS/'t1_local_s0_add19_t1_add20_E34k_1k_seed831711.json'
if joint_file.exists():
 joint=json.loads(joint_file.read_text())
 if 'diagnostics' in joint:
  joint_origin=joint['diagnostics']['vibronic_origin_cm']
  if joint_origin>=edge:raise ValueError('joint active origin exceeds spectator energy edge')
  eb=factor*voigt_profile(edge-joint_origin,sigma,0)*norm['moment']
  report['joint_extension']=dict(file=joint_file.name,occupation_tail_bound_s_1=cap_bound,energy_tail_bound_s_1=eb,combined_omitted_rate_bound_s_1=cap_bound+eb,occupation_bound_is_conservative=True,justification='same expanded initial state; smaller spectator set than used in its number moment')
output=RESULTS/'t1_local_active_extension_domain_bounds.json';output.write_text(json.dumps(json_safe(report),indent=2,allow_nan=False)+'\n')
print('T1 expanded domain bound',cap_bound+energy_bound,flush=True);print(output)
