#!/usr/bin/env python3
"""Bound spectator truncation using general Gaussian number moments and paired runs."""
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
from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR
from matrix_gf.harmonic import CM_PER_HARTREE
s,t=map(read_gaussian_fchk,(S0_FCHK,T1_FCHK)); j,k,*_=aligned_model_inputs(s,t)
reference=json.loads((RESULTS/'t1_local_residual_tail128k_seed111448.json').read_text())
model=HarmonicVibronicModel(s.harmonic_frequencies_cm,t.harmonic_frequencies_cm,j,np.sqrt(t.harmonic_frequencies_cm)*k,reference['electronic_gap_cm-1'],np.zeros(3),np.zeros((3,27))).emission_model()
state_path=RESULTS/'t1_local_10_19_23_L6_grid47_ho12.npz'
with np.load(state_path,allow_pickle=False) as data:
 local=FiniteVibrationalStates(data['basis'],data['energies_cm'],data['eigenvectors'],data['frequencies_cm'],json.loads(str(data['diagnostics_json'])))
initial=embed_variational_states(local,t.harmonic_frequencies_cm,np.array([9,18,22]))
g=harmonic_gaussian_generator(model); matrix=g['matrix'].copy(); off=~np.eye(54,dtype=bool);matrix[off&(abs(matrix)<=1e-5)]=0
full_norm=gaussian_number_moment(g['matrix'],g['linear'],g['log_ground'],initial)
threshold_norm=gaussian_number_moment(matrix,g['linear'],g['log_ground'],initial)
sigma=50/(2*np.sqrt(2*np.log(2))); factor=GOLDEN_RULE_FACTOR*(46.6/CM_PER_HARTREE)**2
spectators=np.array(reference['diagnostics']['spectator_modes']); rows=[]
for log_r in np.linspace(.05,2.0,40):
 weights=np.zeros(27); weights[spectators]=log_r
 try: moment=gaussian_number_moment(matrix,g['linear'],g['log_ground'],initial,final_log_weights=weights)
 except ValueError: break
 bound=factor*voigt_profile(0,sigma,0)*moment['moment']*np.exp(-34*log_r)
 rows.append(dict(log_r=log_r,rate_tail_upper_bound_s_1=bound,**moment))
 print('r',np.exp(log_r),'moment',moment['moment'],'rate tail bound',bound,flush=True)
best=min(rows,key=lambda x:x['rate_tail_upper_bound_s_1'])
extended_best=min((dict(log_r=row['log_r'],moment=row['moment'],rate_tail_upper_bound_s_1=row['rate_tail_upper_bound_s_1']*np.exp(-12*row['log_r'])) for row in rows),key=lambda x:x['rate_tail_upper_bound_s_1'])
edge=reference['importance']['diagnostics']['energy_max_cm']; origin=reference['diagnostics']['vibronic_origin_cm']
energy_bound=factor*voigt_profile(edge-origin,sigma,0)*threshold_norm['moment']
pairs=[]
for seed in (111448,112661):
 base=json.loads((RESULTS/f't1_local_residual_tail128k_seed{seed}.json').read_text())
 larger=json.loads((RESULTS/f't1_local_domain60_30k_seed{seed}.json').read_text())
 keys=('seed','samples_per_replica','replicas','proposal_means','defensive_means','defensive_fraction')
 same=all(base['importance']['diagnostics'][key]==larger['importance']['diagnostics'][key] for key in keys)
 if not same or base['diagnostics']['persistent_model_key']!=larger['diagnostics']['persistent_model_key']:raise ValueError('paired domain controls differ')
 delta=(np.array(larger['importance']['estimates']['anharmonic']['replica_estimates'])-base['importance']['estimates']['anharmonic']['replica_estimates'])*GOLDEN_RULE_FACTOR
 pairs.append(dict(seed=seed,common_draws_verified=True,rate_change_s_1=float(delta.mean()),paired_replica_standard_error_s_1=float(delta.std(ddof=1)/np.sqrt(len(delta))),base_retained=base['importance']['diagnostics']['retained_by_replica'],expanded_retained=larger['importance']['diagnostics']['retained_by_replica']))
report=dict(schema='matrix.sati.spectator_domain_audit.v1',scope='fixed finite initial wavefunction and declared Gaussian-threshold overlap model; all final HO states summed in norm bounds',base_domain=dict(max_spectator_quanta=33,energy_max_cm=edge),adopted_domain=dict(max_spectator_quanta=45,energy_max_cm=edge),expanded_domain=dict(max_spectator_quanta=60,energy_max_cm=30000),paired_runs=pairs,full_generator_norm=full_norm,thresholded_generator_norm=threshold_norm,occupation_bound_scan=rows,best_occupation_tail_bound=best,adopted_domain_occupation_tail_bound=extended_best,energy_tail_upper_bound_s_1=float(energy_bound),base_domain_combined_omitted_rate_upper_bound_s_1=float(best['rate_tail_upper_bound_s_1']+energy_bound),adopted_domain_combined_omitted_rate_upper_bound_s_1=float(extended_best['rate_tail_upper_bound_s_1']+energy_bound),reference_rate_s_1=197092.85175184527,source_state_sha256=hashlib.sha256(state_path.read_bytes()).hexdigest(),potential_model_qualified=False,active_space_qualified=False,bounds_note='Markov inequality for exp(t N_s), including actual norm of the thresholded Gaussian; energy bound uses positivity of active excitation energies and Gaussian monotonicity beyond the edge; floating-point bounds have no interval-arithmetic rounding enclosure')
output=RESULTS/'t1_local_spectator_domain_audit.json';output.write_text(json.dumps(json_safe(report),indent=2,allow_nan=False)+'\n')
print('BEST:',best['rate_tail_upper_bound_s_1'],'energy:',energy_bound,'full norm:',full_norm['moment'],'pruned norm:',threshold_norm['moment'],flush=True)
