#!/usr/bin/env python3
"""Sum S0 19 harmonically in the reference to match the larger active-space axes."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from composite_frequency_fgr_proxy import S0_FCHK,T1_FCHK,B3_S0_FCHK,RESULTS,aligned_model_inputs
from run_variational_overlaps import projected_field
from run_wang_landau_fgr import json_safe
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
from matrix_trinity.vibronic_variational import FiniteVibrationalStates,embed_variational_states,solve_quartic_variational
from matrix_trinity.vibronic_spectator_rates import VariationalSpectatorObservable,MarginalSpectatorObservable
from matrix_sentinel.quantum_importance import sample_integer_occupation_importance
from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR
reference=json.loads((RESULTS/'t1_local_domain45_seed111448.json').read_text())
outer=json.loads((RESULTS/'t1_local_s0_add19_E30k_1k_seed831711.json').read_text())
s,t,b=map(read_gaussian_fchk,(S0_FCHK,T1_FCHK,B3_S0_FCHK));j,k,*_=aligned_model_inputs(s,t)
model=HarmonicVibronicModel(s.harmonic_frequencies_cm,t.harmonic_frequencies_cm,j,np.sqrt(t.harmonic_frequencies_cm)*k,reference['electronic_gap_cm-1'],np.zeros(3),np.zeros((3,27)))
f0,_=projected_field(b,s,B3_S0_FCHK.parent/'4pyrone_S0_B3LYP_631plusGd_opt_vpt2.log',np.array([19,21,22]))
final=embed_variational_states(solve_quartic_variational(f0,maximum_total_quanta=40,maximum_harmonic_energy_cm=42000,level_count=1000,maximum_dense_bytes=1536*1024**2),s.harmonic_frequencies_cm,np.array([19,21,22]))
with np.load(RESULTS/'t1_local_10_19_23_L6_grid47_ho12.npz',allow_pickle=False) as d:
 local=FiniteVibrationalStates(d['basis'],d['energies_cm'],d['eigenvectors'],d['frequencies_cm'],json.loads(str(d['diagnostics_json'])))
initial=embed_variational_states(local,t.harmonic_frequencies_cm,np.array([9,18,22]))
provider=VariationalSpectatorObservable(model,final,initial,[46.6/CM_PER_HARTREE,0,0],gaussian_sigma_cm=50/(2*np.sqrt(2*np.log(2))),matrix_zero_tolerance=1e-5,maximum_grid_entries=512000000,maximum_harmonic_pairs=2000000,cache_gaussian_components=True,persistent_cache_path=RESULTS/'t1_local_observables.sqlite')
if provider.persistent_model_key!=reference['diagnostics']['persistent_model_key']:raise ValueError('reference model fingerprint changed')
z=outer['importance']['diagnostics']
marginal=MarginalSpectatorObservable(provider,np.array([18]),max_spectator_quanta=45,energy_max_cm=z['energy_max_cm'])
if marginal.spectator_modes.tolist()!=outer['diagnostics']['spectator_modes']:raise ValueError('common outer axes differ')
# Small explicit domain-sum control on actual molecular observables.
small=MarginalSpectatorObservable(provider,np.array([18]),max_spectator_quanta=2,energy_max_cm=1.5*s.harmonic_frequencies_cm[18])
zero=np.zeros((1,len(small.spectator_modes)),int)
manual=[]
for occupation in (0,1):
 state=np.zeros(len(provider.spectator_modes),int);state[list(provider.spectator_modes).index(18)]=occupation
 manual.append(provider._evaluate(state))
computed=np.array([small.anharmonic(zero)[0],small.harmonic(zero)[0]])
control=dict(inner_modes_1based=[19],maximum_total_quanta=2,energy_edge_cm=small.edge,enumerated_occupations=[0,1],maximum_absolute_error=float(np.max(abs(computed-np.sum(manual,axis=0)))))
print('Marginal reference: exact S0 19 inner sum, 1024 outer draws',flush=True)
sample=sample_integer_occupation_importance(marginal.frequencies_cm,np.zeros((len(marginal.frequencies_cm),)*2),proposal_means=z['proposal_means'],defensive_means=z['defensive_means'],defensive_fraction=z['defensive_fraction'],observables={'anharmonic':marginal.anharmonic,'harmonic':marginal.harmonic},max_total_quanta=45,energy_max_cm=z['energy_max_cm'],samples_per_replica=128,replicas=8,batch_size=32,seed=831711)
rates={}
for channel,e in sample['estimates'].items():
 error=max(e['standard_error'],e['iid_standard_error'])
 rates[channel]=dict(rate_s_1=e['mean']*GOLDEN_RULE_FACTOR,standard_error_s_1=error*GOLDEN_RULE_FACTOR,relative_standard_error=error/e['mean'] if e['mean']>0 else None,effective_sample_size=e['effective_sample_size'],maximum_weight_fraction=e['maximum_weight_fraction'])
report=dict(status='completed exact inner-sum reference; finite-model comparison only',rates=rates,importance=sample,diagnostics={**provider.diagnostics,'spectator_modes':marginal.spectator_modes},marginalization=marginal.diagnostics,inner_domain_control=control,source_sha256=reference['source_sha256'],known_support_evidence=None,active_s0_modes_1based=[20,22,23],active_t1_modes_1based=[10,19,23],inner_sum_modes_1based=[19],scope='outer occupations match four-mode S0 runs; reference inner sum retains the original N_total<=45 and spectator energy domain')
path=RESULTS/'t1_local_s0_marginal_reference_1k_seed831711.json';path.write_text(json.dumps(json_safe(report),indent=2,allow_nan=False)+'\n')
provider.close();print(json.dumps(rates,indent=2),flush=True);print(path,flush=True)
