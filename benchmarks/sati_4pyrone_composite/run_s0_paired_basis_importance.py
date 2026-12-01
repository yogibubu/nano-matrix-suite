#!/usr/bin/env python3
"""Measure a signed S0 basis change with a frozen absolute-difference proposal."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from composite_frequency_fgr_proxy import S0_FCHK,T1_FCHK,RESULTS,aligned_model_inputs
from run_wang_landau_fgr import json_safe
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
from matrix_trinity.vibronic_variational import FiniteVibrationalStates,embed_variational_states
from matrix_trinity.vibronic_spectator_rates import VariationalSpectatorObservable
from matrix_sentinel.quantum_importance import sample_integer_occupation_paired_difference
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seed',type=int,default=831711);p.add_argument('--samples-per-replica',type=int,default=128);p.add_argument('--proposal-from',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--reference-state',type=Path);p.add_argument('--expanded-state',type=Path);p.add_argument('--transfer-proposal',action='store_true');args=p.parse_args()
if args.output.exists():raise RuntimeError('do not overwrite paired sampling evidence')
reports=[json.loads((RESULTS/f't1_local_s0_add19_E{e}k_1k_seed831711.json').read_text()) for e in (30,34)]
s,t=map(read_gaussian_fchk,(S0_FCHK,T1_FCHK));j,k,*_=aligned_model_inputs(s,t)
model=HarmonicVibronicModel(s.harmonic_frequencies_cm,t.harmonic_frequencies_cm,j,np.sqrt(t.harmonic_frequencies_cm)*k,reports[0]['electronic_gap_cm-1'],np.zeros(3),np.zeros((3,27)))
def state(path):
 with np.load(path,allow_pickle=False) as d:
  return FiniteVibrationalStates(d['basis'],d['energies_cm'],d['eigenvectors'],d['frequencies_cm'],json.loads(str(d['diagnostics_json'])))
initial=embed_variational_states(state(RESULTS/'t1_local_10_19_23_L6_grid47_ho12.npz'),t.harmonic_frequencies_cm,np.array([9,18,22]))
providers=[]
state_paths=[args.reference_state or RESULTS/'s0_active19_20_22_23_E30k_levels6000.npz',args.expanded_state or RESULTS/'s0_active19_20_22_23_E34k_levels6000.npz']
with np.load(RESULTS/'s0_active19_20_22_23_E30k_levels6000.npz',allow_pickle=False) as d:
 expected_field_sha256=str(d['field_sha256'])
state_controls=[]
for path,report,override in zip(state_paths,reports,(args.reference_state,args.expanded_state)):
 with np.load(path,allow_pickle=False) as d:
  if str(d['field_sha256'])!=expected_field_sha256:raise ValueError('final active field differs from the reference')
 local=state(path)
 if local.diagnostics['maximum_total_quanta']!=40 or len(local.energies_cm)!=6000:raise ValueError('only the HO energy bound may change in this comparison')
 state_controls.append(dict(file=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),basis_size=len(local.basis),levels=len(local.energies_cm),energy_cutoff_cm=local.diagnostics['maximum_harmonic_energy_cm']))
 final=embed_variational_states(local,s.harmonic_frequencies_cm,np.array([18,19,21,22]))
 provider=VariationalSpectatorObservable(model,final,initial,[46.6/CM_PER_HARTREE,0,0],gaussian_sigma_cm=50/(2*np.sqrt(2*np.log(2))),matrix_zero_tolerance=1e-5,maximum_harmonic_pairs=15000000,maximum_grid_entries=512000000,cache_gaussian_components=True,persistent_cache_path=RESULTS/'t1_local_observables.sqlite')
 if not provider.diagnostics['active_energy_coverage_passed']:raise ValueError('retained final eigenlevels do not cover the vibronic energy window')
 if np.max(local.diagnostics['residual_norms_cm'])>1e-6:raise ValueError('final eigenpair residual exceeds 1e-6 cm-1')
 if override is None and provider.persistent_model_key!=report['diagnostics']['persistent_model_key']:raise ValueError('basis model fingerprint mismatch')
 providers.append(provider)
z=reports[0]['importance']['diagnostics'];means=z['proposal_means'];wide=z['defensive_means'];evidence=None
if args.proposal_from is not None:
 pilot=json.loads(args.proposal_from.read_text())
 if pilot['importance']['diagnostics']['seed']==args.seed:raise ValueError('pilot and production seeds must differ')
 if pilot['model_keys']!=[provider.persistent_model_key for provider in providers] and not args.transfer_proposal:raise ValueError('pilot model mismatch; explicit --transfer-proposal required')
 means=pilot['importance']['estimates']['absolute_change']['weighted_occupation_means'];wide=pilot['importance']['diagnostics']['proposal_means']
 evidence=dict(file=str(args.proposal_from),sha256=hashlib.sha256(args.proposal_from.read_bytes()).hexdigest(),pilot_absolute_change_ess=pilot['importance']['estimates']['absolute_change']['effective_sample_size'],pilot_samples_counted_in_production=False,source_model_keys=pilot['model_keys'],proposal_transfer_authorized=args.transfer_proposal)
print('Paired basis difference start',args.seed,flush=True)
sample=sample_integer_occupation_paired_difference(providers[0].frequencies_cm,np.zeros((len(providers[0].frequencies_cm),)*2),reference_observable=providers[0].anharmonic,expanded_observable=providers[1].anharmonic,proposal_means=means,defensive_means=wide,defensive_fraction=.2,max_total_quanta=45,energy_max_cm=z['energy_max_cm'],samples_per_replica=args.samples_per_replica,replicas=8,batch_size=32,seed=args.seed)
d=sample['difference'];error=max(d['standard_error'],d['iid_standard_error'])
difference=dict(rate_change_s_1=d['mean']*GOLDEN_RULE_FACTOR,standard_error_s_1=error*GOLDEN_RULE_FACTOR,absolute_change_ess=d['absolute_change_effective_sample_size'],maximum_absolute_change_fraction=d['maximum_absolute_change_fraction'])
replay=None
if args.seed==831711 and args.proposal_from is None and args.samples_per_replica==128 and args.reference_state is None and args.expanded_state is None:
 replay={name:float(np.max(abs(np.array(sample['estimates'][channel]['replica_estimates'])-report['importance']['estimates']['anharmonic']['replica_estimates']))*GOLDEN_RULE_FACTOR) for name,channel,report in zip(('reference','expanded'),('reference','expanded'),reports)}
 if max(replay.values())>1e-5:raise ValueError('cached common-draw replay differs from complete references')
report=dict(schema='matrix.sati.s0_paired_basis_importance.v1',difference=difference,importance=sample,model_keys=[p.persistent_model_key for p in providers],diagnostics=[p.diagnostics for p in providers],proposal_evidence=evidence,replay_maximum_replica_error_s_1=replay,domain=dict(max_spectator_quanta=45,energy_max_cm=z['energy_max_cm']),physical_potential_changed=False,state_controls=state_controls,scope='same four-mode S0 field; paired signed HO-basis effect only')
args.output.write_text(json.dumps(json_safe(report),indent=2,allow_nan=False)+'\n')
for provider in providers:provider.close()
print(json.dumps(difference,indent=2),flush=True);print(args.output,flush=True)
