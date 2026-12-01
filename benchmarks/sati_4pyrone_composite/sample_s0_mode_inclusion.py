#!/usr/bin/env python3
"""Paired residual sampling of a saved five-mode inclusion, Oracle only."""
import argparse,hashlib,json,resource,socket,sys,time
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
from matrix_sentinel.quantum_importance import sample_integer_occupation_paired_difference
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--mode',type=int,choices=(15,21),required=True)
p.add_argument('--seed',type=int,required=True)
p.add_argument('--samples-per-replica',type=int,default=2)
p.add_argument('--replicas',type=int,default=8)
p.add_argument('--proposal-from',type=Path)
p.add_argument('--maximum-seconds',type=float,default=7200.)
a=p.parse_args()
if socket.gethostname().split('.')[0]!='oracle':raise RuntimeError('Oracle required')
resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
output=RESULTS/f's0_add{a.mode}_E30000_residual{a.samples_per_replica*a.replicas}_seed{a.seed}.json'
if output.exists():raise FileExistsError(output)
start=time.monotonic();providers=[]
report=dict(schema='matrix.sati.s0_mode_residual_sampling.v1',status='running',execution_host=socket.gethostname(),memory_limit_bytes=128*1024**3,added_mode_1based=a.mode,full_molecular_rate_qualified=False,finite_basis_convergence_certified=False)
def save():
 report['elapsed_seconds']=time.monotonic()-start
 output.write_text(json.dumps(json_safe(report),indent=2,allow_nan=False)+'\n')
try:
 with threadpool_limits(limits=4,user_api='blas'):
  fieldpath=RESULTS/'remaining_mode_blocks'/f's0_core_plus_{a.mode:02d}.npz'
  with np.load(fieldpath,allow_pickle=False) as d:
   active=d['active_modes_1based']-1
   field=SAMVPT2Field(**{k:d[k].item() if d[k].ndim==0 else d[k] for k in d.files if k!='active_modes_1based'})
  reference=retain_anharmonic_modes(field,np.flatnonzero(active!=a.mode-1))
  initialpath=RESULTS/'t1_local_10_19_20_23_L6_grid47_ho12.npz'
  qualification=RESULTS/'t1_local_10_19_20_23_qualification_ho12.json'
  q=json.loads(qualification.read_text());sha=hashlib.sha256(initialpath.read_bytes()).hexdigest()
  if not q['local_state_numerical_controls_passed'] or not any(c['file']==initialpath.name and c['state_sha256']==sha for c in q['cases']):raise ValueError('initial-state qualification mismatch')
  with np.load(initialpath,allow_pickle=False) as d:
   initial=FiniteVibrationalStates(d['basis'],d['energies_cm'],d['eigenvectors'],d['frequencies_cm'],json.loads(str(d['diagnostics_json'])))
  initial=truncate_local_ground_state_projection(initial,8)
  s,t=map(read_gaussian_fchk,(S0_FCHK,T1_FCHK));j,k,*_=aligned_model_inputs(s,t)
  initial=embed_variational_states(initial,t.harmonic_frequencies_cm,np.array([9,18,19,22]))
  model=HarmonicVibronicModel(s.harmonic_frequencies_cm,t.harmonic_frequencies_cm,j,np.sqrt(t.harmonic_frequencies_cm)*k,26887.248070151978,np.zeros(3),np.zeros((3,27)))
  probe_path=RESULTS/f's0_add{a.mode}_E30000_conditional_probe.json';probe=json.loads(probe_path.read_text())
  if probe['initial_state_sha256']!=sha or probe['field_sha256']!=hashlib.sha256(fieldpath.read_bytes()).hexdigest():raise ValueError('frozen deterministic-support inputs differ')
  for label,f in (('reference',reference),('expanded',field)):
   h=build_sparse_quartic_hamiltonian(f,maximum_total_quanta=40,maximum_harmonic_energy_cm=30000.,maximum_states=300000,maximum_nonzeros=100000000,maximum_sparse_bytes=8*1024**3)
   saved=next(x for x in probe['models'] if x['label']==label)
   if saved['hamiltonian_sha256']!=h.fingerprint:raise ValueError('frozen deterministic-support Hamiltonian differs')
   providers.append(SparseSpectatorObservable(model,initial,h,active,[46.6/CM_PER_HARTREE,0,0],gaussian_sigma_cm=50/(2*np.sqrt(2*np.log(2))),matrix_zero_tolerance=1e-5,maximum_grid_entries=1000000000,maximum_harmonic_pairs=200000000,maximum_moment_grid_entries=1000000000,cache_gaussian_components=True,total_filter_tolerance_s_1=1.,maximum_matvec_work=1600000000000,maximum_batch_size=8,workers=4,persistent_cache_path=RESULTS/'remaining_mode_observables.sqlite'))
   print(label,'prepared',h.diagnostics['basis_size'],flush=True);save()
  spectators=providers[0].spectator_modes
  oldpath=a.proposal_from or RESULTS/'t1_sparse_add20_S0E42k_residual1024_seed853051.json'
  old=json.loads(oldpath.read_text());oldseed=old['importance']['diagnostics']['seed']
  if oldseed==a.seed:raise ValueError('proposal-training and production seeds overlap')
  if a.proposal_from:
   if old['added_mode_1based']!=a.mode:raise ValueError('candidate-specific proposal expected')
   means=old['importance']['estimates']['absolute_change']['residual_weighted_occupation_means']
   if means is None:raise ValueError('no positive pilot change weights')
   wide=old['importance']['diagnostics']['proposal_means']
  else:
   oldmodes=np.setdiff1d(np.arange(27),[18,19,21,22]);positions=[list(oldmodes).index(m) for m in spectators]
   means=np.asarray(old['importance']['estimates']['expanded']['weighted_occupation_means'])[positions]
   wide=np.asarray(old['importance']['diagnostics']['proposal_means'])[positions]
  rows=np.zeros((3,len(spectators)),int);rows[:,list(spectators).index(13)]=[0,4,8]
  vals=[[c['conditional_rate_s_1']/GOLDEN_RULE_FACTOR for c in next(x for x in probe['models'] if x['label']==label)['cases']] for label in ('reference','expanded')]
  report.update(active_modes_1based=active+1,spectator_modes_1based=spectators+1,model_keys=[v.persistent_model_key for v in providers],known_support=dict(file=probe_path.name,sha256=hashlib.sha256(probe_path.read_bytes()).hexdigest(),states=rows,frozen_before_draws=True),proposal_evidence=dict(file=oldpath.name,sha256=hashlib.sha256(oldpath.read_bytes()).hexdigest(),seed=oldseed,training_draws_used_in_estimate=False),domain=dict(max_total_quanta=45,energy_max_cm=26113.876978447453),basis_energy_cm=30000.,initial_state_sha256=sha);save()
  def callback(provider,label):
   def run(rows):
    if time.monotonic()-start>a.maximum_seconds:raise TimeoutError('declared campaign time budget reached')
    begin=time.monotonic();v=provider.anharmonic(rows)
    print(label,'rows',len(rows),'unique',provider.evaluated_spectators,'cache hits',provider.persistent_cache_hits,'seconds',time.monotonic()-begin,flush=True)
    return v
   return run
  sample=sample_integer_occupation_paired_difference(providers[0].frequencies_cm,np.zeros((len(spectators),)*2),reference_observable=callback(providers[0],'reference'),expanded_observable=callback(providers[1],'expanded'),known_states=rows,known_reference_values=np.array(vals[0]),known_expanded_values=np.array(vals[1]),proposal_means=means,defensive_means=wide,defensive_fraction=.2,max_total_quanta=45,energy_max_cm=26113.876978447453,samples_per_replica=a.samples_per_replica,replicas=a.replicas,batch_size=8,seed=a.seed)
  rates={label:dict(rate_s_1=sample['estimates'][label]['mean']*GOLDEN_RULE_FACTOR,standard_error_s_1=max(sample['estimates'][label]['standard_error'],sample['estimates'][label]['iid_standard_error'])*GOLDEN_RULE_FACTOR) for label in ('reference','expanded')}
  d=sample['difference'];difference=dict(rate_change_s_1=d['mean']*GOLDEN_RULE_FACTOR,standard_error_s_1=max(d['standard_error'],d['iid_standard_error'])*GOLDEN_RULE_FACTOR,absolute_change_ess=d['absolute_change_effective_sample_size'],maximum_absolute_change_fraction=d['maximum_absolute_change_fraction'])
  report.update(status='completed finite-domain paired residual sampling; convergence not established',rates=rates,difference=difference,importance=sample,diagnostics=[v.diagnostics for v in providers],filter_error_bound_on_exact_domain_difference_s_1=2.,new_mode_spectator_tail_qualified=False,full_molecular_rate_qualified=False);save();print(difference,flush=True)
except Exception as error:
 report.update(status='incomplete; no rate inferred',failure=f'{type(error).__name__}: {error}');save();raise
finally:
 for provider in providers:provider.close()
