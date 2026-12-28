#!/usr/bin/env python3
"""Replay cached TI sampling and run a bounded independent residual control."""
import argparse,hashlib,json,resource,signal,socket,sqlite3,sys,time
from pathlib import Path
import numpy as np
from scipy.special import gammaln,logsumexp
from threadpoolctl import threadpool_limits


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--campaign',type=Path,required=True);p.add_argument('--overlay',type=Path,required=True)
 p.add_argument('--td-report',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
 a=p.parse_args()
 if socket.gethostname().split('.')[0]!='oracle':raise RuntimeError('Oracle required')
 if a.output.exists():raise FileExistsError(a.output)
 resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,)*2)
 def deadline(*_):raise TimeoutError('300 second sampling verification budget')
 signal.signal(signal.SIGALRM,deadline);signal.alarm(300)
 sys.path[:0]=[str(a.overlay)]+[str(d) for d in (a.campaign/'packages').glob('*/src')]
 sys.path.insert(1,str(a.campaign/'benchmarks/sati_4pyrone_composite'))
 from scipy.sparse import load_npz
 from matrix_trinity.vibronic_sparse import SparseVibrationalHamiltonian,SparseSpectatorObservable
 from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
 from matrix_trinity.vibronic_variational import FiniteVibrationalStates,embed_variational_states
 from matrix_trinity.vibronic_spectral_cache import load_gaussian_spectrum
 from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR
 from matrix_sentinel.quantum_importance import sample_integer_occupation_importance,sample_integer_occupation_residual_importance
 from matrix_gaussian.fchk import read_gaussian_fchk
 from matrix_gf.harmonic import CM_PER_HARTREE
 from composite_frequency_fgr_proxy import S0_FCHK,T1_FCHK,RESULTS,aligned_model_inputs
 start=time.perf_counter();out=dict(completed=False,host=socket.gethostname(),memory_gib=128,
   maximum_threads=32,new_eigenpairs=0,new_electronic_points=0,stages=[])
 def save(stage):
  out['elapsed_seconds']=time.perf_counter()-start;out['stages'].append(dict(stage=stage,elapsed_seconds=out['elapsed_seconds']))
  a.output.write_text(json.dumps(out,indent=2,allow_nan=False,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item())+'\n')
  print(json.dumps(out['stages'][-1]),flush=True)
 def read(path):return json.loads(path.read_text())
 try:
  with threadpool_limits(4):
   ti=read(a.campaign/'controls/basis-rate-46000-50000.json');td=read(a.td_report)
   diag=ti['importance']['diagnostics'];key=ti['diagnostics'][1]['persistent_model_key']
   db=a.campaign/'controls/S0-E50000/observables.sqlite'
   conn=sqlite3.connect('file:'+str(db)+'?mode=ro',uri=True)
   rows=conn.execute('SELECT occupations,anharmonic,filter_error FROM sparse_spectator_values_v1 WHERE model=? ORDER BY occupations',(key,)).fetchall();conn.close()
   known_states=np.array([np.frombuffer(row[0],dtype='<i8') for row in rows]);known_values=np.array([row[1] for row in rows])
   cache={tuple(row):value for row,value in zip(known_states,known_values)}
   out['known_support']=dict(count=len(rows),exact_sum_s_1=float(known_values.sum()*GOLDEN_RULE_FACTOR),
      sum_saved_filter_error_s_1=float(sum(row[2] for row in rows)*GOLDEN_RULE_FACTOR),
      sha256=hashlib.sha256(known_states.tobytes()+known_values.tobytes()).hexdigest(),model_key=key)
   s,t=map(read_gaussian_fchk,(S0_FCHK,T1_FCHK));rotation,shift,*_=aligned_model_inputs(s,t)
   gap=read(RESULTS/'t1_local_s0_add19_E30k_1k_seed831711.json')['electronic_gap_cm-1']
   model=HarmonicVibronicModel(s.harmonic_frequencies_cm,t.harmonic_frequencies_cm,rotation,
       np.sqrt(t.harmonic_frequencies_cm)*shift,gap,np.zeros(3),np.zeros((3,27)))
   with np.load(a.campaign/'controls/T1-initial.npz') as d:
    initial=FiniteVibrationalStates(d['basis'],d['energies_cm'],d['eigenvectors'],d['frequencies_cm'],json.loads(str(d['diagnostics_json'])))
   initial=embed_variational_states(initial,t.harmonic_frequencies_cm,np.array([9,18,22]))
   path=a.campaign/'controls/S0-E50000'
   with np.load(path/'basis.npz') as d:
    h=SparseVibrationalHamiltonian(d['basis'],d['frequencies_cm'],load_npz(path/'matrix.npz'),read(path/'hamiltonian.json'))
   spectrum=load_gaussian_spectrum(path/'prepared-spectrum')
   obs=SparseSpectatorObservable(model,initial,h,np.array([19,21,22]),[46.6/CM_PER_HARTREE,0,0],
       gaussian_sigma_cm=td['identity']['gaussian_sigma_cm'],matrix_zero_tolerance=1e-5,
       maximum_harmonic_pairs=25000000,maximum_grid_entries=512000000,maximum_moment_grid_entries=8000000,
       cache_gaussian_components=True,workers=4,prepared_spectrum=spectrum)
   if obs.persistent_model_key!=key or h.fingerprint!=td['identity']['hamiltonian_sha256']:raise ArithmeticError('Physical identity differs')
   common=dict(max_total_quanta=45,energy_max_cm=50000.,batch_size=8,
       proposal_means=np.asarray(diag['proposal_means']),defensive_means=np.asarray(diag['defensive_means']),
       poisson_fraction=diag['poisson_fraction'],defensive_fraction=diag['defensive_fraction'])
   captured=[]
   def replay(states):
    values=np.array([cache[tuple(row)] for row in states]);captured.append((states.copy(),values.copy()));return values
   replayed=sample_integer_occupation_importance(obs.frequencies_cm,np.zeros((24,24)),observables={'native':replay},
       samples_per_replica=diag['samples_per_replica'],replicas=diag['replicas'],seed=diag['seed'],**common)
   e=replayed['estimates']['native'];out['replay']=dict(rate_s_1=float(e['mean']*GOLDEN_RULE_FACTOR),
       replica_se_s_1=float(e['standard_error']*GOLDEN_RULE_FACTOR),iid_se_s_1=float(e['iid_standard_error']*GOLDEN_RULE_FACTOR),
       rate_error_s_1=float(e['mean']*GOLDEN_RULE_FACTOR-ti['rates']['expanded']['rate_s_1']))
   if abs(out['replay']['rate_error_s_1'])>1e-7:raise ArithmeticError('Cached sampling replay failed')
   # Independently reconstruct full-mixture probabilities for per-draw diagnostics.
   states=np.concatenate([x for x,_ in captured]);values=np.concatenate([v for _,v in captured])
   terms=[]
   for means,weight in ((np.asarray(diag['proposal_means']),1-diag['defensive_fraction']),
                        (np.asarray(diag['defensive_means']),diag['defensive_fraction'])):
    terms.append(np.log(weight*diag['poisson_fraction'])+np.sum(states*np.log(means)-means-gammaln(states+1),axis=1))
    terms.append(np.log(weight*(1-diag['poisson_fraction']))+np.sum(-np.log1p(means)+states*(np.log(means)-np.log1p(means)),axis=1))
   weights=values*np.exp(-logsumexp(terms,axis=0))*GOLDEN_RULE_FACTOR
   if len(weights)!=diag['total_proposals']:raise ArithmeticError('Replay domain unexpectedly rejects states')
   out['replay']['independent_weight_reconstruction_error_s_1']=float(weights.mean()-out['replay']['rate_s_1'])
   def replica_diagnostics(replica_means):
    r=np.asarray(replica_means);n=len(r);loo=(r.sum()-r)/(n-1)
    rng=np.random.default_rng(225102599);bootstrap=r[rng.integers(n,size=(20000,n))].mean(axis=1)
    return dict(replica_means_s_1=r,leave_one_replica_out_range_s_1=[float(loo.min()),float(loo.max())],
      replica_bootstrap_95_interval_s_1=np.quantile(bootstrap,[.025,.975]),
      bootstrap_is_conditional_on_observed_replicas=True)
   ti_replicas=weights.reshape(diag['replicas'],diag['samples_per_replica']).mean(axis=1)
   td_values=np.array([read(a.td_report.with_suffix('')/f'replica-{i:02d}.json')['fine'][:256] for i in range(16)])
   out['saved_sampling']=dict(ti=replica_diagnostics(ti_replicas),td=replica_diagnostics(td_values.mean(axis=1)),
      ti_prefix_rates_s_1=[float(weights.reshape(8,1024)[:,:n].mean()) for n in (128,256,512,1024)],
      ti_top_1_percent_contribution=float(np.sort(weights)[-int(np.ceil(.01*len(weights))):].sum()/weights.sum()),
      td_top_1_percent_contribution=float(np.sort(td_values.ravel())[-int(np.ceil(.01*td_values.size)):].sum()/td_values.sum()),
      td_within_replica_node_bootstrap_used=False)
   save('cached replay and saved-replica diagnostics')
   # Freeze a proposal from OLD samples; fresh pilot and production seeds are independent.
   common['proposal_means']=np.maximum(ti['importance']['estimates']['expanded']['weighted_occupation_means'],.02)
   common['defensive_means']=np.maximum(diag['defensive_means'],diag['proposal_means'])
   callback_count=[0]
   def observable(states):
    callback_count[0]+=len(states)
    return obs.anharmonic(states)
   controls=dict(known_states=known_states,known_values={'native':known_values},observables={'native':observable},**common)
   begin=time.perf_counter()
   pilot=sample_integer_occupation_residual_importance(obs.frequencies_cm,np.zeros((24,24)),
      replicas=2,samples_per_replica=32,seed=225102500,**controls)
   seconds=time.perf_counter()-begin
   production_count=next((n for n in (512,256,128,64) if seconds/64*(16*n)*1.5<=220),None)
   out['pilot']=dict(seconds=seconds,proposals=64,seed=225102500,rate_s_1=float(pilot['estimates']['native']['mean']*GOLDEN_RULE_FACTOR))
   out['fixed_production_plan']=dict(replicas=16,samples_per_replica=production_count,seed=225102501,
       selection_depends_on_pilot_cost_only=True,independent_of_old_and_pilot_seeds=True,
       planned_proposals=None if production_count is None else production_count*16)
   save('cost pilot and frozen independent sampling plan')
   if production_count is None:raise TimeoutError('Even the smallest independent control exceeds the bounded cost')
   production=sample_integer_occupation_residual_importance(obs.frequencies_cm,np.zeros((24,24)),
      replicas=16,samples_per_replica=production_count,seed=225102501,**controls)
   e=production['estimates']['native'];rate=float(e['mean']*GOLDEN_RULE_FACTOR)
   se=float(max(e['standard_error'],e['iid_standard_error'])*GOLDEN_RULE_FACTOR)
   td_rate=float(td_values.mean());td_se=float(td_values.mean(axis=1).std(ddof=1)/4)
   out['independent_ti']=dict(rate_s_1=rate,conservative_se_s_1=se,
       replica_se_s_1=float(e['standard_error']*GOLDEN_RULE_FACTOR),iid_se_s_1=float(e['iid_standard_error']*GOLDEN_RULE_FACTOR),
       difference_from_saved_ti_s_1=rate-out['replay']['rate_s_1'],difference_from_td_s_1=rate-td_rate,
       standardized_difference_from_td=float((rate-td_rate)/np.hypot(se,td_se)),
       replica_diagnostics=replica_diagnostics(np.asarray(e['replica_estimates'])*GOLDEN_RULE_FACTOR),
       full_importance_report=production)
   out['new_observable_rows']=callback_count[0];out['completed']=True;save('independent residual TI sampling complete')
 except Exception as error:
  out['error']=dict(type=type(error).__name__,message=str(error));save('sampling verification stopped');raise


if __name__=='__main__':main()
