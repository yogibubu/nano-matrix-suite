#!/usr/bin/env python3
"""Collect domain bounds and independently labelled active-space controls."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
from scipy.stats import t as student_t
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR
RESULTS=Path(__file__).resolve().parent/'results'
def load(name):
 path=RESULTS/name
 if not path.exists(): return None
 data=json.loads(path.read_text())
 return data if 'rates' in data else None

def paired(left,right):
 a,b=load(left),load(right)
 if a is None or b is None:return dict(reference=left,expanded=right,status='pending or incomplete')
 ad,bd=[d['importance']['diagnostics'] for d in (a,b)]
 keys=('seed','samples_per_replica','replicas','physical_max_total_quanta','energy_max_cm','proposal_means','defensive_means','defensive_fraction','retained_by_replica')
 if (any(ad[k]!=bd[k] for k in keys) or ad.get('physical_min_total_quanta',0)!=bd.get('physical_min_total_quanta',0)
   or a['diagnostics']['spectator_modes']!=b['diagnostics']['spectator_modes'] or a['source_sha256']!=b['source_sha256']
   or a.get('known_support_evidence')!=b.get('known_support_evidence')):raise ValueError('paired controls mismatch')
 ha,hb=[np.array(d['importance']['estimates']['harmonic']['replica_estimates']) for d in (a,b)]
 if not np.allclose(ha,hb,rtol=1e-10,atol=0):raise ValueError('paired harmonic references differ')
 va,vb=[np.array(d['importance']['estimates']['anharmonic']['replica_estimates'])*GOLDEN_RULE_FACTOR for d in (a,b)]
 delta=vb-va; relative=delta.mean()/va.mean()
 return dict(reference=left,expanded=right,status='complete',common_draws_verified=True,rate_change_s_1=float(delta.mean()),paired_replica_standard_error_s_1=float(delta.std(ddof=1)/np.sqrt(len(delta))),relative_change=float(relative),relative_change_paired_standard_error=float((delta-relative*va).std(ddof=1)/np.sqrt(len(delta))/va.mean()),reference_rate_s_1=float(va.mean()),expanded_rate_s_1=float(vb.mean()),delta_replica_rates_s_1=delta.tolist(),reference_replica_rates_s_1=va.tolist(),active_energy_coverage_passed=b['diagnostics']['active_energy_coverage_passed'],scope='paired finite-model sensitivity; errors do not include unvisited rare-event, domain or physical-model uncertainty')

pairs=[paired(f't1_local_base_full_8k_seed{s}.json',f't1_local_add20_ho8_8k_seed{s}.json') for s in (111448,112661)]
combined=None
if all(p['status']=='complete' for p in pairs):
 delta=np.concatenate([p['delta_replica_rates_s_1'] for p in pairs]); base=np.concatenate([p['reference_replica_rates_s_1'] for p in pairs]); r=float(delta.mean()/base.mean())
 relative_error=float((delta-r*base).std(ddof=1)/np.sqrt(len(delta))/base.mean()); critical=float(student_t.ppf(.975,len(delta)-1))
 interval=[r-critical*relative_error,r+critical*relative_error]
 resolved=bool(interval[1]<-.01 or interval[0]>.01)
 combined=dict(rate_change_s_1=float(delta.mean()),paired_replica_standard_error_s_1=float(delta.std(ddof=1)/np.sqrt(len(delta))),relative_change=r,relative_change_paired_standard_error=relative_error,descriptive_relative_change_t_interval_95=interval,independent_seeds=[111448,112661],total_paired_proposals=16384,tested_extension_resolved_beyond_one_percent=resolved,old_three_mode_space_converged_at_one_percent=False if resolved else None)
projection=paired('t1_local_add20_ho8_8k_seed111448.json','t1_local_add20_ho10_8k_seed111448.json')
basis=paired('t1_local_s0_add19_E30k_1k_seed831711.json','t1_local_s0_add19_E34k_1k_seed831711.json')
final_space=paired('t1_local_s0_marginal_reference_1k_seed831711.json','t1_local_s0_add19_E34k_1k_seed831711.json')
joint_space=paired('t1_local_s0_add19_E34k_1k_seed831711.json','t1_local_s0_add19_t1_add20_E34k_1k_seed831711.json')
signed_files=[RESULTS/f's0_basis_abschange_2k_seed{s}.json' for s in (831733,831737)]
signed_basis=None
if all(path.exists() for path in signed_files):
 runs=[json.loads(path.read_text()) for path in signed_files]
 keys=('proposal_means','defensive_means','defensive_fraction','physical_max_total_quanta','energy_max_cm','samples_per_replica','replicas')
 if (runs[0]['model_keys']!=runs[1]['model_keys'] or runs[0]['proposal_evidence']!=runs[1]['proposal_evidence']
     or any(runs[0]['importance']['diagnostics'][k]!=runs[1]['importance']['diagnostics'][k] for k in keys)
     or runs[0]['importance']['diagnostics']['seed']==runs[1]['importance']['diagnostics']['seed']):raise ValueError('independent signed-control stream mismatch')
 counts=[d['importance']['diagnostics']['total_proposals'] for d in runs];total=sum(counts)
 sums=[d['importance']['difference']['mean']*n for d,n in zip(runs,counts)]
 absolute=[d['importance']['estimates']['absolute_change'] for d in runs]
 abs_sums=[e['mean']*n for e,n in zip(absolute,counts)]
 second=sum(s*s/e['effective_sample_size'] if e['effective_sample_size']>0 else 0 for s,e in zip(abs_sums,absolute))
 replicas=np.concatenate([d['importance']['difference']['replica_estimates'] for d in runs])
 mean=sum(sums)/total
 error=max(float(replicas.std(ddof=1)/np.sqrt(len(replicas))),float(np.sqrt(max(0,second-sum(sums)**2/total)/(total*(total-1)))))
 critical=float(student_t.ppf(.975,len(replicas)-1))
 signed_basis=dict(files=[p.name for p in signed_files],total_proposals=total,rate_change_s_1=mean*GOLDEN_RULE_FACTOR,standard_error_s_1=error*GOLDEN_RULE_FACTOR,descriptive_t_interval_95_s_1=[(mean-critical*error)*GOLDEN_RULE_FACTOR,(mean+critical*error)*GOLDEN_RULE_FACTOR],absolute_change_effective_sample_size=sum(abs_sums)**2/second if second>0 else 0,maximum_absolute_change_fraction=max(e['maximum_weight_fraction']*s for e,s in zip(absolute,abs_sums))/sum(abs_sums) if sum(abs_sums)>0 else 0,pilot_counted_in_production=False,proposal_evidence=runs[0]['proposal_evidence'])
s0=[]
for e in (30,34):
 name=f't1_local_s0_add19_E{e}k_1k_seed831711.json'; d=load(name)
 s0.append(dict(file=name,status='pending or incomplete') if d is None else dict(file=name,status='complete',rates=d['rates'],basis_size=d['final_solver_diagnostics']['basis_size'],active_energy_coverage_passed=d['diagnostics']['active_energy_coverage_passed'],largest_energy_boundary_probability=max(d['final_solver_diagnostics']['energy_boundary_probabilities']),active_s0_modes_1based=d['active_s0_modes_1based'],active_t1_modes_1based=d['active_t1_modes_1based'],same_draw_comparison_to_three_mode_s0=False))
domain=json.loads((RESULTS/'t1_local_spectator_domain_audit.json').read_text())
files=['packages/matrix-trinity/src/matrix_trinity/vibronic_variational.py','packages/matrix-trinity/src/matrix_trinity/vibronic_local_states.py','packages/matrix-trinity/src/matrix_trinity/vibronic_spectator_rates.py','packages/matrix-sentinel/src/matrix_sentinel/quantum_importance.py']
report=dict(schema='matrix.sati.domain_active_verification.v1',domain_report='t1_local_spectator_domain_audit.json',adopted_spectator_quanta=45,omitted_rate_bound_s_1=domain['adopted_domain_combined_omitted_rate_upper_bound_s_1'],domain_qualified_for_declared_initial_state_and_overlap=True,initial_extension=dict(from_modes=[10,19,23],to_modes=[10,19,20,23],qualification='t1_local_10_19_20_23_qualification_ho12.json',paired_runs=pairs,combined=combined,projection_control=projection),final_extension=dict(from_modes=[20,22,23],to_modes=[19,20,22,23],calculations=s0,basis_control=basis,targeted_signed_basis_control=signed_basis,paired_space_change=final_space),joint_extension_initial_change=joint_space,all_active_spaces_converged=False,full_molecular_rate_qualified=False,implementation_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in files})
output=RESULTS/'t1_local_domain_active_verification.json';output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print('T1 combined:',combined); print('projection:',projection);print('S0 basis:',basis);print(output)
