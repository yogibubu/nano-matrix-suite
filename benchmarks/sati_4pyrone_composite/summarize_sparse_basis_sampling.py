#!/usr/bin/env python3
"""Combine completed independent paired streams with identical frozen design."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in (ROOT/'packages').glob('*/src')]
from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR


def summarize(paths):
    runs = [json.loads(path.read_text()) for path in paths]
    if not runs: raise ValueError('at least one completed stream required')
    keys = ('proposal_means','defensive_means','defensive_fraction','poisson_fraction',
            'physical_max_total_quanta','physical_min_total_quanta','energy_max_cm','samples_per_replica')
    first = runs[0]
    seeds = []
    for run in runs:
        if 'difference' not in run or run.get('diagnostic_replay_only',False):
            raise ValueError('incomplete/replayed streams cannot enter production summary')
        diag = run['importance']['diagnostics']
        seed = diag['seed']
        if seed in seeds: raise ValueError('duplicate production seed')
        seeds.append(seed)
        if any(diag.get(k)!=first['importance']['diagnostics'].get(k) for k in keys):
            raise ValueError('proposal, replica size or domain differs')
        if (run['model_keys']!=first['model_keys'] or run['domain']!=first['domain']
                or run['known_support_evidence']['sha256']!=first['known_support_evidence']['sha256']
                or run['proposal_evidence']['sha256']!=first['proposal_evidence']['sha256']):
            raise ValueError('physical models, proposal evidence or frozen support differs')
    training = set(first['known_support_evidence']['training_seeds'])
    training.add(first['proposal_evidence']['pilot_seed'])
    if training.intersection(seeds): raise ValueError('training/production seeds overlap')
    counts = [r['importance']['diagnostics']['total_proposals'] for r in runs]
    total = sum(counts)
    replicas = np.concatenate([r['importance']['difference']['replica_estimates'] for r in runs])
    second = signed = absolute = largest = 0.
    known = first['importance']['difference']['known_support_change']
    for run,n in zip(runs,counts):
        d = run['importance']['difference']
        if d['known_support_change']!=known: raise ValueError('known-support change differs')
        signed += n*d['residual_change']
        estimate = run['importance']['estimates']['absolute_change']
        summed = n*estimate['residual_mean']
        ess = estimate['residual_effective_sample_size']
        second += summed*summed/ess if ess>0 else 0.
        absolute += summed
        largest = max(largest,summed*estimate['residual_maximum_weight_fraction'])
    mean = known+signed/total
    replica_error = float(replicas.std(ddof=1)/np.sqrt(len(replicas)))
    iid_error = float(np.sqrt(max(0.,second-signed*signed/total)/(total*(total-1))))
    error = max(replica_error,iid_error)
    critical = float(student_t.ppf(.975,len(replicas)-1))
    rates = {}
    for name in ('reference','expanded'):
        estimates = [r['importance']['estimates'][name] for r in runs]
        constant = estimates[0]['known_support_sum']
        if any(e['known_support_sum']!=constant for e in estimates): raise ValueError('known support sum differs')
        tail = sum(e['residual_mean']*n for e,n in zip(estimates,counts))
        squares = sum((e['residual_mean']*n)**2/e['residual_effective_sample_size']
                      if e['residual_effective_sample_size']>0 else 0. for e,n in zip(estimates,counts))
        group = np.concatenate([e['replica_estimates'] for e in estimates])
        rep_error = float(group.std(ddof=1)/np.sqrt(len(group)))
        iid = float(np.sqrt(max(0.,squares-tail*tail/total)/(total*(total-1))))
        rates[name] = dict(rate_s_1=(constant+tail/total)*GOLDEN_RULE_FACTOR,
            standard_error_s_1=max(rep_error,iid)*GOLDEN_RULE_FACTOR,
            known_support_rate_s_1=constant*GOLDEN_RULE_FACTOR)
    return dict(schema='matrix.sati.sparse_paired_stream_summary.v1',
        status='completed sampling; finite-basis and active-space convergence unqualified',
        sources=[dict(file=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths],
        production_seeds=seeds,total_proposals=total,independent_replica_count=len(replicas),
        basis_bounds_cm=first['basis_bounds_cm'],model_keys=first['model_keys'],
        domain=first['domain'],known_support_evidence=first['known_support_evidence'],
        proposal_evidence=first['proposal_evidence'],rates=rates,
        difference=dict(rate_change_s_1=mean*GOLDEN_RULE_FACTOR,
            standard_error_s_1=error*GOLDEN_RULE_FACTOR,
            replica_standard_error_s_1=replica_error*GOLDEN_RULE_FACTOR,
            iid_standard_error_s_1=iid_error*GOLDEN_RULE_FACTOR,
            descriptive_t_interval_95_s_1=[(mean-critical*error)*GOLDEN_RULE_FACTOR,(mean+critical*error)*GOLDEN_RULE_FACTOR],
            known_support_change_s_1=known*GOLDEN_RULE_FACTOR,
            residual_change_s_1=signed/total*GOLDEN_RULE_FACTOR,
            residual_absolute_change_effective_sample_size=absolute*absolute/second if second>0 else 0.,
            residual_maximum_absolute_change_fraction=largest/absolute if absolute>0 else 0.),
        polynomial_filter_error_bound_on_exact_domain_difference_s_1=max(
            r['filter_error_bound_on_exact_full_domain_difference_s_1'] for r in runs),
        uncertainty_excludes_roundoff_domain_basis_active_space_and_model_errors=True,
        descriptive_interval_is_not_a_rare_event_coverage_certificate=True,
        training_samples_counted_as_production=False,
        finite_basis_convergence_certified=False,full_molecular_rate_qualified=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reports',type=Path,nargs='+')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    report = summarize(args.reports)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report['difference']),flush=True)
    print(args.output)


if __name__=='__main__': main()
