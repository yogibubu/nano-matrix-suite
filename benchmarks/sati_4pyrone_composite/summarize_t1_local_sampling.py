#!/usr/bin/env python3
"""Combine independent frozen-proposal production streams for the local T1 model."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p) for p in (ROOT/'packages').glob('*/src')]
from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR
RESULTS=Path(__file__).resolve().parent/'results'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--label', default='32k')
    parser.add_argument('--mode', choices=('fitted','residual'), default='fitted')
    parser.add_argument('--seeds', type=int, nargs=2, default=[61453,91827])
    args=parser.parse_args()
    names=[f't1_local_{args.mode}_{args.label}_seed{s}.json' for s in args.seeds]
    runs=[json.loads((RESULTS/n).read_text()) for n in names]
    if any('rates' not in d for d in runs):
        raise ValueError('both independent streams must be complete')
    if runs[0]['diagnostics']['persistent_model_key'] != runs[1]['diagnostics']['persistent_model_key']:
        raise ValueError('production model keys differ')
    if runs[0]['importance']['diagnostics']['seed']==runs[1]['importance']['diagnostics']['seed']:
        raise ValueError('independent production seeds required')
    keys=('proposal_means','defensive_means','defensive_fraction','physical_max_total_quanta','energy_max_cm')
    if any(runs[0]['importance']['diagnostics'][k]!=runs[1]['importance']['diagnostics'][k] for k in keys):
        raise ValueError('different fixed proposals/domains cannot use this pooled replica formula')
    counts=[d['importance']['diagnostics']['total_proposals'] for d in runs]
    per_replica=[d['importance']['diagnostics']['samples_per_replica'] for d in runs]
    if len(set(per_replica))!=1:
        raise ValueError('equal replica sample counts required')
    support=[d.get('known_support_evidence') for d in runs]
    if support[0]!=support[1]:
        raise ValueError('different frozen support evidence')
    combined={}
    replica_values={}
    for channel in ('anharmonic','harmonic'):
        estimates=[d['importance']['estimates'][channel] for d in runs]
        sums=np.array([e['mean']*n for e,n in zip(estimates,counts)])
        squares=np.array([s*s/e['effective_sample_size'] if e['effective_sample_size']>0 else 0 for s,e in zip(sums,estimates)])
        total=sum(counts); summed=float(sums.sum()); ss=float(squares.sum())
        means=np.concatenate([e['replica_estimates'] for e in estimates])
        replica_values[channel]=means
        se_rep=float(means.std(ddof=1)/np.sqrt(len(means)))
        se_iid=float(np.sqrt(max(0,ss-summed*summed/total)/(total*(total-1))))
        mean=summed/total; error=max(se_rep,se_iid)
        ess=summed*summed/ss if ss>0 else 0
        maximum=max(e['maximum_weight_fraction']*s for e,s in zip(estimates,sums))/summed if summed>0 else 0
        residual_ess=None
        known_fraction=None
        if 'residual_mean' in estimates[0]:
            residual_sums=np.array([e['residual_mean']*n for e,n in zip(estimates,counts)])
            residual_squares=sum(s*s/e['residual_effective_sample_size']
                if e['residual_effective_sample_size']>0 else 0 for s,e in zip(residual_sums,estimates))
            residual_ess=float(residual_sums.sum()**2/residual_squares) if residual_squares>0 else 0
            known_fraction=1-float(residual_sums.sum()/summed)
        combined[channel]=dict(rate_s_1=mean*GOLDEN_RULE_FACTOR,standard_error_s_1=error*GOLDEN_RULE_FACTOR,
            relative_standard_error=error/mean if mean>0 else None,effective_sample_size=ess,
            maximum_weight_fraction=maximum,
            residual_effective_sample_size=residual_ess,known_fraction_of_estimate=known_fraction,
            pooled_finite_domain_precision_passed=bool(mean>0 and error/mean<=.1 and ess>=100 and maximum<=.01
                and (residual_ess is None or residual_ess>=100)),
            both_individual_precision_gates_passed=all(d['rates'][channel]['finite_domain_precision_passed'] for d in runs),
            independent_seed_difference_in_combined_errors=abs(runs[0]['rates'][channel]['rate_s_1']-runs[1]['rates'][channel]['rate_s_1'])/np.hypot(*[d['rates'][channel]['standard_error_s_1'] for d in runs]))
    av,hv=replica_values['anharmonic'],replica_values['harmonic']
    ratio=av.mean()/hv.mean()
    ratio_error=float((av-ratio*hv).std(ddof=1)/np.sqrt(len(av))/hv.mean())
    sensitivity=None
    alternate=RESULTS/'t1_local_alternate_pilot_4k_seed193591.json'
    if alternate.exists():
        other=json.loads(alternate.read_text())
        if other['diagnostics']['persistent_model_key'] != runs[0]['diagnostics']['persistent_model_key']:
            raise ValueError('alternate-proposal physical model differs')
        current=combined['anharmonic']; alternative=other['rates']['anharmonic']
        sensitivity=dict(file=alternate.name,rate_s_1=alternative['rate_s_1'],
            standard_error_s_1=alternative['standard_error_s_1'],
            difference_in_combined_errors=abs(current['rate_s_1']-alternative['rate_s_1'])/np.hypot(
                current['standard_error_s_1'],alternative['standard_error_s_1']),
            physical_model_identical=True,included_in_pooled_estimate=False,
            external_pilot=other['external_proposal_evidence'])
    report=dict(schema='matrix.sati.t1_local_sampling_comparison.v1',
        status='completed fixed-proposal finite-model comparison; molecular rate unqualified',
        streams=[dict(file=n,rates=d['rates'],cache_diagnostics={k:d['diagnostics'][k] for k in
            ('persistent_model_key','persistent_cache_hits','persistent_cache_writes','evaluated_spectators')}) for n,d in zip(names,runs)],
        total_proposals=sum(counts),combined=combined,anharmonic_to_harmonic_ratio=float(ratio),
        descriptive_paired_ratio_standard_error=ratio_error,
        harmonic_td_reference_s_1=26795896.495597977,
        suppression_relative_to_td_reference=26795896.495597977/combined['anharmonic']['rate_s_1'],
        proposal_source=runs[0]['external_proposal_evidence'],
        proposal_source_samples_counted_in_production=False,
        known_support_evidence=support[0],
        earlier_short_runs_with_the_same_seeds_are_nested=True,
        cache_replay_control='t1_local_persistent_replay_control.json',
        alternate_proposal_control=sensitivity,
        scope='S0 modes 20/22/23 and local T1 10/19/23; HO projection 12; declared finite spectator domain and Gaussian edge threshold',
        remaining_qualification=['independent proposal sensitivity','spectator domain extension',
          'larger initial/final active spaces','omitted active/spectator anharmonic couplings and incomplete local QFF',
          'Gaussian weak-edge approximation beyond selected controls','physical accuracy and local-state interpretation'],
        transition_rate_converged=False,
        implementation_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (ROOT/'packages/matrix-trinity/src/matrix_trinity/vibronic_spectator_rates.py',Path(__file__).resolve())})
    prefix='sampling' if args.mode=='fitted' else 'residual'
    output=RESULTS/f't1_local_{prefix}_{args.label}_comparison.json'
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(combined,indent=2));print(output)


if __name__=='__main__':
    main()
