#!/usr/bin/env python3
"""Summarize finite active-space calculations without upgrading their qualification."""
from pathlib import Path
import hashlib
import json
import math
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(path) for path in (ROOT/'packages').glob('*/src')]
from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR

RESULTS = Path(__file__).resolve().parent/'results'
PRODUCTION = [f'variational_expand_s0_42k_65k_grid128_seed{s}.json' for s in (61453, 91827)]
BASIS = ['variational_expand_s0_38k_4k_seed27613.json',
         'variational_expand_s0_42k_4k_seed27613.json',
         'variational_expand_s0_46k_4k_grid128_seed27613.json']
PAIRS = [
    ('variational_expand_base_8k_seed27613.json', 'variational_expand_t1_16_paired_8k_seed27613.json'),
    ('variational_expand_base_8k_seed27613.json', 'variational_expand_t1_21_paired_8k_seed27613.json'),
    ('variational_expand_t1_12_paired_8k_seed27613.json', 'variational_expand_t1_16_paired_8k_seed27613.json'),
    ('variational_expand_s0_42k_4k_seed27613.json', 'variational_expand_both_4k_grid128_seed27613.json'),
]


def load(name):
    path = RESULTS/name
    return json.loads(path.read_text()) if path.exists() else None


def paired_change(left, right):
    a, b = load(left), load(right)
    da, db = a['importance']['diagnostics'], b['importance']['diagnostics']
    same = all(da[k] == db[k] for k in ('seed', 'samples_per_replica', 'replicas',
                                       'physical_max_total_quanta', 'energy_max_cm',
                                       'proposal_means', 'defensive_means', 'retained_by_replica'))
    same = same and a['diagnostics']['spectator_modes'] == b['diagnostics']['spectator_modes']
    ha, hb = [np.array(d['importance']['estimates']['harmonic']['replica_estimates']) for d in (a, b)]
    same = same and bool(np.allclose(ha, hb, rtol=1e-10, atol=0))
    if not same:
        raise ValueError(f'common-draw conditions not verified: {left}, {right}')
    va, vb = [np.array(d['importance']['estimates']['anharmonic']['replica_estimates']) for d in (a, b)]
    difference = (vb-va)*GOLDEN_RULE_FACTOR
    return dict(reference=left, expanded=right, common_draws_verified=True,
                rate_change_s_1=float(difference.mean()),
                paired_replica_standard_error_s_1=float(difference.std(ddof=1)/np.sqrt(len(difference))),
                relative_change=b['rates']['anharmonic']['rate_s_1']/a['rates']['anharmonic']['rate_s_1']-1,
                scope='descriptive comparison within the declared finite model; no total-rate qualification')


def main():
    production = [load(n) for n in PRODUCTION]
    complete = all(d is not None and 'rates' in d for d in production)
    records = []
    for name in dict.fromkeys(PRODUCTION+BASIS+[n for pair in PAIRS for n in pair]):
        d = load(name)
        if d is None or 'rates' not in d:
            records.append(dict(file=name, status='pending or incomplete'))
            continue
        records.append(dict(file=name, active_s0=d['active_s0_modes_1based'],
                            active_t1=d['active_t1_modes_1based'],
                            rates=d['rates'], ratio=d['anharmonic_to_harmonic_ratio'],
                            total_proposals=d['importance']['diagnostics']['total_proposals'],
                            active_energy_coverage_passed=d['diagnostics']['active_energy_coverage_passed'],
                            source_sha256=d['source_sha256']))
    combined = None
    if complete:
        combined = {}
        for channel in ('anharmonic', 'harmonic'):
            a, b = [d['rates'][channel] for d in production]
            error = math.hypot(a['standard_error_s_1'], b['standard_error_s_1'])
            combined[channel] = dict(equal_weight_mean_s_1=(a['rate_s_1']+b['rate_s_1'])/2,
                combined_standard_error_s_1=error/2,
                seed_difference_in_combined_standard_errors=abs(a['rate_s_1']-b['rate_s_1'])/error,
                both_individual_precision_gates_passed=a['finite_domain_precision_passed'] and b['finite_domain_precision_passed'])
    basis = []
    for name in BASIS:
        d = load(name)
        info = d['final_solver_diagnostics']
        basis.append(dict(file=name, basis_size=info['basis_size'],
            harmonic_excitation_bound_cm=info['maximum_harmonic_energy_cm'],
            rate_s_1=d['rates']['anharmonic']['rate_s_1'],
            maximum_energy_boundary_probability=max(info['energy_boundary_probabilities']),
            maximum_residual_cm=max(info['residual_norms_cm'])))
    implementation = ['packages/matrix-trinity/src/matrix_trinity/vibronic_variational.py',
                      'packages/matrix-trinity/src/matrix_trinity/vibronic_spectator_rates.py',
                      'benchmarks/sati_4pyrone_composite/run_variational_spectator_fgr.py']
    report = dict(schema='matrix.sati.4pyrone_active_space_comparison.v1',
        status='completed finite-model comparison; molecular rate unqualified' if complete else 'production pending; completed controls retained',
        harmonic_td_reference_s_1=26795896.495597977, runs=records,
        independent_s0_expansion_production=combined,
        paired_initial_space_changes=[paired_change(*pair) for pair in PAIRS],
        s0_basis_controls=basis,
        relative_rate_change_42k_to_46k=abs(basis[2]['rate_s_1']/basis[1]['rate_s_1']-1),
        confinement_report='variational_active_expansion_confinement.json',
        selected_gaussian_controls='variational_expansion_gaussian_controls.json',
        manuscript_reference_s_1=dict(harmonic=143000000, all_1d_anharmonic=49400,
                                      only_modes_20_23_anharmonic=29300),
        limitations=['Rare-event sampling precision gates remain separate from basis convergence.',
                     'Dominant T1 partner 19 produces an unbounded local composite quartic; no global ground-state rate inferred for that space.',
                     'A controlled local state may still exist; global quartic unboundedness is not a molecular or electronic-state instability.',
                     'Active/spectator anharmonic couplings and unacquired quartic coefficients remain omitted.',
                     'Spectator domain and Gaussian weak-edge approximation require separate qualification.',
                     'Equal-weight means and errors describe sampling within finite models only; the manuscript total-rate suppression is not established.'],
        final_implementation_sha256={n: hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in implementation},
        transition_rate_converged=False)
    output = RESULTS/'variational_active_space_comparison.json'
    output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(report['status'])
    print(combined)
    print(output)


if __name__ == '__main__':
    main()
