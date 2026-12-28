"""Independent replay of reported retrospective threshold crossings and bounds."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import benzonitrile  # noqa: F401
from replay_verified_cascade import propagate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--all-crossings', action='store_true')
    a = parser.parse_args()
    os.nice(10)
    d = json.loads((a.directory/'report.json').read_text())
    graph = np.load(a.directory/'frozen_graph.npz')
    orders = np.load(a.directory/'orders.npz')
    e, initial, offsets = (graph[k] for k in ('energies_cm', 'initial_population', 'offsets'))
    lower, rates = graph['lower'], graph['rates']
    acquired = {int(s): (lower[offsets[s]:offsets[s+1]], rates[:, offsets[s]:offsets[s+1]])
                for s in graph['pool']}
    comparisons = 0
    names = orders.files if a.all_crossings else ('frontier', 'energy_window', 'random_00', 'random_31')
    targets = ('.1', '.05', '.02', '.01') if a.all_crossings else ('.01',)
    for name in names:
        for target in targets:
            key = str(float(target))
            k = d['first_crossings'][name][key]['columns']
            for n in (k-1, k):
                subset = {int(s): acquired[int(s)] for s in orders[name][:n]}
                replay = propagate(e, initial, subset, np.linspace(0, 3600, 361))
                q = replay['frontier'].sum(axis=1)
                assert (max(q) < float(target)) == (n == k)
                comparisons += 1
        print(f'Verified {name}', flush=True)
    full = propagate(e, initial, acquired, np.linspace(0, 3600, 361))
    f = full['frontier']
    np.testing.assert_allclose(f.sum(axis=1), d['final_q'], atol=2e-12, rtol=0)
    keep = (full['line_gaps_cm'] >= 2800)&(full['line_gaps_cm'] <= 3400)
    ch = full['line_flow'][:, keep].sum(axis=1)
    missing = np.array([sum(f[m, i]*int(e[i]//2800) for i in range(len(e))) for m in range(2)])
    np.testing.assert_allclose(missing/ch, d['missing_CH_relative_bound'], atol=2e-12, rtol=2e-12)
    assert d['L_max'] == len(e)-1
    photons = full['photon_yields'].sum(axis=1)
    bound = 2*f.sum(axis=1)*(len(e)-1)/photons
    np.testing.assert_allclose(bound, d['global_two_completion_envelope_over_resolved'], rtol=2e-12)
    result = dict(independent_first_crossing_checks=comparisons, all_reported_crossings_checked=a.all_crossings,
        first_crossing_and_preceding_prefix_verified=True, final_residuals_reproduced=True,
        CH_bound_reproduced_from_individual_lines=True, global_bound_reproduced=True,
        no_new_rates_or_electronic_jobs=True)
    (a.directory/'independent_verification.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
