"""Resume emission jumps using acquired rates; never infer missing columns.

The independent acyclic probability propagation checks the stochastic restart.
This validates reuse of probabilities, not a native effective-dipole action.
"""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in (ROOT/'packages').glob('*/src')]
from matrix_trinity.quantum_dynamics import SecularRadiativeDynamics


def exact_prefix(energies, columns, population, edges):
    visits = population.copy()
    spectrum = np.zeros(len(edges)-1)
    observables = np.zeros(6)
    unknown = 0.
    for source in np.argsort(energies)[::-1]:
        weight = visits[source]
        if not weight:
            continue
        if source not in columns:
            unknown += weight
            observables[3] += weight*energies[source]
            continue
        targets, rates = columns[source]
        total = rates.sum()
        if not total:
            observables[3] += weight*energies[source]
            continue
        probabilities = weight*rates/total
        visits[targets] += probabilities
        gaps = energies[source]-energies[targets]
        spectrum += np.histogram(gaps, bins=edges, weights=probabilities)[0]
        observables[0] += weight/total
        observables[1] += weight
        observables[2] += probabilities@gaps
        observables[4] += probabilities[(gaps < edges[0]) | (gaps > edges[-1])].sum()
    observables[5] = population@energies-observables[2]-observables[3]
    return spectrum, observables, unknown


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--trajectories', type=int, default=20000)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    folder = args.checkpoint
    raw = json.loads((folder/'polyads.json').read_text())
    energies = np.asarray(raw['result']['energies_cm'], float)
    with np.load(folder/'cascade_converged.npz', allow_pickle=False) as saved:
        np.testing.assert_array_equal(energies, saved['energies_cm'])
        population = saved['initial_population'].copy()
    columns = [{}, {}]
    for path in sorted(folder.glob('source_*.npz')):
        with np.load(path, allow_pickle=False) as saved:
            source, lower, rates = int(saved['source']), saved['lower'], saved['rates']
        np.testing.assert_array_equal(np.sort(lower), np.flatnonzero(energies < energies[source]))
        if rates.shape != (2, len(lower)):
            raise ValueError('M+E and M complete columns required')
        for model in range(2):
            columns[model][source] = lower.copy(), rates[model].copy()
    # A lowest-energy state has no physically allowed downward endpoint.
    for ground in np.flatnonzero(energies == energies.min()):
        for model in range(2):
            columns[model][int(ground)] = np.array([], int), np.array([], float)
    edges = np.arange(0., 3700., 100.)
    report = dict(states=len(energies), acquired_sources=len(columns[0])-1,
                  trajectories=args.trajectories, new_moments_acquired=0,
                  native_resonant_dipole_action_qualified=False,
                  scope='event-driven restart on saved probabilities; unknown-source paths explicitly stopped',
                  models=[])
    start = perf_counter()
    for model, name in enumerate(('M+E', 'M')):
        engine = SecularRadiativeDynamics.from_rate_columns(energies, columns[model], coordinate_id='saved-gvpt2-reference')
        expected, observables, unknown = exact_prefix(energies, columns[model], population, edges)
        sampled = engine.sample(population, trajectories=args.trajectories, frequency_edges_cm=edges,
                                seed=20261024, workers=args.workers)
        # Fixed broad bounds provide a regression guard, not fitted uncertainties.
        assert np.all(abs(sampled['photon_yield_per_bin']-expected)
                      <= 7*sampled['photon_yield_standard_error']+7/args.trajectories)
        assert abs(sampled['unresolved_first_hit_probability']-unknown) <= 7*np.sqrt(max(unknown, 1/args.trajectories)/args.trajectories)
        np.testing.assert_allclose(sampled['mean_observables'][5], 0., atol=1e-9)
        np.savez_compressed(folder/f'jump_restart_{model}.npz',
            expected_spectrum=expected, expected_observables=observables, **sampled)
        report['models'].append(dict(model=name,
            exact_unresolved_first_hit_probability=unknown,
            sampled_unresolved_first_hit_probability=sampled['unresolved_first_hit_probability'],
            exact_prefix_observables=observables.tolist(), sampled_observables=sampled['mean_observables'].tolist(),
            observable_standard_errors=sampled['observable_standard_errors'].tolist(),
            photon_spectrum_l1_relative=float(abs(sampled['photon_yield_per_bin']-expected).sum()/expected.sum()),
            dipole_vector_actions=sampled['diagnostics']['dipole_vector_actions']))
        print(name, report['models'][-1], flush=True)
    report['seconds'] = perf_counter()-start
    (folder/'jump_restart_report.json').write_text(json.dumps(report, indent=2)+'\n')
    print('seconds', report['seconds'], flush=True)


if __name__ == '__main__':
    main()
