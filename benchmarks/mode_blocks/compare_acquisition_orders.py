"""Retrospective aromatic acquisition baselines and finite-reference bounds.

Read only verified rate columns. Never infer unacquired rates or restart cooling
production. Orders are compared within the same acquisition-conditioned pool.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit
from threadpoolctl import threadpool_limits
import benzonitrile  # noqa: F401
from replay_verified_cascade import propagate


@njit(cache=True)
def prefix_frontier(energies, initial, order, offsets, lower, rates, active):
    visits = np.empty((2, len(energies)))
    visits[0] = initial
    visits[1] = initial
    frontier = np.zeros_like(visits)
    photons = np.zeros(2)
    ch = np.zeros(2)
    for source in order:
        if energies[source] <= 1e-9:
            continue
        if not active[source]:
            frontier[:, source] = visits[:, source]
            continue
        lo, hi = offsets[source], offsets[source+1]
        for m in range(2):
            total = 0.
            for k in range(lo, hi):
                total += rates[m, k]
            if total <= 0:
                continue
            for k in range(lo, hi):
                flow = visits[m, source]*rates[m, k]/total
                visits[m, lower[k]] += flow
                photons[m] += flow
                gap = energies[source]-energies[lower[k]]
                if 2800 <= gap <= 3400:
                    ch[m] += flow
    return frontier, photons, ch


def load(args):
    with np.load(args.reference) as z:
        energies = z['energies_cm'].copy()
    with np.load(args.initial) as z:
        initial = z['initial_population'].copy()
        if 'energies_cm' in z:
            np.testing.assert_allclose(energies, z['energies_cm'], atol=1e-9, rtol=0)
    acquired, inputs = {}, [args.reference, args.initial]
    if args.packed:
        with np.load(args.packed) as z:
            for s, lo, hi in zip(z['sources'], z['source_offsets'][:-1], z['source_offsets'][1:]):
                acquired[int(s)] = (z['lower'][lo:hi].copy(), z['rates_s_inverse'][:, lo:hi].copy())
        inputs.append(args.packed)
    for path in sorted(args.columns.glob('source_*.npz'))+sorted(args.columns.glob('source_*/resolved_source.npz')):
        if '.pending' in path.name:
            continue
        with np.load(path) as z:
            s = int(z['source'])
            assert s not in acquired
            acquired[s] = (z['lower'].copy(), z['rates'].copy())
        inputs.append(path)
    lower, rates, offsets = [], [], [0]
    for s in range(len(energies)):
        if s in acquired:
            lo, a = acquired[s]
            np.testing.assert_array_equal(np.sort(lo), np.flatnonzero(energies < energies[s]))
            assert np.all(a >= 0) and np.all(np.isfinite(a))
            lower.extend(lo)
            rates.append(a)
        offsets.append(len(lower))
    return energies, initial, acquired, np.array(offsets), np.array(lower, int), np.concatenate(rates, axis=1), inputs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('reference', 'initial', 'columns', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--packed', type=Path)
    p.add_argument('--random-replicas', type=int, default=32)
    a = p.parse_args()
    os.nice(10)
    a.output.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    e, initial, acquired, offsets, lower, rates, inputs = load(a)
    pool = np.array(sorted(acquired), int)
    np.savez_compressed(a.output/'frozen_graph.npz', energies_cm=e, initial_population=initial,
                        offsets=offsets, lower=lower, rates=rates, pool=pool)
    energy_order = np.argsort(e)[::-1].copy()
    seed = sorted((int(s) for s in pool if initial[s] > 0), key=lambda s: (-initial[s], s))
    seed_set = set(seed)
    rest = np.array([s for s in pool if int(s) not in seed_set], int)
    mean_energy = float(initial@e)
    frontier_args = (e, initial, energy_order, offsets, lower, rates)
    def evaluate(selected):
        mask = np.zeros(len(e), bool)
        mask[np.asarray(selected, int)] = True
        return prefix_frontier(*frontier_args, mask)
    final_f, final_n, final_ch = evaluate(pool)
    # Independently replay the same full-pool reference with the production code.
    replay = propagate(e, initial, acquired, np.linspace(0, 3600, 361))
    np.testing.assert_allclose(final_f, replay['frontier'], atol=2e-12, rtol=2e-12)
    checkpoints = sorted(set([0, len(seed), len(pool), *range(len(seed), len(pool), 20)]))
    thresholds = (.1, .05, .02, .01)
    curves, crossings, orders = {}, {}, {}
    entries = np.diff(offsets)
    def record(name, ordered):
        ordered = np.array(ordered, int)
        assert len(np.unique(ordered)) == len(pool) and set(ordered) == set(pool)
        orders[name] = ordered
        cache = {}
        def query(k):
            if k not in cache:
                f, _, _ = evaluate(ordered[:k])
                cache[k] = f.sum(axis=1)
            return cache[k]
        curves[name] = [dict(columns=k, downward_entries=int(entries[ordered[:k]].sum()),
                             q=query(k).tolist()) for k in checkpoints]
        crossings[name] = {}
        for target in thresholds:
            lo, hi = 0, len(pool)
            if max(query(hi)) >= target:
                crossings[name][str(target)] = None
                continue
            while lo < hi:
                mid = (lo+hi)//2
                if max(query(mid)) < target:
                    hi = mid
                else:
                    lo = mid+1
            crossings[name][str(target)] = dict(columns=lo,
                downward_entries=int(entries[ordered[:lo]].sum()), q=query(lo).tolist())
    # All policies first acquire exactly the same available prepared sources.
    guided = list(seed)
    active = np.zeros(len(e), bool)
    active[seed] = True
    for _ in range(len(rest)):
        f, _, _ = prefix_frontier(*frontier_args, active)
        m = int(np.argmax(f.sum(axis=1)))
        candidates = [int(s) for s in rest if not active[s]]
        s = max(candidates, key=lambda s: (float(f[m, s]), -s))
        guided.append(s)
        active[s] = True
    record('frontier', guided)
    # Nested symmetric windows around the ground and mean preparation energy.
    window = sorted(map(int, rest), key=lambda s: (min(e[s], abs(e[s]-mean_energy)), s))
    record('energy_window', [*seed, *window])
    for replica in range(a.random_replicas):
        rng = np.random.default_rng(20261026+replica)
        record(f'random_{replica:02d}', [*seed, *rng.permutation(rest).tolist()])
    # Check arbitrary prefix frontiers against independent production propagation.
    for k in sorted(set([0, len(seed), len(pool)//2, len(pool)])):
        selected = orders['frontier'][:k]
        ref = propagate(e, initial, {int(s): acquired[int(s)] for s in selected}, np.linspace(0, 3600, 361))
        np.testing.assert_allclose(evaluate(selected)[0], ref['frontier'], atol=2e-12, rtol=2e-12)
    nbar = final_n
    max_path = len(e)-1
    # N-1 is a universal bound for any strictly downward finite-state completion.
    weighted_path = final_f@np.searchsorted(np.sort(e), e, side='left')
    rank_envelope = 2*weighted_path/nbar
    global_envelope = 2*final_f.sum(axis=1)*max_path/nbar
    missing_ch = final_f@np.floor(e/2800.)
    random_crossings = [crossings[f'random_{i:02d}']['0.01']['columns']
                        for i in range(a.random_replicas)]
    hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs}
    result = dict(states=len(e), pool_columns=len(pool), pool_downward_entries=int(entries.sum()),
        all_catalog_columns=len(e), all_catalog_downward_entries=int(np.searchsorted(np.sort(e), e).sum()),
        seed_columns=len(seed), missing_prepared_probability=float(initial[[s for s in range(len(e)) if s not in acquired]].sum()),
        mean_preparation_energy_cm=mean_energy, final_q=final_f.sum(axis=1).tolist(),
        final_resolved_photons=nbar.tolist(), final_resolved_CH_photons=final_ch.tolist(),
        L_max=max_path, global_two_completion_envelope_over_resolved=global_envelope.tolist(),
        rank_weighted_two_completion_envelope_over_resolved=rank_envelope.tolist(),
        missing_CH_photons_upper_bound=missing_ch.tolist(), missing_CH_relative_bound=(missing_ch/final_ch).tolist(),
        curves=curves, first_crossings=crossings,
        random_1percent_columns_quantiles=np.quantile(random_crossings,[0,.1,.5,.9,1]).tolist(),
        independent_prefix_replays=4, source_sha256=hashes,
        implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), seconds=perf_counter()-start,
        scope='Retrospective acquisition-conditioned pool only. Same prepared-source prefix for all orders. '
        'Frontier maximizes first-hit weight for the prescription with larger residual; no pair-cost ranking. '
        'Energy windows expand around ground and preparation mean. 32 fixed-seed random tails. '
        'Downward entries include zeros and are not native contraction cost. No rates or times inferred outside pool. '
        'The universal and rank-weighted global bounds use resolved photon counts as lower bounds on the full denominator.')
    (a.output/'report.json').write_text(json.dumps(result, indent=2)+'\n')
    np.savez_compressed(a.output/'orders.npz', **orders)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,2,figsize=(9,3.1))
    for ax, cost in zip(axes, ('columns','downward_entries')):
        # Random x-cost differs at a fixed column count; plot each replicate,
        # instead of assigning quantile curves to a fictitious common cost.
        for i in range(a.random_replicas):
            name=f'random_{i:02d}'
            ax.plot([p[cost] for p in curves[name]], [max(p['q']) for p in curves[name]],
                    color='0.75', lw=.55, alpha=.55)
        for name, label, color in [('frontier','Frontier weight','#1565a7'),
                                   ('energy_window','Energy windows','#bc601b')]:
            ax.plot([p[cost] for p in curves[name]],[max(p['q']) for p in curves[name]],
                    label=label,color=color,lw=1.7)
        ax.axhline(.01,ls=':',color='black',lw=1,label='1% criterion')
        ax.set_yscale('log')
        ax.set_xlabel('Complete columns' if cost=='columns' else 'Downward rate entries')
        ax.set_ylabel('Larger first-hit residual')
        ax.grid(alpha=.15)
    axes[0].plot([],[],color='0.65',label='Random tails (32)')
    axes[0].legend(frameon=False,fontsize=8)
    fig.tight_layout()
    fig.savefig(a.output/'baseline_curves.pdf')
    fig.savefig(a.output/'baseline_curves.png',dpi=180)
    print(json.dumps({k:v for k,v in result.items() if k not in ('curves','first_crossings','source_sha256')},indent=2),flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
