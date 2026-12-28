"""Compare scheduling-only and full propagation on committed molecular columns."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_limits
import benzonitrile  # noqa: F401
from cascade_frontier_only import FrontierOnlyPropagation
from replay_verified_cascade import propagate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('model','acquisition','output'):
        p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args(); a.output.mkdir(parents=True, exist_ok=True)
    z = np.load(a.model/'reference.npz'); prep = np.load(a.model/'preparation.npz')
    e, initial, edges = z['energies_cm'], prep['initial_population'], prep['frequency_edges_cm']
    acquired = {}
    for path in sorted(a.acquisition.glob('source_*.npz')):
        if '.pending' in path.name:
            continue
        with np.load(path) as f:
            acquired[int(f['source'])] = f['lower'].copy(), f['rates'].copy()
    keys = sorted(acquired)
    samples = [keys[:100], keys[::2], keys]
    rows = []
    for ids in samples:
        sub = {s:acquired[s] for s in ids}
        t = perf_counter(); engine = FrontierOnlyPropagation(e, initial, sub)
        initialization = perf_counter()-t
        engine.propagate()  # warm compilation outside timed calls
        full_times, fast_times = [], []
        for _ in range(3):
            t = perf_counter(); full = propagate(e, initial, sub, edges); full_times.append(perf_counter()-t)
            t = perf_counter(); frontier, visits = engine.propagate(); fast_times.append(perf_counter()-t)
            np.testing.assert_array_equal(frontier, full['frontier'])
            np.testing.assert_array_equal(visits, full['visits'])
        # Exercise incrementally added rows against a new independent full replay.
        remaining = [s for s in keys if s not in sub][:3]
        for s in remaining:
            engine.add(s, *acquired[s]); sub[s] = acquired[s]
            full = propagate(e, initial, sub, edges)
            frontier, visits = engine.propagate()
            np.testing.assert_array_equal(frontier, full['frontier'])
            np.testing.assert_array_equal(visits, full['visits'])
        rows.append(dict(initial_sources=len(ids), initialization_seconds=initialization,
            full_seconds=full_times, frontier_seconds=fast_times,
            speedup=float(np.median(full_times)/np.median(fast_times)),
            frontier_and_visits_bitwise_equal=True, incremental_additions_verified=len(remaining)))
    report = dict(passed=True, states=len(e), committed_sources=len(acquired), cases=rows,
        scope='Propagation component only; excludes native contractions and disk acquisition. Full independent replay still required at each completed checkpoint.',
        helper_sha256=hashlib.sha256(Path(__file__).with_name('cascade_frontier_only.py').read_bytes()).hexdigest())
    (a.output/'benchmark.json').write_text(json.dumps(report, indent=2)+'\n'); print(json.dumps(report, indent=2))

if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
