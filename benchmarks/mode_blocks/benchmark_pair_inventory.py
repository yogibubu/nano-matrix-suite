"""Qualify incremental scheduling counts and benchmark a fixed live snapshot.

Read-only with respect to production. All numerical runs belong on a compute host.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import csc_matrix
from threadpoolctl import threadpool_limits
import benzonitrile  # noqa: F401
from cascade_pair_inventory import CanonicalPairInventory
from extend_cached_cascade import missing_pair_count
from run_sparse_cascade import symmetry_sectors
from verify_cascade_probabilities import reference_columns


def synthetic_checks():
    rng = np.random.default_rng(38109)
    comparisons = 0
    for n in (1, 7, 18):
        # Deliberately overlapping, complex, sparse supports and equal energies.
        data = rng.normal(size=(n, n))+1j*rng.normal(size=(n, n))
        data[rng.random((n, n)) < .6] = 0
        data[np.arange(n), np.arange(n)] = 1
        columns = csc_matrix(data)
        energies = rng.integers(0, 5, size=n).astype(float)
        sectors = rng.integers(0, 3, size=n)
        allowed = rng.integers(0, 2, size=(3, 3)).astype(bool)
        allowed |= allowed.T
        finite = ~allowed[sectors[:, None], sectors[None, :]]
        inventory = CanonicalPairInventory(columns, energies, sectors, allowed)
        pairs = np.array([(i, j) for i in range(n) for j in range(i, n)], int)
        rng.shuffle(pairs)
        for step in range(0, len(pairs)+1, 3):
            for s in range(n):
                targets = np.unique(columns[:, energies < energies[s]].indices)
                ids = columns[:, s].indices
                np.testing.assert_array_equal(inventory.supports(s)[0], targets)
                assert inventory.counts[s] == missing_pair_count(finite, targets, ids)
                comparisons += 1
            chunk = pairs[step:step+3]
            expected = sum(not finite[i, j] for i, j in chunk)
            assert inventory.mark_known(chunk, finite) == expected
            assert inventory.mark_known(chunk, finite) == 0
            assert inventory.mark_known(chunk[:, ::-1], finite) == 0
    return comparisons


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('case', 'model', 'acquisition', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args()
    os.nice(10)
    a.output.mkdir(parents=True, exist_ok=True)
    comparisons = synthetic_checks()
    ref = np.load(a.model/'reference.npz')
    states, energies = ref['states'], ref['energies_cm']
    columns = reference_columns(ref)
    sectors, allowed, _ = symmetry_sectors(a.case, states, ref)
    finite = ~allowed[sectors[:, None], sectors[None, :]]
    start = perf_counter()
    inventory = CanonicalPairInventory(columns, energies, sectors, allowed)
    setup = perf_counter()-start
    journals = [f for f in sorted((a.acquisition/'bare_parts').glob('part_*.npz'))
                if '.pending' not in f.name]
    before = json.loads((a.acquisition/'progress.json').read_text())['history'][-1]
    # A frozen journal list is enough: neither method reads subsequently added parts.
    restored = 0
    start = perf_counter()
    for path in journals:
        with np.load(path) as z:
            restored += inventory.mark_known(z['pairs'], finite)
    restore_seconds = perf_counter()-start
    progress = json.loads((a.acquisition/'progress.json').read_text())['history'][-1]
    # Source population is immaterial to exact count equality; benchmark all
    # unacquired sources, matching the larger potential scheduling inventory.
    acquired = {int(p.stem.split('_')[1]) for p in a.acquisition.glob('source_*.npz')
                if '.pending' not in p.name}
    sources = np.array([i for i in range(len(energies)) if i not in acquired], int)
    measurements, baseline = [], None
    for arm in ('A', 'B', 'B', 'A'):
        start = perf_counter()
        if arm == 'A':
            actual = np.array([missing_pair_count(finite, *inventory.supports(int(s)))
                               for s in sources])
        else:
            actual = inventory.counts[sources].copy()
        seconds = perf_counter()-start
        if baseline is None:
            baseline = actual.copy()
        np.testing.assert_array_equal(actual, baseline)
        measurements.append(dict(arm=arm, seconds=seconds))
        print(json.dumps(measurements[-1]), flush=True)
    # An independently frozen weight vector tests identical scores, tie order
    # and selection; no rate, population or preparation is changed.
    weights = np.random.default_rng(9901).random(len(sources))
    old = max((float(w)/(1+int(c)), float(w), -int(s), int(s), int(c))
              for s, w, c in zip(sources, weights, baseline))
    new = max((float(w)/(1+int(inventory.counts[s])), float(w), -int(s), int(s),
               int(inventory.counts[s])) for s, w in zip(sources, weights))
    assert old == new
    medians = {arm: float(np.median([m['seconds'] for m in measurements if m['arm'] == arm]))
               for arm in ('A', 'B')}
    result = dict(states=len(energies), all_unacquired_sources=len(sources), restored_pairs=restored,
        snapshot_journal_parts=len(journals), synthetic_count_comparisons=comparisons,
        all_counts_identical=True, priority_selection_identical=True,
        timings=measurements, median_seconds=medians, scheduling_lookup_speedup=medians['A']/medians['B'],
        setup_seconds=setup, journal_restore_seconds=restore_seconds,
        added_persistent_array_bytes=sum(x.nbytes for x in (inventory.activation, inventory.counts,
            inventory.indptr, inventory.indices, inventory.row_ptr, inventory.row_sources)),
        production_progress_before=before, production_progress_after_loading=progress,
        unchanged_model_sha256=hashlib.sha256((a.model/'reference.npz').read_bytes()).hexdigest(),
        scope='Exact pair-count scheduling only. A recomputes full support unions/counts; '
              'B reads incrementally maintained counts. ABBA; setup/restore reported separately. '
              'No rate computation or end-to-end speedup claimed.')
    (a.output/'report.json').write_text(json.dumps(result, indent=2)+'\n')
    np.savez_compressed(a.output/'counts.npz', sources=sources, counts=baseline)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
