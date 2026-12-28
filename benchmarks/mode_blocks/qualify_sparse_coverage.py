"""Read-only sparse/dense coverage qualification on archived property journals.

Run on a verified compute host. No moments, rates or cascades are recomputed.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import benzonitrile  # noqa: F401
from cascade_pair_inventory import CanonicalPairInventory, SparsePairCoverage, restore_pair_coverage
from extend_cached_cascade import missing_pair_count
from run_sparse_cascade import symmetry_sectors
from run_sparse_cascade import DENSE_COVERAGE_PREDECESSOR
from verify_cascade_probabilities import reference_columns


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('case', 'model', 'acquisition', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--dense-implementation', type=Path, required=True)
    args = parser.parse_args()
    ref = np.load(args.model/'reference.npz')
    energies, states = ref['energies_cm'], ref['states']
    columns = reference_columns(ref)
    sectors, allowed, _ = symmetry_sectors(args.case, states, ref)
    dense = ~allowed[sectors[:, None], sectors[None, :]]
    sparse = SparsePairCoverage(sectors, allowed)
    baseline_hash = hashlib.sha256(args.dense_implementation.read_bytes()).hexdigest()
    assert baseline_hash == DENSE_COVERAGE_PREDECESSOR['cascade_pair_inventory.py']
    spec = importlib.util.spec_from_file_location('dense_coverage_predecessor', args.dense_implementation)
    baseline = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = baseline
    spec.loader.exec_module(baseline)
    a = baseline.CanonicalPairInventory(columns, energies, sectors, allowed)
    b = CanonicalPairInventory(columns, energies, sectors, allowed)
    a.mark_known(np.empty((0, 2), dtype=np.int64), dense)
    b.mark_known(np.empty((0, 2), dtype=np.int64), sparse)
    journals = [p for p in sorted((args.acquisition/'bare_parts').glob('part_*.npz'))
                if '.pending' not in p.name]
    times = dict(dense=0., sparse=0.)
    restored = 0
    digest = hashlib.sha256()
    for index, path in enumerate(journals):
        with np.load(path) as z:
            if str(z['identity']) != str(ref['identity']):
                raise ValueError('Journal/reference identity mismatch')
            pairs = z['pairs']
        digest.update(path.name.encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
        added = {}
        # Alternate timing order to reduce systematic warm-cache bias.
        for arm in (('dense', 'sparse') if index % 2 == 0 else ('sparse', 'dense')):
            start = perf_counter()
            added[arm] = (a.mark_known(pairs, dense) if arm == 'dense'
                          else b.mark_known(pairs, sparse))
            times[arm] += perf_counter()-start
        assert added['dense'] == added['sparse']
        restored += added['sparse']
        np.testing.assert_array_equal(a.counts, b.counts)
    # Independent explicit inventories, including mixed sources and dark rows.
    sources = np.unique(np.r_[np.linspace(0, len(energies)-1, 64, dtype=int),
                              np.argsort(np.diff(columns.indptr))[-32:]])
    query_times = dict(dense=0., sparse=0.)
    for source in sources:
        targets, ids = a.supports(int(source))
        start = perf_counter()
        expected_count = missing_pair_count(dense, targets, ids)
        ii, jj = np.nonzero(~dense[np.ix_(targets, ids)])
        expected = np.asarray(sorted({tuple(sorted((int(targets[i]), int(ids[j]))))
                                      for i, j in zip(ii, jj)}), dtype=int).reshape(-1, 2)
        query_times['dense'] += perf_counter()-start
        start = perf_counter()
        actual = sparse.missing_pairs(targets, ids)
        query_times['sparse'] += perf_counter()-start
        assert len(actual) == expected_count == b.counts[source]
        np.testing.assert_array_equal(actual, expected)
    result = dict(host=platform.node(), machine=platform.machine(), states=len(energies),
                  journal_parts=len(journals), restored_canonical_pairs=restored,
                  counts_identical_after_every_part=True,
                  independently_checked_source_inventories=len(sources),
                  missing_pairs_identical=True, journal_restore_seconds=times,
                  sampled_missing_query_seconds=query_times, coverage_storage=sparse.storage(),
                  dense_coverage_bytes=dense.nbytes,
                  dense_implementation_sha256=baseline_hash,
                  journals_sha256=digest.hexdigest(),
                  model_sha256=hashlib.sha256((args.model/'reference.npz').read_bytes()).hexdigest(),
                  implementation_sha256={name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                         for name in ('cascade_pair_inventory.py', 'run_sparse_cascade.py',
                                                      'qualify_sparse_coverage.py')},
                  scope='Coverage and exact incremental counts only. Archived journals are read-only. '
                        'No end-to-end acquisition speedup, moment or rate changes claimed.')
    del dense, a
    batched = SparsePairCoverage(sectors, allowed)
    batched_inventory = CanonicalPairInventory(columns, energies, sectors, allowed)
    def restored_batches():
        for path in journals:
            with np.load(path) as z:
                yield z['pairs']
    start = perf_counter()
    batched_count = restore_pair_coverage(batched_inventory, batched, restored_batches())
    result['bounded_restore_including_pair_file_reads_seconds'] = perf_counter()-start
    assert batched_count == restored
    np.testing.assert_array_equal(batched_inventory.counts, b.counts)
    for row, expected in zip(batched.rows, sparse.rows):
        np.testing.assert_array_equal(row, expected)
    result['bounded_restore_exactly_identical'] = True
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
