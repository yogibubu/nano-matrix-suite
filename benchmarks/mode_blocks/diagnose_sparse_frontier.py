"""Inspect live committed source columns and missing-pair priorities, read only."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_limits
import benzonitrile  # noqa: F401
from run_sparse_cascade import symmetry_sectors
from cascade_pair_inventory import CanonicalPairInventory, SparsePairCoverage, restore_pair_coverage
from cascade_degree_coverage import pt2_d3_selection
from verify_cascade_probabilities import reference_columns
from replay_verified_cascade import propagate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('case','model','acquisition','output'):
        p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    z = np.load(a.model/'reference.npz'); prep = np.load(a.model/'preparation.npz')
    e = z['energies_cm']; states = z['states']; columns = reference_columns(z)
    sources = sorted(a.acquisition.glob('source_*.npz'))
    acquired = {}
    for path in sources:
        if '.pending' in path.name:
            continue
        with np.load(path) as f:
            acquired[int(f['source'])] = f['lower'].copy(), f['rates'].copy()
    parts = sorted((a.acquisition/'bare_parts').glob('part_*.npz'))
    sectors, allowed, _ = symmetry_sectors(a.case, states, z)
    degree_selection = pt2_d3_selection(states)
    finite = SparsePairCoverage(sectors, allowed, degree_selection)
    inventory = CanonicalPairInventory(columns, e, sectors, allowed, degree_selection)
    def restored_batches():
        for path in parts:
            if '.pending' not in path.name:
                with np.load(path) as f:
                    degree_selection.validate_moments(f['pairs'], f['orders'])
                    yield f['pairs']
    restore_pair_coverage(inventory, finite, restored_batches())
    t = perf_counter()
    result = propagate(e, prep['initial_population'], acquired, prep['frequency_edges_cm'])
    elapsed = perf_counter()-t
    q = result['frontier'].sum(axis=1); limiting = int(np.argmax(q)); frontier = result['frontier'][limiting]
    def row(s):
        return dict(source=int(s), energy_cm=float(e[s]), frontier=result['frontier'][:,s].tolist(),
            missing_pairs=int(inventory.counts[s]), priority=float(frontier[s]/(1+inventory.counts[s])))
    active = np.flatnonzero(frontier>0)
    weight = sorted(active, key=lambda s:frontier[s], reverse=True)
    ratio = sorted(active, key=lambda s:frontier[s]/(1+inventory.counts[s]), reverse=True)
    output = dict(committed_sources=len(acquired), unresolved_probability=q.tolist(),
        full_propagation_seconds=elapsed, largest_first_hit_sources=[row(s) for s in weight[:20]],
        largest_cost_ratio_sources=[row(s) for s in ratio[:20]],
        note='Consistent committed-source prefix; journals may contain additional known pairs. No production mutation.')
    (a.output/'diagnosis.json').write_text(json.dumps(output, indent=2)+'\n');print(json.dumps(output, indent=2))

if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
