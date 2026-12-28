"""Validate saved joint assignments and compare nested windows on Oracle."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from full_metric_benchmark_common import require_compute_host
from matrix_pdvci.recycled_roots import embedded_root_overlaps


def read_solution(path):
    report = json.loads((path/'mixed_refinement.json').read_text())
    row = report['history'][-1]
    with np.load(path/'mixed_refinement_solution.npz') as archive:
        roots = archive['tracked_roots']
        states = archive['states']
        eigenvalues = archive['energies_cm']
        e = eigenvalues[roots]
        v = archive['vectors'][:, roots]
        moments = archive['transition_matrices']
    if roots[0] != np.argmin(eigenvalues) or np.any(e[1:] <= e[0]):
        raise ValueError(f'{path} does not use the lowest state as its origin')
    if len(set(roots)) != len(roots) or len(states) != row['products']:
        raise ValueError(f'{path} has a duplicate assignment or inconsistent basis')
    np.testing.assert_allclose(v.conj().T @ v, np.eye(len(roots)), atol=1e-7)
    gaps = e - e[0]
    strengths = 16.194107547 * gaps * np.sum(abs(moments[:, 0, :])**2, axis=0)
    np.testing.assert_allclose(gaps, row['origins_cm'], atol=1e-7, rtol=0)
    np.testing.assert_allclose(strengths, row['intensities_km_mol'], atol=1e-7, rtol=0)
    hamiltonian = report['diagnostics']['coefficient_reference_signature']
    return dict(path=str(path), products=len(states), states=states, vectors=v,
                roots=roots, origins=gaps, intensities=strengths,
                hamiltonian=hamiltonian,
                character=np.array(row['state_tracking']['normalized_character']),
                checksum=hashlib.sha256((path/'mixed_refinement.json').read_bytes()).hexdigest())


def compare(previous, current):
    if previous['hamiltonian'] != current['hamiltonian']:
        raise ValueError('The windows must share a fixed Hamiltonian')
    if not set(map(tuple, previous['states'])) <= set(map(tuple, current['states'])):
        raise ValueError('The control space must contain the preceding space')
    overlap = np.diag(embedded_root_overlaps(previous['states'], previous['vectors'],
                                             current['states'], current['vectors']))
    de = abs(current['origins'] - previous['origins'])
    a, b = previous['intensities'], current['intensities']
    di = abs(a - b) / (1e-5 + np.maximum(a, b))
    accepted = (overlap[1:] >= .5) & (de[1:] <= .2) & (di[1:] <= .01)
    accepted &= (current['character'] >= .5) & (overlap[0] >= .5)
    return dict(from_products=previous['products'], to_products=current['products'],
                frequency_change_cm=de[1:].tolist(), relative_intensity_change=di[1:].tolist(),
                squared_overlap=overlap.tolist(), accepted=accepted.tolist(),
                accepted_count=int(accepted.sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('windows', nargs='+', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require_compute_host()
    if len(args.windows) < 2:
        parser.error('At least two nested windows are required')
    records = [read_solution(path) for path in args.windows]
    controls = [compare(a, b) for a,b in zip(records,records[1:])]
    results = [dict(path=r['path'], products=r['products'],
                    origins_cm=r['origins'][1:].tolist(), intensities_km_mol=r['intensities'][1:].tolist(),
                    report_sha256=r['checksum']) for r in records]
    args.output.write_text(json.dumps(dict(results=results, controls=controls), indent=2)+'\n')
    print([c['accepted_count'] for c in controls], 'distinct assignments pass their pairwise window control')


if __name__ == '__main__':
    main()
