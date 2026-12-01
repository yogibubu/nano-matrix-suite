"""Compare full scattering and source-transpose dipoles in a saved trial space.

A dense NumPy archive supplies hamiltonian, overlap, boundary, sources,
energies and four boundary-wave arrays with a leading energy axis. A sparse
input directory instead contains hamiltonian.npz, overlap.npz, boundary.npz
in SciPy sparse format and sources-waves.npz with the remaining arrays. Both calculations
retain identical operators and phases; molecular preparation is excluded.
"""
import argparse
import hashlib
import json
import os
import scipy
from scipy.sparse import load_npz
from pathlib import Path
from time import perf_counter
import numpy as np
from matrix_sparks.execution import require_compute_host
from matrix_sparks.continuum import BoundaryWaves, SparseResolventBackend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--operators', type=Path)
    inputs.add_argument('--sparse-operators', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--repetitions', type=int, default=3)
    parser.add_argument('--permutation', default='MMD_AT_PLUS_A')
    parser.add_argument('--reference-permutation', default='COLAMD')
    args = parser.parse_args()
    host = require_compute_host()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.repetitions < 1:
        raise ValueError('Positive repetition count required')
    if args.operators:
        with np.load(args.operators) as archive:
            data = {key: archive[key] for key in archive.files}
        files = [args.operators]
    else:
        folder = args.sparse_operators
        with np.load(folder/'sources-waves.npz') as archive:
            data = {key: archive[key] for key in archive.files}
        files = [folder/'sources-waves.npz']
        for name in ['hamiltonian', 'overlap', 'boundary']:
            path = folder/(name+'.npz')
            data[name] = load_npz(path)
            files.append(path)
    solvers = {name: SparseResolventBackend(*(data[key] for key in (
        'hamiltonian', 'overlap', 'boundary', 'sources')), permutation=permutation)
        for name, permutation in [('full', args.reference_permutation),
                                  ('amplitudes_only', args.permutation)]}
    names = ('regular', 'irregular', 'regular_derivative', 'irregular_derivative')
    rows = []
    for repetition in range(args.repetitions):
        for index, energy in enumerate(data['energies']):
            waves = BoundaryWaves(*(data[key][index] for key in names))
            outputs, elapsed, diagnostics = {}, {}, {}
            order = ['full', 'amplitudes_only']
            if repetition % 2:
                order.reverse()
            for name in order:
                solver = solvers[name]
                start = perf_counter()
                outputs[name] = (solver.evaluate(energy, waves).amplitudes if name == 'full'
                                 else solver.evaluate_amplitudes(energy, waves))
                elapsed[name] = perf_counter() - start
                diagnostics[name] = solver.last_diagnostics.copy()
            error = float(np.linalg.norm(outputs['full']-outputs['amplitudes_only']) /
                          max(float(np.linalg.norm(outputs['full'])), 1e-300))
            if error > 1e-8:
                raise AssertionError(('Complex amplitude disagreement', energy, error))
            rows.append(dict(repetition=repetition, energy_hartree=float(energy),
                             seconds=elapsed, relative_amplitude_difference=error,
                             diagnostics=diagnostics))
    totals = {name: [sum(row['seconds'][name] for row in rows if row['repetition']==i)
                    for i in range(args.repetitions)] for name in ['full', 'amplitudes_only']}
    medians = {name: float(np.median(values)) for name, values in totals.items()}
    report = dict(host=str(host), dimension=data['hamiltonian'].shape[0],
                  sources=data['sources'].shape[1], channels=data['boundary'].shape[1],
                  operators_sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in files},
                  numpy_version=np.__version__, scipy_version=scipy.__version__,
                  thread_environment={key:os.environ.get(key) for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS']},
                  permutations={name:solver.permutation for name,solver in solvers.items()},
                  repetitions=args.repetitions, scan_seconds=totals, median_scan_seconds=medians,
                  speedup=medians['full']/medians['amplitudes_only'], rows=rows,
                  scope='Identical saved operators and boundary waves; factorization and solves included; molecular preparation excluded')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({key: value for key, value in report.items() if key != 'rows'}, indent=2))


if __name__ == '__main__':
    main()
