#!/usr/bin/env python3
"""Qualify compact conserved-block spectra against an acquired padded window."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import resource
import socket
import sys
import tempfile
import time

import numpy as np
from threadpoolctl import threadpool_limits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--sources', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if socket.gethostname().split('.')[0] != 'oracle':
        raise RuntimeError('Oracle required')
    resource.setrlimit(resource.RLIMIT_AS, (128*1024**3,)*2)
    sys.path[:0] = [str(p) for p in (args.campaign/'packages').glob('*/src')]
    hashes = {}
    for stem in ('vibronic_spectral_cache', 'vibronic_sparse', 'native_pes_extension'):
        path = args.sources/(stem+'.py'); name = 'matrix_trinity.'+stem
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec); sys.modules[name] = module
        spec.loader.exec_module(module)
        hashes['packages/matrix-trinity/src/matrix_trinity/'+stem+'.py'] = hashlib.sha256(path.read_bytes()).hexdigest()
    from matrix_trinity.vibronic_spectral_cache import (
        PreparedGaussianSpectrum, PreparedBlockGaussianSpectrum,
        load_gaussian_spectrum, save_gaussian_spectrum,
    )
    import pytest
    tests = [args.sources/name for name in ('test_block_gaussian_spectrum.py',
        'test_native_pes_extension.py', 'test_spectral_qualification_backend.py')]
    tests += [args.campaign/'verification'/name for name in
              ('test_native_mode_queue.py', 'test_native_energy_plan.py', 'test_gaussian_moment_gram.py')]
    with threadpool_limits(limits=4):
        if pytest.main(['-q', '-p', 'no:cacheprovider', *map(str, tests)]):
            raise RuntimeError('Block-spectrum contracts failed')
        original = load_gaussian_spectrum(args.campaign/'mode-convergence-fast/S0-mode08/reference-spectrum')
        # The acquired harmonic product has three exact 5696-row supports.
        # Determine ownership from exact nonzeros, without a numerical threshold.
        height = 5696; size = len(original.eigenvectors)
        if size != 3*height:
            raise ValueError('Unexpected archived qualification basis')
        parts = []; assignments = np.zeros(len(original.energies_cm), int)
        for start in range(0, size, height):
            local = original.eigenvectors[start:start+height]
            columns = np.flatnonzero(np.any(local != 0, axis=0))
            assignments[columns] += 1
            spectrum = PreparedGaussianSpectrum(original.energies_cm[columns], local[:, columns],
                original.omitted_lower_bound_cm, 'qualification-row-block-'+str(start), {})
            parts.append((np.arange(start, start+height), spectrum))
        if not np.all(assignments == 1):
            raise ValueError('Archived vectors do not have exact disjoint row support')
        compact = PreparedBlockGaussianSpectrum(size, tuple(parts), original.omitted_lower_bound_cm,
            original.hamiltonian_sha256, dict(original.diagnostics, spectral_storage='disjoint_row_blocks.v1'))
        np.testing.assert_array_equal(compact.energies_cm, original.energies_cm)
        rng = np.random.default_rng(205024)
        packets = np.asfortranarray(rng.normal(size=(size, 32)))
        packets /= np.linalg.norm(packets, axis=0)
        targets = original.energies_cm[np.linspace(0, int(.8*len(original.energies_cm)), 32, dtype=int)]
        options = dict(sigma_cm=50/(2*np.sqrt(2*np.log(2))), tolerance_per_strength=1e-18, workers=4)
        timings = dict(dense=[], blocked=[]); results = {}
        for order in (('dense', 'blocked'), ('blocked', 'dense'), ('dense', 'blocked')):
            for label in order:
                spectrum = original if label == 'dense' else compact
                started = time.perf_counter()
                results[label] = spectrum.evaluate(packets, targets, **options)
                timings[label].append(time.perf_counter()-started)
        np.testing.assert_allclose(results['blocked']['densities_per_cm'],
            results['dense']['densities_per_cm'], rtol=1e-12, atol=1e-20)
        for key in ('accepted', 'absolute_error_bounds_per_cm'):
            np.testing.assert_array_equal(results['blocked'][key], results['dense'][key])
        with tempfile.TemporaryDirectory(prefix='block-spectrum-', dir=args.sources) as work:
            dense_path = Path(work)/'dense'; block_path = Path(work)/'blocked'
            save_gaussian_spectrum(original, dense_path); save_gaussian_spectrum(compact, block_path)
            reloaded = load_gaussian_spectrum(block_path)
            replay = reloaded.evaluate(packets, targets, **options)
            np.testing.assert_array_equal(replay['densities_per_cm'], results['blocked']['densities_per_cm'])
            disk = {label: sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
                    for label, root in [('dense', dense_path), ('blocked', block_path)]}
    report = dict(passed=True, execution_host=socket.gethostname(), memory_gib=128, threads=4,
        unit_contracts=37, matrix_shape=original.eigenvectors.shape, exact_row_supports=3,
        eigenvector_bytes=dict(dense=original.eigenvectors.nbytes,
            blocked=sum(s.eigenvectors.nbytes for _, s in compact.parts)),
        disk_bytes=disk, timings=timings,
        median_speedup=float(np.median(timings['dense'])/np.median(timings['blocked'])),
        maximum_density_difference_per_cm=float(np.max(abs(results['dense']['densities_per_cm']-results['blocked']['densities_per_cm']))),
        identical_error_bounds=True, identical_acceptance=True, source_sha256=hashes,
        scope='32 normalized random wavepackets on acquired S0 harmonic-product reference; contraction and storage only, not native diagonalization or full FGR throughput',
        all_mode_rate_converged=False)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
