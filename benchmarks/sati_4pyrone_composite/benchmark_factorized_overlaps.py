#!/usr/bin/env python3
"""Compare exact overlap contractions on saved 4-pyrone occupation controls."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import socket
import sqlite3
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--controls-root', type=Path, required=True)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--cache-label', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--overlay', type=Path)
    args = parser.parse_args()
    if socket.gethostname().split('.')[0] != 'oracle':
        raise RuntimeError('Oracle required; no laptop numerical work')
    resource.setrlimit(resource.RLIMIT_AS, (128*1024**3,)*2)
    if args.output.exists():
        raise FileExistsError(args.output)
    root = args.controls_root
    sys.path[:0] = [str(p) for p in (root/'packages').glob('*/src')]
    sys.path.insert(0, str(root/'benchmarks/sati_4pyrone_composite'))
    if args.overlay:
        sys.path.insert(0, str(args.overlay))
    # Freeze the selected package before the legacy fixture changes sys.path.
    from matrix_trinity.vibronic_spectator_rates import _SpectatorOverlapKernel
    from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel, orient_harmonic_model
    from matrix_gaussian.fchk import read_gaussian_fchk
    from composite_frequency_fgr_proxy import S0_FCHK, T1_FCHK, aligned_model_inputs
    result = json.loads((args.control/'result.json').read_text())
    if result['state'] != 'S0':
        raise ValueError('S0 control fixture required')
    extra = result['extra_mode_1based']-1
    with np.load(root/'controls/T1-initial.npz') as data:
        initial = np.zeros((len(data['basis']), 27), dtype=np.int64)
        initial[:, [9, 18, 22]] = data['basis']
        coefficients = data['eigenvectors'][:, 0]
        if not np.any(coefficients.imag):
            coefficients = coefficients.real
    with np.load(args.control/'basis.npz') as data:
        final = np.zeros((len(data['basis']), 27), dtype=np.int64)
        final[:, [19, 21, 22, extra]] = data['basis']
    s, t = map(read_gaussian_fchk, (S0_FCHK, T1_FCHK))
    rotation, shift, *_ = aligned_model_inputs(s, t)
    model = HarmonicVibronicModel(s.harmonic_frequencies_cm, t.harmonic_frequencies_cm,
        rotation, np.sqrt(t.harmonic_frequencies_cm)*shift, 0., np.zeros(3), np.zeros((3, 27)))
    oriented, _ = orient_harmonic_model(model, 'emission')
    kernel = _SpectatorOverlapKernel(oriented, initial, final,
        matrix_zero_tolerance=1e-5, maximum_grid_entries=512000000,
        maximum_harmonic_pairs=25000000, cache_components=True)
    vacuum = int(np.flatnonzero(np.all(initial == 0, axis=1))[0])
    contraction = kernel.prepare_contraction(coefficients, vacuum)
    db = sqlite3.connect('file:'+str(args.control/(args.cache_label+'.sqlite'))+'?mode=ro', uri=True)
    raw = [row[0] for row in db.execute('select occupations from sparse_spectator_values_v1')]
    db.close()
    indices = np.linspace(0, len(raw)-1, min(32, len(raw)), dtype=int)
    rows = [np.frombuffer(raw[i], dtype='<i8') for i in indices]
    spectators = np.setdiff1d(np.arange(27), [19, 21, 22, extra])
    def legacy(row):
        overlap = kernel.evaluate(spectators, row)
        return overlap @ coefficients, overlap[:, vacuum]
    old_times, new_times = [], []
    maximum_error = maximum_relative_error = 0.
    with threadpool_limits(limits=4):
        expected = [legacy(row) for row in rows]
        for _ in range(3):
            started = time.perf_counter()
            [legacy(row) for row in rows]
            old_times.append(time.perf_counter()-started)
            started = time.perf_counter()
            current = [contraction(spectators, row) for row in rows]
            new_times.append(time.perf_counter()-started)
            for original, actual in zip(expected, current):
                for a, b in zip(original, actual):
                    maximum_error = max(maximum_error, float(np.max(abs(a-b))))
                    maximum_relative_error = max(maximum_relative_error,
                        float(np.linalg.norm(a-b)/max(np.linalg.norm(a), np.finfo(float).tiny)))
    passed = bool(contraction.tensor is not None and maximum_relative_error <= 1e-12)
    report = dict(schema='matrix.benchmark.factorized_overlap.v1', passed=passed,
        control=str(args.control), rows=len(rows), repetitions=3,
        initial_basis_size=len(initial), final_basis_size=len(final),
        old_seconds=old_times, factorized_seconds=new_times,
        median_speedup=float(np.median(old_times)/np.median(new_times)),
        maximum_absolute_packet_error=maximum_error,
        maximum_relative_packet_error=maximum_relative_error,
        diagnostics=kernel.diagnostics, field_sha256=result['field_sha256'],
        control_sha256=hashlib.sha256((args.control/'result.json').read_bytes()).hexdigest(),
        module_path=sys.modules[_SpectatorOverlapKernel.__module__].__file__,
        execution_host=socket.gethostname(), memory_gib=128, threads=4,
        full_control_timed=False, all_mode_rate_converged=False)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)
    if not passed:
        raise ArithmeticError('Exact overlap contraction did not qualify')


if __name__ == '__main__':
    main()
