#!/usr/bin/env python3
"""Qualify shared Gaussian TD on saved 27-mode data; no native-final rate."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import socket
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--controls-root', type=Path, required=True)
    p.add_argument('--overlay', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if socket.gethostname().split('.')[0] != 'oracle':
        raise RuntimeError('Oracle required; no laptop numerical work')
    resource.setrlimit(resource.RLIMIT_AS, (128*1024**3,)*2)
    if a.output.exists():
        raise FileExistsError(a.output)
    r = a.controls_root
    sys.path[:0] = [str(a.overlay)]+[str(d) for d in (r/'packages').glob('*/src')]
    sys.path.insert(1, str(r/'benchmarks/sati_4pyrone_composite'))
    from matrix_trinity.vibronic_td_rates import finite_initial_harmonic_correlation, nonradiative_rate_from_correlation
    from matrix_trinity.vibronic_harmonic import (
        HarmonicVibronicModel, orient_harmonic_model, harmonic_gaussian_generator)
    from matrix_trinity.vibronic_td import harmonic_vibronic_correlation
    from matrix_trinity.vibronic_variational import FiniteVibrationalStates, embed_variational_states
    from matrix_trinity.vibronic_spectator_rates import _SpectatorOverlapKernel
    from matrix_gaussian.fchk import read_gaussian_fchk
    from matrix_gf.harmonic import CM_PER_HARTREE
    from composite_frequency_fgr_proxy import S0_FCHK, T1_FCHK, RESULTS, aligned_model_inputs
    start = time.perf_counter()
    s, t = map(read_gaussian_fchk, (S0_FCHK, T1_FCHK))
    rotation, shift, *_ = aligned_model_inputs(s, t)
    gap = json.loads((RESULTS/'t1_local_s0_add19_E30k_1k_seed831711.json').read_text())['electronic_gap_cm-1']
    coupling = np.array([46.6/CM_PER_HARTREE, 0, 0])
    model = HarmonicVibronicModel(s.harmonic_frequencies_cm, t.harmonic_frequencies_cm,
        rotation, np.sqrt(t.harmonic_frequencies_cm)*shift, gap, coupling, np.zeros((3, 27)))
    oriented, _ = orient_harmonic_model(model, 'emission')
    with np.load(r/'controls/T1-initial.npz') as data:
        initial = FiniteVibrationalStates(data['basis'], data['energies_cm'], data['eigenvectors'],
            data['frequencies_cm'], json.loads(str(data['diagnostics_json'])))
    initial = embed_variational_states(initial, t.harmonic_frequencies_cm, np.array([9, 18, 22]))
    times = np.linspace(0., 2048., 33)
    vacuum = np.zeros((1, 27), dtype=int)
    ground = FiniteVibrationalStates(vacuum, np.array([.5*t.harmonic_frequencies_cm.sum()]),
        np.ones((1, 1)), t.harmonic_frequencies_cm, {})
    with threadpool_limits(limits=1):
        # Independent, existing harmonic TD formula uses the same oriented model.
        ref = harmonic_vibronic_correlation(oriented, times, kind='absorption')['correlation']
        check = finite_initial_harmonic_correlation(model, ground, coupling, times)
        actual = check['values'].sum(axis=1)
        error = float(np.max(abs(actual-ref))/np.sum(abs(coupling)**2))
        if error > 1e-9:
            raise ArithmeticError('Shared trace differs from existing harmonic TD formula')
        kernel = _SpectatorOverlapKernel(oriented, initial.basis, vacuum,
            matrix_zero_tolerance=1e-5, maximum_grid_entries=512000000,
            maximum_harmonic_pairs=25000000, cache_components=True)
        generator = harmonic_gaussian_generator(oriented)
        generator.update(matrix=kernel.matrix, linear=kernel.linear)
        begin = time.perf_counter()
        finite = finite_initial_harmonic_correlation(model, initial, coupling, times,
            generator=generator, maximum_integrals=8000000)
        seconds = time.perf_counter()-begin
        begin = time.perf_counter()
        uniform = finite_initial_harmonic_correlation(model, initial, coupling,
            np.arange(16385)*.125, generator=generator, maximum_integrals=8000000)
        sigma = 50/(2*np.sqrt(2*np.log(2)))
        fine = nonradiative_rate_from_correlation(uniform, gaussian_sigma_cm=sigma)
        coarse = dict(uniform, times_fs=uniform['times_fs'][::2], values=uniform['values'][::2])
        coarse = nonradiative_rate_from_correlation(coarse, gaussian_sigma_cm=sigma)
        grid_difference = abs(fine['rate_s_1']-coarse['rate_s_1'])
        if grid_difference > max(1e-3, abs(fine['rate_s_1'])*1e-8):
            raise ArithmeticError('Harmonic-final reference time-grid comparison failed')
        full_reference_seconds = time.perf_counter()-begin
    report = dict(schema='matrix.benchmark.shared_td_reference.v1',
        passed=True, execution_host=socket.gethostname(), memory_gib=128, threads=1,
        modes=27, time_points=len(times), initial_basis_size=len(initial.basis),
        ground_reference_maximum_normalized_error=error,
        finite_initial_correlation_seconds=seconds, total_seconds=time.perf_counter()-start,
        harmonic_final_rate_s_1=fine['rate_s_1'], time_grid_difference_s_1=grid_difference,
        uniform_reference_seconds=full_reference_seconds, uniform_time_points=16385,
        time_step_fs=.125, rate_diagnostics=fine['diagnostics'],
        finite_initial_diagnostics=finite['diagnostics'],
        production_gaussian_zero_tolerance=1e-5,
        scientific_scope='accepted finite T1 source into harmonic S0 reference only',
        native_final_rate_evaluated=False, all_mode_rate_converged=False,
        source_sha256=hashlib.sha256((r/'controls/T1-initial.npz').read_bytes()).hexdigest(),
        module_sha256={name: hashlib.sha256(Path(sys.modules[name].__file__).read_bytes()).hexdigest()
            for name in ('matrix_trinity.gaussian_hermite', 'matrix_trinity.gaussian_partial_trace',
                         'matrix_trinity.vibronic_td_rates')})
    a.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
