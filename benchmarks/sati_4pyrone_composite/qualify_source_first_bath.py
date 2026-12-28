#!/usr/bin/env python3
"""Measure source-first contractions with the frozen 4-pyrone inputs.

Uses the exact saved Hamiltonian, not the reconstructed GPU performance fixture.
No potential evaluations or new final-state eigensystem are acquired.
"""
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
        raise RuntimeError('Oracle required')
    resource.setrlimit(resource.RLIMIT_AS, (128*1024**3,)*2)
    if a.output.exists():
        raise FileExistsError(a.output)
    r = a.controls_root
    sys.path[:0] = [str(a.overlay)]+[str(d) for d in (r/'packages').glob('*/src')]
    sys.path.insert(1, str(r/'benchmarks/sati_4pyrone_composite'))
    from scipy.sparse import load_npz
    from matrix_trinity.vibronic_sparse import SparseVibrationalHamiltonian, SparseSpectatorObservable
    from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
    from matrix_trinity.vibronic_variational import FiniteVibrationalStates, embed_variational_states
    from matrix_trinity.gaussian_partial_trace import GaussianBathKernel
    from matrix_gaussian.fchk import read_gaussian_fchk
    from matrix_gf.harmonic import CM_PER_HARTREE
    from composite_frequency_fgr_proxy import S0_FCHK, T1_FCHK, RESULTS, aligned_model_inputs
    begin = time.perf_counter()
    d = r/'controls/S0-E50000'
    info = json.loads((d/'hamiltonian.json').read_text())
    with np.load(d/'basis.npz') as data:
        final = SparseVibrationalHamiltonian(data['basis'], data['frequencies_cm'], load_npz(d/'matrix.npz'), info)
    s, t = map(read_gaussian_fchk, (S0_FCHK, T1_FCHK))
    rotation, shift, *_ = aligned_model_inputs(s, t)
    gap = json.loads((RESULTS/'t1_local_s0_add19_E30k_1k_seed831711.json').read_text())['electronic_gap_cm-1']
    model = HarmonicVibronicModel(s.harmonic_frequencies_cm, t.harmonic_frequencies_cm,
        rotation, np.sqrt(t.harmonic_frequencies_cm)*shift, gap, np.zeros(3), np.zeros((3, 27)))
    with np.load(r/'controls/T1-initial.npz') as data:
        initial = FiniteVibrationalStates(data['basis'], data['energies_cm'], data['eigenvectors'],
            data['frequencies_cm'], json.loads(str(data['diagnostics_json'])))
    initial = embed_variational_states(initial, t.harmonic_frequencies_cm, np.array([9, 18, 22]))
    sigma = 50/(2*np.sqrt(2*np.log(2)))
    provider = SparseSpectatorObservable(model, initial, final, np.array([19, 21, 22]),
        [46.6/CM_PER_HARTREE, 0, 0], gaussian_sigma_cm=sigma, matrix_zero_tolerance=1e-5,
        maximum_harmonic_pairs=25000000, maximum_grid_entries=512000000,
        maximum_moment_grid_entries=8000000, cache_gaussian_components=True,
        workers=32)
    with threadpool_limits(limits=4):
        active = np.array([19, 21, 22])
        generator = dict(matrix=provider.kernel.matrix, linear=provider.kernel.linear,
                         log_ground=float(np.log(provider.kernel.ground)))
        times = [0., 13., 41., 119.]
        rows = np.array([0, 1, 2, 3, 10, 19])
        selected = final.basis[rows]
        start = time.perf_counter()
        reference = GaussianBathKernel(model, initial, selected, active, generator=generator,
            maximum_integrals=2000000, maximum_workspace_bytes=4*1024**3)
        reference_prepare = time.perf_counter()-start
        start = time.perf_counter()
        reduced = GaussianBathKernel(model, initial, selected, active, generator=generator,
            maximum_integrals=700000, maximum_workspace_bytes=4*1024**3)
        reduced_prepare = time.perf_counter()-start
        assert reference.source_first is None and reduced.source_first is not None
        errors, reference_seconds, reduced_seconds = [], [], []
        for time_fs in times:
            start = time.perf_counter(); expected = reference.evaluate(time_fs)
            reference_seconds.append(time.perf_counter()-start)
            start = time.perf_counter(); actual = reduced.evaluate(time_fs)
            reduced_seconds.append(time.perf_counter()-start)
            error = float(np.max(abs(actual-expected)))
            errors.append(error)
            print(json.dumps(dict(stage='matched_six_rows',time_fs=time_fs,
                error=error, reference_seconds=reference_seconds[-1],
                source_first_seconds=reduced_seconds[-1])), flush=True)
        matched = dict(ho_rows=selected.tolist(), reference_prepare_seconds=reference_prepare,
            source_first_prepare_seconds=reduced_prepare,
            reference_evaluate_seconds=reference_seconds, source_first_evaluate_seconds=reduced_seconds,
            maximum_kernel_error=max(errors), reference_numeric_storage_bytes=reference.numeric_storage_bytes,
            source_first_numeric_storage_bytes=reduced.numeric_storage_bytes,
            source_first_diagnostics=reduced.diagnostics)
        del reference, reduced
        pilots = []
        for count in [20, 56]:
            if count == 56:
                estimate = pilots[-1]['warm_evaluate_seconds']*(6/4)**6*4
                if estimate > 45.:
                    pilots.append(dict(active_rows=count, skipped=True,
                        reason='preflight estimate exceeds 45 s for four kernel evaluations',
                        estimated_evaluate_seconds=estimate))
                    continue
            start = time.perf_counter()
            kernel = GaussianBathKernel(model, initial, final.basis[:count], active,
                generator=generator, maximum_integrals=2000000, maximum_workspace_bytes=4*1024**3)
            prepare = time.perf_counter()-start
            sampled_errors = []
            timings = []
            for time_fs in times:
                start = time.perf_counter(); result = kernel.evaluate(time_fs)
                timings.append(time.perf_counter()-start)
                if count == 20:
                    # Six-row comparison is acquired above. Reuse its frozen
                    # benchmark values, not another initial-state approximation.
                    check = GaussianBathKernel(model, initial, selected, active, generator=generator,
                        maximum_integrals=700000, maximum_workspace_bytes=4*1024**3)
                    sampled_errors.append(float(np.max(abs(result[np.ix_(rows,rows)]-check.evaluate(time_fs)))))
            record = dict(active_rows=count, preparation_seconds=prepare, evaluate_seconds=timings,
                warm_evaluate_seconds=float(np.median(timings[1:])),
                reference_initial_active_pairs=(len(initial.basis)*count)**2,
                numeric_storage_bytes=kernel.numeric_storage_bytes,
                diagnostics=kernel.diagnostics, subset_consistency_error=max(sampled_errors,default=0.))
            pilots.append(record)
            print(json.dumps(record), flush=True)
        passed = max(errors) <= 1e-10 and all(p.get('subset_consistency_error',0.) <= 1e-10 for p in pilots)
        report = dict(passed=bool(passed), matched=matched, pilots=pilots,
            initial_basis_size=len(initial.basis), spectator_modes=24,
            field_sha256=info['potential_identifier'], parent_hamiltonian_sha256=final.fingerprint,
            total_seconds=time.perf_counter()-begin, host=socket.gethostname(), threads=4, memory_gib=128,
            scope='finite active source kernels at four times, not a complete FGR control',
            new_potential_evaluations=0, full_molecular_rate_computed=False,
            all_mode_convergence_demonstrated=False,
            module_sha256={name:hashlib.sha256(Path(sys.modules[name].__file__).read_bytes()).hexdigest()
                for name in ['matrix_trinity.gaussian_partial_trace', 'matrix_trinity.gaussian_source_polynomial',
                             'matrix_trinity.vibronic_td_rates']})
        a.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        print(json.dumps(dict(passed=passed,total_seconds=report['total_seconds'])), flush=True)
        if not passed: raise ArithmeticError('source-first qualification failed')


if __name__ == '__main__':
    main()
