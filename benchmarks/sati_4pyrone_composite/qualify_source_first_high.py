#!/usr/bin/env python3
"""Measure source-first contractions with the frozen 4-pyrone inputs.

Uses the exact saved Hamiltonian, not the reconstructed GPU performance fixture.
No potential evaluations or new final-state eigensystem are acquired.
"""
import argparse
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
        active = np.array([19,21,22])
        generator = dict(matrix=provider.kernel.matrix,linear=provider.kernel.linear,
                         log_ground=float(np.log(provider.kernel.ground)))
        indices = np.array([0,55])
        reference = GaussianBathKernel(model,initial,final.basis[indices],active,generator=generator,
            maximum_integrals=2000000,maximum_workspace_bytes=4*1024**3)
        full = GaussianBathKernel(model,initial,final.basis[:56],active,generator=generator,
            maximum_integrals=2000000,maximum_workspace_bytes=4*1024**3)
        records = []
        for time_fs in [0.,119.]:
            start=time.perf_counter(); result=full.evaluate(time_fs)
            elapsed=time.perf_counter()-start
            wanted=reference.evaluate(time_fs)
            error=float(np.max(abs(result[np.ix_(indices,indices)]-wanted)))
            row=dict(time_fs=time_fs,evaluate_seconds=elapsed,maximum_kernel_error=error,
                fft_roundoff_indicator=full.diagnostics['last_fft_roundoff_indicator'])
            if time_fs==0.:
                row.update(hermiticity_error=float(np.max(abs(result-result.conj().T))),
                    minimum_eigenvalue=float(np.linalg.eigvalsh(result).min()),
                    projected_source_norm=float(np.trace(result).real))
            records.append(row); print(json.dumps(row),flush=True)
        passed=all(v['maximum_kernel_error']<=1e-10 for v in records)
        passed=passed and records[0]['hermiticity_error']<=1e-10 and records[0]['minimum_eigenvalue']>=-1e-10
        report=dict(passed=bool(passed),comparisons=records,reference_rows=final.basis[indices].tolist(),
            total_seconds=time.perf_counter()-begin,initial_coefficients=len(initial.basis),active_ho_rows=56,
            spectator_modes=24,field_sha256=info['potential_identifier'],parent_hamiltonian_sha256=final.fingerprint,
            scope='independent high-occupation entries and zero-time positivity; not a molecular rate',
            threads=4,memory_gib=128,all_mode_convergence_demonstrated=False)
        a.output.write_text(json.dumps(report,indent=2)+'\n')
        if not passed: raise ArithmeticError('high-occupation source-first qualification failed')


if __name__=='__main__':
    main()
