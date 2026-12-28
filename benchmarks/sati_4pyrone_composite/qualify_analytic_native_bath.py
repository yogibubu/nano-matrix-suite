#!/usr/bin/env python3
"""Qualify the analytic bath with all accepted 4-pyrone source coefficients.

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
    from matrix_trinity.quantum_dynamics import QuantumDynamics
    from matrix_trinity.gaussian_partial_trace import GaussianBathKernel
    from matrix_trinity.vibronic_td_rates import native_gaussian_bath_correlation
    from matrix_trinity.vibronic_variational import gaussian_number_moment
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
        basis = final.basis[:2]
        assert not np.any(basis[0])
        generator = dict(matrix=provider.kernel.matrix, linear=provider.kernel.linear,
                         log_ground=float(np.log(provider.kernel.ground)))
        print(json.dumps(dict(stage='kernel_preflight', initial_states=len(initial.basis),
            retained_active_states=len(basis), pair_count=(len(initial.basis)*len(basis))**2,
            maximum_integrals=2000000, numeric_workspace_gib=4)), flush=True)
        start = time.perf_counter()
        kernel = GaussianBathKernel(model, initial, basis, active, generator=generator,
            maximum_integrals=2000000, maximum_workspace_bytes=4*1024**3)
        preparation_seconds = time.perf_counter()-start
        print(json.dumps(dict(stage='kernel_ready', seconds=preparation_seconds,
                               diagnostics=kernel.diagnostics)), flush=True)
        native = final.dense_matrix_view[:2, :2]
        identity = hashlib.sha256(final.fingerprint.encode()+basis.tobytes()
            +np.ascontiguousarray(native).tobytes()).hexdigest()
        diagonal = np.diag(native)
        radius = np.sum(abs(native), axis=1)-abs(diagonal)
        dynamics = QuantumDynamics(native,
            energy_bounds_cm=(float(np.min(diagonal-radius)-1.), float(np.max(diagonal+radius)+1.)),
            coordinate_id=identity, maximum_workspace_bytes=4*1024**3)
        times = np.array([0., 13., 41., 119.])
        coupling = np.array([46.6/CM_PER_HARTREE, 0., 0.])
        start = time.perf_counter()
        correlation = native_gaussian_bath_correlation(dynamics, kernel, coupling, times,
            source_coordinate_id=identity, tolerance=1e-12,
            maximum_workspace_bytes=4*1024**3)
        correlation_seconds = time.perf_counter()-start
        # Independent real Mehler norm: set active Bargmann variables to zero.
        # This is an overlap projection, not a modification of the PES.
        m, linear = generator['matrix'].copy(), generator['linear'].copy()
        zeroed = len(model.initial_frequencies_cm)+active
        m[zeroed, :] = 0.; m[:, zeroed] = 0.; linear[zeroed] = 0.
        norm = gaussian_number_moment(m, linear, generator['log_ground'], initial)
        k0 = kernel.evaluate(0.)
        norm_difference = abs(k0[0, 0]-norm['moment'])
        # Reject the complete active plan before allocating its enormous pairs.
        try:
            GaussianBathKernel(model, initial, final.basis, active, generator=generator,
                maximum_integrals=2000000, maximum_workspace_bytes=4*1024**3)
        except MemoryError as exc:
            full_active_preflight = str(exc)
        else:
            raise AssertionError('full active plan unexpectedly passed the fixed pair budget')
        passed = norm_difference <= 1e-10*max(norm['moment'], np.finfo(float).tiny)
        report = dict(passed=bool(passed), preparation_seconds=preparation_seconds,
            correlation_seconds=correlation_seconds, total_seconds=time.perf_counter()-begin,
            kernel_diagnostics=kernel.diagnostics, correlation_diagnostics=correlation['diagnostics'],
            values_real=correlation['values'].real.tolist(), values_imag=correlation['values'].imag.tolist(),
            times_fs=times.tolist(), vacuum_norm_independent_mehler=norm['moment'],
            vacuum_norm_difference=float(norm_difference), projected_source_norm=float(np.trace(k0).real),
            full_active_preflight_rejection=full_active_preflight,
            retained_active_ho_rows=basis.tolist(), initial_basis_size=len(initial.basis),
            source_coefficients_sha256=hashlib.sha256(initial.eigenvectors.tobytes()).hexdigest(),
            field_sha256=info['potential_identifier'], parent_hamiltonian_sha256=final.fingerprint,
            active_operator_coordinate_id=identity,
            host=socket.gethostname(), memory_gib=128, threads=4, new_potential_evaluations=0,
            scope='two retained native HO states with the complete analytic 24-mode bath and all 165 initial coefficients',
            full_molecular_rate_computed=False, all_mode_convergence_demonstrated=False,
            module_sha256={name:hashlib.sha256(Path(sys.modules[name].__file__).read_bytes()).hexdigest()
                for name in ['matrix_trinity.gaussian_partial_trace', 'matrix_trinity.vibronic_td_rates',
                             'matrix_trinity.vibronic_rates']})
        a.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        print(json.dumps(report), flush=True)
        if not passed:
            raise ArithmeticError('independent molecular Mehler check failed')


if __name__ == '__main__':
    main()
