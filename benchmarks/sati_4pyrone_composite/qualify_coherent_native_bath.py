#!/usr/bin/env python3
"""Qualify coherent bath packets on the frozen complete native source basis.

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
    from matrix_trinity.gaussian_partial_trace import GaussianCoherentBathPackets
    from scipy.stats import qmc
    from scipy.special import ndtri
    with threadpool_limits(limits=4):
        active = np.array([19, 21, 22])
        generator = dict(matrix=provider.kernel.matrix, linear=provider.kernel.linear,
                         log_ground=float(np.log(provider.kernel.ground)))
        start = time.perf_counter()
        full = GaussianCoherentBathPackets(model, initial, final.basis, active, generator=generator,
            maximum_integrals=2000000, maximum_workspace_bytes=4*1024**3)
        preparation = time.perf_counter()-start
        times = [0., 13., 41., 119.]
        rows = np.array([0, 1, 2, 3, 10, 19])
        selected = final.basis[rows]
        small = GaussianCoherentBathPackets(model, initial, selected, active, generator=generator,
            maximum_integrals=2000000, maximum_workspace_bytes=4*1024**3)
        reference = GaussianBathKernel(model, initial, selected, active, generator=generator,
            maximum_integrals=700000, maximum_workspace_bytes=4*1024**3)
        exact = [reference.evaluate(t) for t in times]
        from matrix_trinity.gaussian_hermite import hermite_recurrence_plan, hermite_coefficients
        initial_modes = np.flatnonzero(initial.basis.max(axis=0))
        high_rows = np.unique(np.r_[0, np.argmax(final.basis,axis=0)])
        high_basis = final.basis[high_rows]
        ni = len(initial.basis)
        words = np.column_stack([np.tile(initial.basis[:,initial_modes],(len(high_rows),1)),
                                  np.repeat(high_basis,ni,axis=0)])
        high_plan = hermite_recurrence_plan(words,0,2000000)
        records, replica_kernels, packet_errors, independent_errors = [], [], [], []
        full_times = []
        for replica in range(4):
            unit = qmc.Sobol(48, scramble=True, seed=863100+replica).random_base2(8)
            nodes = (ndtri(unit[:, :24])+1j*ndtri(unit[:, 24:]))/np.sqrt(2.)
            source = np.column_stack([small.evaluate(z) for z in nodes])
            kernels = []
            for time_fs in times:
                bra = source if time_fs == 0. else np.column_stack([small.evaluate(z, time_fs) for z in nodes])
                kernels.append(bra.conj()@source.T/len(nodes))
            replica_kernels.append(kernels)
            if replica == 0:
                for z in nodes[:4]:
                    for time_fs in times:
                        start = time.perf_counter(); value = full.evaluate(z, time_fs)
                        full_times.append(time.perf_counter()-start)
                        packet_errors.append(float(np.max(abs(value[rows]-small.evaluate(z, time_fs)))))
                        rotated = z*np.exp(1j*full.bath_frequencies_cm*                            2*np.pi*2.99792458e-5*time_fs)
                        constant = np.exp(full.log_ground+.5*rotated@full.bath_matrix@rotated
                                          +full.bath_linear@rotated)
                        reference_values = hermite_coefficients(full.matrix,full.linear+full.cross@rotated,
                            constant,high_plan).reshape(len(high_rows),ni)@initial.eigenvectors[:,0]
                        independent_errors.append(float(np.max(abs(value[high_rows]-reference_values))))
            print(json.dumps(dict(stage='replica',replica=replica,
                vacuum_norm_estimate=float(kernels[0][0,0].real))),flush=True)
        estimates = np.asarray(replica_kernels)
        mean = estimates.mean(axis=0)
        stderr = np.sqrt(np.var(estimates.real,axis=0,ddof=1)+np.var(estimates.imag,axis=0,ddof=1))/2
        for index,time_fs in enumerate(times):
            records.append(dict(time_fs=time_fs,
                max_absolute_quadrature_error=float(np.max(abs(mean[index]-exact[index]))),
                max_replica_standard_error=float(np.max(stderr[index])),
                analytic_vacuum_real=float(exact[index][0,0].real),
                coherent_vacuum_real=float(mean[index,0,0].real)))
        # Deterministic pointwise checks qualify packet algebra. Replicas report
        # integration error separately; they are not a convergence certificate.
        passed = max(packet_errors+independent_errors) <= 1e-10
        report = dict(passed=bool(passed),preparation_seconds=preparation,
            packet_evaluate_seconds=full_times,warm_packet_seconds=float(np.median(full_times[1:])),
            full_to_selected_packet_error=max(packet_errors),
            independent_high_occupation_packet_error=max(independent_errors),
            independent_high_rows=high_basis.tolist(),
            numeric_storage_bytes=full.numeric_storage_bytes,diagnostics=full.diagnostics,
            integration_comparisons=records,replicas=4,nodes_per_replica=256,
            initial_basis_size=len(initial.basis),active_ho_states=len(final.basis),spectator_modes=24,
            field_sha256=info['potential_identifier'],parent_hamiltonian_sha256=final.fingerprint,
            total_seconds=time.perf_counter()-begin,host=socket.gethostname(),threads=4,memory_gib=128,
            full_molecular_rate_computed=False,all_mode_convergence_demonstrated=False,
            integration_convergence_certified=False,new_potential_evaluations=0,
            module_sha256={name:hashlib.sha256(Path(sys.modules[name].__file__).read_bytes()).hexdigest()
                for name in ['matrix_trinity.gaussian_partial_trace','matrix_trinity.gaussian_source_polynomial',
                             'matrix_trinity.vibronic_td_rates']})
        a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print(json.dumps(report),flush=True)
        if not passed: raise ArithmeticError('coherent packet qualification failed')


if __name__ == '__main__':
    main()
