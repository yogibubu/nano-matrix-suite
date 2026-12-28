#!/usr/bin/env python3
"""Compare existing action-only Lanczos against saved native FGR contributions.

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
import sqlite3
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
    from scipy.sparse.linalg import aslinearoperator
    from matrix_trinity.vibronic_sparse import (SparseVibrationalHamiltonian,
        SparseSpectatorObservable, lanczos_gaussian_spectral_density)
    from matrix_trinity.vibronic_spectral_cache import load_gaussian_spectrum
    from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
    from matrix_trinity.vibronic_variational import FiniteVibrationalStates, embed_variational_states
    from matrix_trinity.quantum_dynamics import QuantumDynamics, _chebyshev_degree, PHASE_PER_CM_FS
    from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR
    from matrix_gaussian.fchk import read_gaussian_fchk
    from matrix_gf.harmonic import CM_PER_HARTREE
    from composite_frequency_fgr_proxy import S0_FCHK, T1_FCHK, RESULTS, aligned_model_inputs
    begin = time.perf_counter()
    d = r/'controls/S0-E50000'
    info = json.loads((d/'hamiltonian.json').read_text())
    with np.load(d/'basis.npz') as data:
        final = SparseVibrationalHamiltonian(data['basis'], data['frequencies_cm'], load_npz(d/'matrix.npz'), info)
    spectrum = load_gaussian_spectrum(d/'prepared-spectrum')
    s, t = map(read_gaussian_fchk, (S0_FCHK, T1_FCHK))
    rotation, shift, *_ = aligned_model_inputs(s, t)
    gap = json.loads((RESULTS/'t1_local_s0_add19_E30k_1k_seed831711.json').read_text())['electronic_gap_cm-1']
    model = HarmonicVibronicModel(s.harmonic_frequencies_cm, t.harmonic_frequencies_cm,
        rotation, np.sqrt(t.harmonic_frequencies_cm)*shift, gap, np.zeros(3), np.zeros((3, 27)))
    with np.load(r/'controls/T1-initial.npz') as data:
        initial = FiniteVibrationalStates(data['basis'], data['energies_cm'], data['eigenvectors'],
            data['frequencies_cm'], json.loads(str(data['diagnostics_json'])))
    initial = embed_variational_states(initial, t.harmonic_frequencies_cm, np.array([9, 18, 22]))
    db = sqlite3.connect('file:'+str(d/'observables.sqlite')+'?mode=ro', uri=True)
    rows = db.execute('select occupations from sparse_spectator_values_v1 order by anharmonic desc limit 4').fetchall()
    db.close()
    states = np.stack([np.frombuffer(row[0], dtype='<i8') for row in rows])
    sigma = 50/(2*np.sqrt(2*np.log(2)))
    provider = SparseSpectatorObservable(model, initial, final, np.array([19, 21, 22]),
        [46.6/CM_PER_HARTREE, 0, 0], gaussian_sigma_cm=sigma, matrix_zero_tolerance=1e-5,
        maximum_harmonic_pairs=25000000, maximum_grid_entries=512000000,
        maximum_moment_grid_entries=8000000, cache_gaussian_components=True,
        prepared_spectrum=spectrum, workers=32)
    with threadpool_limits(limits=4):
        start = time.perf_counter()
        doorway = provider.conditional_doorways(states)
        packet_seconds = time.perf_counter()-start
        packets = doorway['source_hartree']
        start = time.perf_counter()
        bounds = final.spectral_interval_cm
        bounds_seconds = time.perf_counter()-start
        dense = final.dense_matrix_view
        assert dense is not None
        operator = aslinearoperator(dense)
        products = []
        for _ in range(8):
            start = time.perf_counter()
            operator@packets[:, 0].real
            products.append(time.perf_counter()-start)
        try:
            degree, error = _chebyshev_degree((bounds[1]-bounds[0])/2*PHASE_PER_CM_FS*2048., 1e-10, 1000000)
        except MemoryError:
            degree, error = None, None
        preflight = dict(stage='preflight', spectral_bounds_cm=bounds,
            bounds_seconds=bounds_seconds, action_median_seconds=float(np.median(products)),
            chebyshev_degree=degree, chebyshev_polynomial_bound=error,
            estimated_chebyshev_action_seconds=None if degree is None else degree*float(np.median(products)),
            estimate_excludes_bessel_and_output_work=True)
        print(json.dumps(preflight), flush=True)
        a.output.with_suffix('.preflight.json').write_text(json.dumps(preflight, indent=2)+'\n')
        dynamics = QuantumDynamics(operator, energy_bounds_cm=bounds,
            coordinate_id=doorway['source_coordinate_id'], maximum_workspace_bytes=4*1024**3)
        start = time.perf_counter()
        references = GOLDEN_RULE_FACTOR*provider.anharmonic(states)
        reference_seconds = time.perf_counter()-start
        filter_bounds = GOLDEN_RULE_FACTOR*provider.filter_error_bound(states)
        comparisons = []
        for index in range(packets.shape[1]):
            target = doorway['initial_energy_cm']-doorway['spectator_energies_cm'][index]
            start = time.perf_counter()
            try:
                result = lanczos_gaussian_spectral_density(dynamics, packets[:, index], target,
                    gaussian_sigma_cm=sigma, absolute_tolerance=1e-8/GOLDEN_RULE_FACTOR,
                    relative_tolerance=1e-7, maximum_steps=16384,
                    maximum_matvec_work=600000000000)
                rate = GOLDEN_RULE_FACTOR*result['density_per_cm']
                difference = abs(rate-references[index])
                allowance = float(filter_bounds[index]+max(1e-4, abs(references[index])*1e-7))
                row = dict(index=index, seconds=time.perf_counter()-start,
                    rate_s_1=rate, reference_rate_s_1=float(references[index]),
                    difference_s_1=float(difference), comparison_allowance_s_1=allowance,
                    passed=bool(difference <= allowance), diagnostics=result['diagnostics'])
            except (RuntimeError, MemoryError) as exc:
                row = dict(index=index, seconds=time.perf_counter()-start,
                    passed=False, failure=str(exc), reference_rate_s_1=float(references[index]))
            comparisons.append(row)
            print(json.dumps(row), flush=True)
            a.output.with_suffix('.progress.json').write_text(json.dumps(comparisons, indent=2)+'\n')
    report = dict(preflight=preflight, comparisons=comparisons,
        passed=all(row['passed'] for row in comparisons), packet_seconds=packet_seconds,
        reference_seconds=reference_seconds, total_seconds=time.perf_counter()-begin,
        native_basis_size=len(final.basis), initial_basis_size=len(initial.basis),
        host=socket.gethostname(), threads=4, memory_gib=128,
        hamiltonian_sha256=final.fingerprint, field_sha256=info['potential_identifier'],
        source_sha256=hashlib.sha256(Path(sys.modules['matrix_trinity.vibronic_sparse'].__file__).read_bytes()).hexdigest(),
        scope='four selected existing conditional spectator contributions, not total molecular rate',
        existing_dense_operator_reused=True, new_potential_evaluations=0,
        new_final_eigensystem=False, all_mode_convergence_demonstrated=False,
        empirical_krylov_stability_is_error_bound=False)
    a.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
