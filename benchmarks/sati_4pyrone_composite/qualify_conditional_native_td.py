#!/usr/bin/env python3
"""Reuse saved 4-pyrone native fields, packets and spectrum for a TD check."""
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
    from matrix_trinity.vibronic_spectral_cache import load_gaussian_spectrum
    from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
    from matrix_trinity.vibronic_variational import FiniteVibrationalStates, embed_variational_states
    from matrix_trinity.vibronic_td_rates import prepared_spectator_correlation, nonradiative_rate_from_correlation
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
    with threadpool_limits(limits=32):
        start = time.perf_counter()
        doorway = provider.conditional_doorways(states)
        packet_seconds = time.perf_counter()-start
        start = time.perf_counter()
        correlation = prepared_spectator_correlation(spectrum, doorway['source_hartree'],
            np.arange(16385)*.125, spectator_energies_cm=doorway['spectator_energies_cm'],
            initial_energy_cm=doorway['initial_energy_cm'], source_coordinate_id=doorway['source_coordinate_id'],
            maximum_workspace_bytes=4*1024**3)
        correlation_seconds = time.perf_counter()-start
        fine = nonradiative_rate_from_correlation(correlation, gaussian_sigma_cm=sigma)
        coarse = dict(correlation, times_fs=correlation['times_fs'][::2], values=correlation['values'][::2])
        coarse = nonradiative_rate_from_correlation(coarse, gaussian_sigma_cm=sigma)
        reference = float(GOLDEN_RULE_FACTOR*sum(provider.anharmonic(states)))
        filter_bound = float(GOLDEN_RULE_FACTOR*sum(provider.filter_error_bound(states)))
    error = abs(fine['rate_s_1']-reference)
    allowance = (fine['diagnostics']['gaussian_time_tail_bound_s_1']
        +fine['diagnostics']['omitted_spectral_gaussian_tail_bound_s_1']+filter_bound
        +max(1e-4, abs(reference)*1e-8))
    passed = error <= allowance and abs(fine['rate_s_1']-coarse['rate_s_1']) <= allowance
    report = dict(passed=bool(passed), host=socket.gethostname(), memory_gib=128, threads=32,
        native_basis_size=len(final.basis), active_modes_1based=[20, 22, 23], all_modes=27,
        initial_basis_size=len(initial.basis), spectator_states=states.tolist(),
        scope='four existing conditional spectator contributions; not the full molecular rate',
        source_packet_seconds=packet_seconds, correlation_seconds=correlation_seconds,
        total_seconds=time.perf_counter()-begin, prepared_levels=correlation['diagnostics']['projected_levels'],
        td_rate_s_1=fine['rate_s_1'], frequency_domain_rate_s_1=reference,
        absolute_rate_difference_s_1=error, coarse_fine_difference_s_1=abs(fine['rate_s_1']-coarse['rate_s_1']),
        acceptance_allowance_s_1=allowance, existing_filter_bound_s_1=filter_bound,
        correlation_diagnostics=correlation['diagnostics'], rate_diagnostics=fine['diagnostics'],
        field_sha256=info.get('potential_identifier'), hamiltonian_sha256=final.fingerprint,
        all_mode_rate_converged=False, new_diagonalization=False,
        module_sha256={name:hashlib.sha256(Path(sys.modules[name].__file__).read_bytes()).hexdigest()
            for name in ('matrix_trinity.quantum_dynamics', 'matrix_trinity.vibronic_sparse',
                         'matrix_trinity.vibronic_td_rates', 'matrix_trinity.vibronic_spectral_cache')})
    a.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(report), flush=True)
    if not passed:
        raise ArithmeticError('Conditional native TD qualification failed')


if __name__ == '__main__':
    main()
