#!/usr/bin/env python3
"""Measure positive Gaussian-filtered coherent FGR using the saved native eigenwindow.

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
    from matrix_gaussian.fchk import read_gaussian_fchk
    from matrix_gf.harmonic import CM_PER_HARTREE
    from composite_frequency_fgr_proxy import S0_FCHK, T1_FCHK, RESULTS, aligned_model_inputs
    time.perf_counter()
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
    from matrix_trinity.vibronic_spectral_cache import load_gaussian_spectrum
    from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR
    with threadpool_limits(limits=4):
        spectrum=load_gaussian_spectrum(d/'prepared-spectrum')
        initial_energy=float(initial.energies_cm[0]-provider.oriented.electronic_gap_cm)
        bath_zpe=float(.5*provider.oriented.final_frequencies_cm[provider.spectator_modes].sum())
        target=initial_energy-bath_zpe
        norm=float(provider.strength_moment['moment'])
        lower=float(spectrum.omitted_lower_bound_cm)
        delta=max(0.,lower-target)
        peak_prefactor=GOLDEN_RULE_FACTOR*(46.6/CM_PER_HARTREE)**2*norm/(sigma*np.sqrt(2*np.pi))
        log10_bound=float(np.log10(peak_prefactor)-.5*(delta/sigma)**2/np.log(10.))
        report=dict(initial_energy_cm=initial_energy,bath_zero_point_cm=bath_zpe,
            maximum_active_target_cm=target,omitted_native_lower_bound_cm=lower,
            source_norm=norm,gaussian_sigma_cm=sigma,log10_omitted_rate_bound_s_1=log10_bound,
            scope='omitted native eigenlevels inside frozen finite Hamiltonian only',
            all_mode_convergence_demonstrated=False,errors_exclude_eigensolver_and_roundoff=True,
            field_sha256=info['potential_identifier'],parent_hamiltonian_sha256=final.fingerprint)
        a.output.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report),flush=True)


if __name__=='__main__':
    main()
