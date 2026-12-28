#!/usr/bin/env python3
"""Measure positive Gaussian-filtered coherent FGR using the saved native eigenwindow.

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
    from matrix_trinity.vibronic_spectral_cache import load_gaussian_spectrum
    from scipy.sparse import diags
    from scipy.stats import qmc
    from scipy.special import ndtri
    with threadpool_limits(limits=32):
        spectrum = load_gaussian_spectrum(d/'prepared-spectrum')
        if spectrum.hamiltonian_sha256 != final.fingerprint:
            raise ValueError('prepared Hamiltonian fingerprint mismatch')
        generator = dict(matrix=provider.kernel.matrix,linear=provider.kernel.linear,
                         log_ground=float(np.log(provider.kernel.ground)))
        start=time.perf_counter()
        packets = GaussianCoherentBathPackets(model,initial,final.basis,[19,21,22],generator=generator,
            embedding=spectrum.eigenvectors,maximum_integrals=2000000,
            maximum_workspace_bytes=32*1024**3)
        prepare=time.perf_counter()-start
        dynamics = QuantumDynamics(diags(spectrum.energies_cm,format='dia'),
            energy_bounds_cm=(float(spectrum.energies_cm[0]),float(spectrum.energies_cm[-1])),
            coordinate_id=final.fingerprint,maximum_workspace_bytes=32*1024**3)
        nodes=[]
        for replica in range(4):
            unit=qmc.Sobol(48,scramble=True,seed=863200+replica).random_base2(0)[0]
            nodes.append((ndtri(unit[:24])+1j*ndtri(unit[24:]))/np.sqrt(2.))
        nodes=np.asarray(nodes);weights=np.full(4,.25)
        coupling=np.array([46.6/CM_PER_HARTREE,0.,0.])
        from matrix_trinity.vibronic_rates import coherent_bath_filtered_rate
        grid=np.arange(4097)*.25
        start=time.perf_counter()
        (coherent_bath_filtered_rate(dynamics,packets,nodes,weights,coupling,grid[:65],
            source_coordinate_id=final.fingerprint,gaussian_sigma_cm=sigma,
            maximum_workspace_bytes=32*1024**3))
        preflight_seconds=time.perf_counter()-start
        predicted=preflight_seconds*len(grid)/65
        print(json.dumps(dict(stage='preflight',seconds=preflight_seconds,
            estimated_full_seconds=predicted,preparation_seconds=prepare)),flush=True)
        report=dict(scope='four positive coherent node estimates in existing native window; integration pilot only',
            preparation_seconds=prepare,preflight_seconds=preflight_seconds,
            estimated_full_seconds=predicted,host=socket.gethostname(),threads=32,memory_gib=128,
            initial_basis_size=len(initial.basis),active_ho_states=len(final.basis),
            projected_levels=len(spectrum.energies_cm),omitted_lower_bound_cm=spectrum.omitted_lower_bound_cm,
            integration_convergence_certified=False,spectral_projection_convergence_certified=False,
            full_molecular_rate_computed=False,all_mode_convergence_demonstrated=False,
            field_sha256=info['potential_identifier'],parent_hamiltonian_sha256=final.fingerprint)
        if predicted<=90.:
            start=time.perf_counter()
            result=coherent_bath_filtered_rate(dynamics,packets,nodes,weights,coupling,grid,
                source_coordinate_id=final.fingerprint,gaussian_sigma_cm=sigma,
                maximum_workspace_bytes=32*1024**3)
            report.update(filter_seconds=time.perf_counter()-start,
                rate_estimate_s_1=result['rate_s_1'],node_rates_s_1=result['node_rates_s_1'].tolist(),
                replica_standard_error_s_1=float(np.std(result['node_rates_s_1'],ddof=1)/2),
                coarse_grid_rate_s_1=result['coarse_grid_rate_s_1'],
                shorter_window_rate_s_1=result['shorter_window_rate_s_1'],
                coarse_fine_difference_s_1=abs(result['rate_s_1']-result['coarse_grid_rate_s_1']),
                window_difference_s_1=abs(result['rate_s_1']-result['shorter_window_rate_s_1']),
                diagnostics=result['diagnostics'],full_time_grid_evaluated=True)
        else:
            report.update(full_time_grid_evaluated=False,reason='preflight exceeds 90 second pilot budget')
        report.update(total_seconds=time.perf_counter()-begin,
            module_sha256={name:hashlib.sha256(Path(sys.modules[name].__file__).read_bytes()).hexdigest()
                for name in ['matrix_trinity.gaussian_partial_trace','matrix_trinity.gaussian_source_polynomial',
                             'matrix_trinity.vibronic_rates','matrix_trinity.gaussian_moment_gram']})
        a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print(json.dumps(report),flush=True)


if __name__=='__main__':
    main()
