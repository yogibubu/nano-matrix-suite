#!/usr/bin/env python3
"""Compare a batched 64-node TD control with the frozen scalar checkpoints.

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
    p.add_argument('--maximum-control-seconds', type=float, default=120.)
    a = p.parse_args()
    if a.maximum_control_seconds<=0:raise ValueError('positive qualification budget required')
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
        time.perf_counter()-start
        dynamics = QuantumDynamics(diags(spectrum.energies_cm,format='dia'),
            energy_bounds_cm=(float(spectrum.energies_cm[0]),float(spectrum.energies_cm[-1])),
            coordinate_id=final.fingerprint,maximum_workspace_bytes=32*1024**3)
        from matrix_trinity.vibronic_rates import coherent_bath_filtered_rate
        from numba import get_num_threads
        reference_root=Path('/home/enzo/matrix_jobs/sati_coherent_bath_20261025/sampling-refinement')
        nodes=[];expected={name:[] for name in ['fine','coarse','short']}
        reference_hashes={}
        for replica in range(16):
            path=reference_root/('replica-%02d.json'%replica)
            blob=path.read_bytes();saved=json.loads(blob)
            if len(saved['fine'])<4:raise ValueError('reference look incomplete')
            reference_hashes[path.name]=hashlib.sha256(blob).hexdigest()
            for name in expected:expected[name]+=saved[name][:4]
            unit=qmc.Sobol(48,scramble=True,seed=863200+replica).random_base2(2)
            nodes.extend((ndtri(unit[:,:24])+1j*ndtri(unit[:,24:]))/np.sqrt(2.))
        nodes=np.asarray(nodes);weights=np.full(64,1/64)
        coupling=np.array([46.6/CM_PER_HARTREE,0.,0.]);grid=np.arange(4097)*.25
        start=time.perf_counter()
        coherent_bath_filtered_rate(dynamics,packets,nodes,weights,coupling,grid[:65],
            source_coordinate_id=final.fingerprint,gaussian_sigma_cm=sigma,maximum_workspace_bytes=32*1024**3)
        warmup=time.perf_counter()-start
        start=time.perf_counter()
        coherent_bath_filtered_rate(dynamics,packets,nodes,weights,coupling,grid[:65],
            source_coordinate_id=final.fingerprint,gaussian_sigma_cm=sigma,maximum_workspace_bytes=32*1024**3)
        preflight=time.perf_counter()-start
        predicted=preflight*len(grid)/65
        print(json.dumps(dict(stage='preflight',warmup_seconds=warmup,seconds=preflight,
            predicted_control_seconds=predicted)),flush=True)
        report=dict(scope='same 64 nodes, fixed native core, full time grid; no enlargement',
            warmup_seconds=warmup,preflight_seconds=preflight,predicted_control_seconds=predicted,
            qualification_budget_seconds=a.maximum_control_seconds,
            reference_checkpoint_sha256=reference_hashes,numba_threads=get_num_threads(),
            blas_threads=32,memory_gib=128,field_sha256=info['potential_identifier'],
            parent_hamiltonian_sha256=final.fingerprint,initial_states=165,active_ho_states=5696,
            projected_levels=len(spectrum.energies_cm),new_potential_evaluations=0)
        if predicted<=a.maximum_control_seconds:
            start=time.perf_counter()
            result=coherent_bath_filtered_rate(dynamics,packets,nodes,weights,coupling,grid,
                source_coordinate_id=final.fingerprint,gaussian_sigma_cm=sigma,maximum_workspace_bytes=32*1024**3)
            elapsed=time.perf_counter()-start
            errors={name:float(np.max(abs(result[field]-expected[name]))) for name,field in
                [('fine','node_rates_s_1'),('coarse','coarse_grid_node_rates_s_1'),
                 ('short','shorter_window_node_rates_s_1')]}
            means=result['node_rates_s_1'].reshape(16,4).mean(axis=1)
            reference_means=np.asarray(expected['fine']).reshape(16,4).mean(axis=1)
            passed=max(errors.values())<=1e-4
            report.update(passed=bool(passed),control_seconds=elapsed,
                reference_stage_seconds=735.6324576469997,per_node_maximum_rate_errors_s_1=errors,
                rate_s_1=result['rate_s_1'],reference_rate_s_1=float(reference_means.mean()),
                standard_error_s_1=float(means.std(ddof=1)/4),diagnostics=result['diagnostics'])
        else:
            report.update(passed=False,skipped_full_control=True,reason='predicted time exceeds declared qualification budget')
        report.update(total_seconds=time.perf_counter()-begin,
            module_sha256={name:hashlib.sha256(Path(sys.modules[name].__file__).read_bytes()).hexdigest()
                for name in ['matrix_trinity.gaussian_partial_trace','matrix_trinity.gaussian_source_polynomial',
                             'matrix_trinity.vibronic_rates']})
        a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print(json.dumps(report),flush=True)
        if not report['passed']:raise ArithmeticError('batch qualification did not pass')


if __name__=='__main__':main()
