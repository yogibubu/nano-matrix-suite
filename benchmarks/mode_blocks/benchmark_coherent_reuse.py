"""Matched ABBA benchmark of repeated coherent molecular transition requests.

Run on a designated compute host. Production fields and cascade files are read-only.
Four acquired source states in one polyad decay to the ground state. Both arms
compute identical complex orders; only completed-moment reuse is switched.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
from threading import local
from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits, threadpool_info
import benzonitrile  # noqa: F401
from prepare_cascade_case import load_field
from verify_cascade_probabilities import reference_columns
from matrix_trinity.curvilinear_vpt2 import _modalize_sonic_field
from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives
from matrix_trinity.native_resonant_property import NativeResonantProperty
from matrix_trinity.quantum_dynamics import EINSTEIN_PER_CM3_AU2


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('case', 'model', 'acquisition', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--cycles', type=int, default=2)
    args = parser.parse_args()
    hardware = subprocess.check_output(['sysctl', '-n', 'hw.model'], text=True).strip()
    if hardware != 'Mac15,14':
        raise RuntimeError('This frozen protocol requires the verified MAC-STUDIO')
    os.nice(10)
    args.output.mkdir(parents=True, exist_ok=True)
    reference = np.load(args.model/'reference.npz')
    states, energies = reference['states'], reference['energies_cm']
    columns = reference_columns(reference)
    ground = int(np.argmin(energies))
    acquired = {int(p.stem.split('_')[1]) for p in args.acquisition.glob('source_*.npz')}
    candidates = []
    for k in range(int(reference['block_count'])):
        ids = reference[f'indices_{k}']
        sources = sorted(int(i) for i in ids if int(i) in acquired and
                         2800 < energies[i]-energies[ground] < 3400)
        if len(sources) >= 4:
            candidates.append((len(ids), k, sources[:4]))
    size, block, sources = min(candidates)
    target = columns[:, ground]
    trace, coefficients = [], []
    for source in sources:
        upper = columns[:, source]
        requested, weights = [], []
        for j, c in zip(upper.indices, upper.data):
            for i, d in zip(target.indices, target.data):
                requested.append((min(int(i), int(j)), max(int(i), int(j))))
                weights.append(complex(c*d.conjugate()))
        trace.append(np.asarray(requested, dtype=np.int64))
        coefficients.append(np.asarray(weights))
    unique = np.unique(np.concatenate(trace), axis=0)
    field = load_field(args.case)
    with np.load(args.case/'dipole.npz') as z:
        d1, d2, d3 = (z[k] for k in ('D1', 'D2', 'D3_repeated_model'))
    prop = SonicPropertyDerivatives(np.concatenate((d1, d1)),
        np.concatenate((d2, np.zeros_like(d2))),
        np.concatenate((d3, np.zeros_like(d3))))
    result = SimpleNamespace(states=tuple(map(tuple, states)),
        frequencies_cm=reference['frequencies_cm'],
        blocks=tuple(dict(indices=reference[f'indices_{k}'], hamiltonian_cm=reference[f'h_{k}'])
                     for k in range(int(reference['block_count']))))
    start = perf_counter()
    provider = NativeResonantProperty.from_gvpt2(result, field, prop,
        modalized=_modalize_sonic_field(field), maximum_work=1000000000)
    # Compile all sampled paths and initialize shared analytic cold corrections.
    warm = provider.moments(states[unique[:, 0]], states[unique[:, 1]])
    warmup_seconds = perf_counter()-start
    expected = {tuple(pair): value for pair, value in zip(unique, warm)}
    files = [args.case/'field.npz', args.case/'dipole.npz', args.model/'reference.npz',
             *(args.acquisition/f'source_{s:06d}.npz' for s in sources), Path(__file__)]
    implementation = Path(benzonitrile.ROOT/'packages/matrix-trinity/src/matrix_trinity')
    files += [implementation/name for name in ('native_resonant_property.py',
              'reduced_resonant_transitions.py', 'reduced_transition_polynomials.py',
              'gvpt2_spectroscopy.py')]
    hashes = {str(p): digest(p) for p in files}
    protocol = dict(host=platform.node(), hardware=hardware, modes=states.shape[1],
        source_block=block, source_block_dimension=size, sources=sources, lower=ground,
        source_energies_cm=[float(energies[s]-energies[ground]) for s in sources],
        requested_pairs=sum(map(len, trace)), unique_pairs=len(unique),
        workers=1, blas_threads=1, cycles=args.cycles, ordering='ABBA per cycle',
        A='completed-moment cache disabled', B='completed-moment cache enabled',
        field_cache_bytes=provider.field_cache_bytes,
        structural_cache_bytes=provider.structural_cache_bytes,
        completed_cache_bytes=32*1024**2, source_sha256=hashes,
        warmup_and_provider_seconds=warmup_seconds,
        scope='Four acquired cold C-H source-to-ground transitions sharing a polyad. '
        'Same tensors, resonance masks, metric, symmetry, six components and three complex orders. '
        'Each trial starts with empty completed and numerical contraction caches; '
        'timing includes the first contraction, all subsequent requests and coherent projection. '
        'Provider construction/JIT/shared analytic cold correction setup excluded. '
        'Kernel reuse benchmark, not an end-to-end cascade speedup.',
        concurrent_production='Anthracene cascade continues with 16 workers on the same host',
        numerical_libraries=threadpool_info())
    (args.output/'protocol.json').write_text(json.dumps(protocol, indent=2)+'\n')
    trials, predictions = [], []
    for cycle in range(args.cycles):
        for arm in ('A', 'B', 'B', 'A'):
            provider._moment_cache.clear()
            provider._moment_cache_size = 0
            provider._local = local()
            provider.moment_cache_bytes = 0 if arm == 'A' else 32*1024**2
            nodes = 0
            start, cpu_start = perf_counter(), process_time()
            values, rates = [], []
            for source, pairs, weights in zip(sources, trace, coefficients):
                orders = provider.moments(states[pairs[:, 0]], states[pairs[:, 1]])
                nodes += int(provider.last_work.sum())
                values.append(orders)
                moment = np.einsum('i,ioc->c', weights, orders.conjugate())
                rates.append(EINSTEIN_PER_CM3_AU2*(energies[source]-energies[ground])**3*
                             np.sum(abs(moment.reshape(2, 3))**2, axis=1))
            cpu, elapsed = process_time()-cpu_start, perf_counter()-start
            discrepancy = max(float(np.max(abs(v-np.asarray([expected[tuple(p)] for p in pairs]))))
                              for v, pairs in zip(values, trace))
            np.testing.assert_allclose(discrepancy, 0., atol=2e-12, rtol=0)
            maximum_rate_relative = 0.
            for source, rate in zip(sources, rates):
                with np.load(args.acquisition/f'source_{source:06d}.npz') as z:
                    actual = z['rates'][:, np.flatnonzero(z['lower'] == ground)[0]]
                np.testing.assert_allclose(rate, actual, atol=2e-10, rtol=2e-10)
                maximum_rate_relative = max(maximum_rate_relative,
                    float(np.max(abs(rate-actual)/np.maximum(abs(actual), 1e-20))))
            trials.append(dict(cycle=cycle, arm=arm, seconds=elapsed, cpu_seconds=cpu,
                contraction_nodes=nodes, completed_cache_accounted_bytes=provider._moment_cache_size,
                maximum_order_error_au=discrepancy,
                maximum_rate_relative_error=maximum_rate_relative))
            predictions.append(np.concatenate(values))
            (args.output/'progress.json').write_text(json.dumps(trials, indent=2)+'\n')
            print(json.dumps(trials[-1]), flush=True)
    timing = {arm: [r['seconds'] for r in trials if r['arm'] == arm] for arm in ('A', 'B')}
    report = dict(protocol=protocol, trials=trials,
        median_seconds={a: float(np.median(t)) for a, t in timing.items()},
        speedup=float(np.median(timing['A'])/np.median(timing['B'])),
        maximum_cross_trial_order_error_au=float(np.max(abs(np.asarray(predictions)-predictions[0]))),
        input_hashes_unchanged=all(digest(Path(p)) == h for p, h in hashes.items()),
        process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        memory_scope='Process lifetime peak includes input tensors, JIT and both arms; not an arm-specific peak',
        new_electronic_jobs=0, cascade_restarted=False)
    np.savez_compressed(args.output/'verification.npz', pairs=np.concatenate(trace),
        predictions=np.asarray(predictions), sources=sources, rates=np.asarray(rates))
    (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
