"""Bounded native PT2 property check on independently acquired complex moments."""
import argparse
import json
import hashlib
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in (ROOT/'packages').glob('*/src')]
sys.path.insert(0, str(Path(__file__).parent))
from qualify_selected_acquisition import load_case
from matrix_trinity.curvilinear_vpt2 import SonicGVPT2Result
from matrix_trinity.native_resonant_property import NativeResonantProperty
from matrix_trinity.reduced_resonant_transitions import PairReducedField
from matrix_trinity.quantum_dynamics import EINSTEIN_PER_CM3_AU2
from matrix_trinity.targeted_polyads import _decode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pairs', type=int, default=12)
    args = parser.parse_args()
    if args.pairs < 2:
        raise ValueError('at least two qualification pairs required')
    field, _, prop, modal = load_case(args.case)
    raw = json.loads((args.checkpoint/'polyads.json').read_text(), object_hook=_decode)['result']
    raw['states'] = tuple(map(tuple, raw['states']))
    for k in ('frequencies_cm', 'deperturbed_cm', 'energies_cm', 'fundamentals_cm'):
        raw[k] = np.asarray(raw[k])
    for k in ('blocks', 'resonances'):
        raw[k] = tuple(raw[k])
    result = SonicGVPT2Result(**raw)
    with np.load(args.checkpoint/'joint_bare.npz', allow_pickle=False) as saved:
        pairs, expected = saved['pairs'], saved['orders']
    strengths = np.linalg.norm(expected.reshape(len(expected), -1), axis=1)
    nonzero = np.flatnonzero(strengths > 1e-12)
    lookup = {tuple(map(int, pair)): row for row, pair in enumerate(pairs)}
    ground = result.states.index((0,)*len(result.frequencies_cm))
    block = next(b for b in result.blocks if 2 <= len(b['indices']) <= args.pairs-2
                 and all((min(ground, int(i)), max(ground, int(i))) in lookup for i in b['indices']))
    chosen = [lookup[min(ground, int(i)), max(ground, int(i))] for i in block['indices']]
    hot = [int(row) for row in nonzero if all(sum(result.states[int(i)]) > 0 for i in pairs[row])]
    if hot:
        chosen.extend(np.asarray(hot)[np.linspace(0, len(hot)-1, args.pairs-len(chosen)).astype(int)].tolist())
    chosen = list(map(int, dict.fromkeys(chosen)))
    source, target, reference = [], [], []
    for row in chosen:
        i, j = map(int, pairs[row])
        a, b = sorted((i, j), key=lambda k: (sum(result.states[k]), k))
        source.append(result.states[a]); target.append(result.states[b])
        reference.append(expected[row] if a == i else expected[row].conj())
    reference = np.asarray(reference)
    # Compile on a small field of the same numeric types, separating JIT setup
    # from molecular evaluation. No molecular approximation is changed.
    start = perf_counter()
    warm = NativeResonantProperty(PairReducedField(np.array([1000., 1600.]),
        np.zeros((2,)*3), np.zeros((2,)*4), np.zeros((2,)*3), np.zeros((2,)*4), {}),
        np.ones((prop.first.shape[0], 2)), np.zeros((prop.first.shape[0], 2, 2)),
        np.zeros((prop.first.shape[0], 2, 2, 2)))
    warm.moments(np.array([[0, 0]]), np.array([[1, 0]]))
    jit_seconds = perf_counter()-start
    start = perf_counter()
    native = NativeResonantProperty.from_gvpt2(result, field, prop, modalized=modal)
    build = perf_counter()-start
    start = perf_counter()
    actual = native.moments(np.asarray(source), np.asarray(target))
    seconds = perf_counter()-start
    np.testing.assert_allclose(actual, reference, atol=2e-12, rtol=2e-10)
    size = len(block['indices'])
    u = np.asarray(block['eigenvectors'])[:, block['basis_to_root']]
    mixed = u.conj().T@actual[:size].sum(axis=1)
    mixed_reference = u.conj().T@reference[:size].sum(axis=1)
    gaps = result.energies_cm[np.asarray(block['indices'])]-result.energies_cm[ground]
    native_rates = np.column_stack([EINSTEIN_PER_CM3_AU2*gaps**3*np.sum(abs(mixed[:, k:k+3])**2, axis=1)
                                   for k in range(0, native.components, 3)])
    expected_rates = np.column_stack([EINSTEIN_PER_CM3_AU2*gaps**3*np.sum(abs(mixed_reference[:, k:k+3])**2, axis=1)
                                     for k in range(0, native.components, 3)])
    np.testing.assert_allclose(native_rates, expected_rates, rtol=3e-11, atol=2e-12)
    report = dict(states=len(result.states), modes=len(result.frequencies_cm), pairs=len(chosen),
        components=native.components, build_seconds=build, jit_seconds=jit_seconds, evaluation_seconds=seconds,
        max_absolute_moment_error_au=float(abs(actual-reference).max()),
        native_calls=native.last_work.tolist(), archive_rows=chosen,
        nonzero_reference_pairs=int(np.count_nonzero(strengths[chosen] > 1e-12)),
        coherent_polyad_levels=size, max_absolute_mixed_rate_error_s_inverse=float(abs(native_rates-expected_rates).max()),
        native_mixed_rates_s_inverse=native_rates.tolist(), reference_mixed_rates_s_inverse=expected_rates.tolist(),
        native_resonant_effective_property=True, oscillator_intermediate_cutoff=False,
        new_qc_jobs=0, phases_reconstructed_from_rates=False,
        input_sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in
            (args.case/'field.npz', args.case/'dipole.npz', args.checkpoint/'polyads.json',
             args.checkpoint/'joint_bare.npz',
             ROOT/'packages/matrix-trinity/src/matrix_trinity/native_resonant_property.py')},
        scope='Complex bare PT2 orders on a bounded molecular sample, not a complete new cascade')
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output/'moments.npz', initial=source, final=target, native=actual, reference=reference)
    (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
