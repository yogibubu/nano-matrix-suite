"""Independently replay saved reuse timings, complex orders and cold rates."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np
import benzonitrile  # noqa: F401
from matrix_trinity.quantum_dynamics import EINSTEIN_PER_CM3_AU2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('results', 'model', 'acquisition'):
        p.add_argument('--'+name, required=True, type=Path)
    a = p.parse_args()
    report = json.loads((a.results/'report.json').read_text())
    protocol = report['protocol']
    assert report['input_hashes_unchanged']
    assert all(hashlib.sha256(Path(f).read_bytes()).hexdigest() == h
               for f, h in protocol['source_sha256'].items())
    with np.load(a.results/'verification.npz') as z:
        predictions, pairs, sources = z['predictions'], z['pairs'], z['sources']
    assert all(np.array_equal(row, predictions[0]) for row in predictions)
    assert protocol['lower'] == 0
    assert np.all(pairs[:, 0] == 0)
    ref = np.load(a.model/'reference.npz')
    k = protocol['source_block']
    ids, mixing = ref[f'indices_{k}'], ref[f'c_{k}']
    n = len(ids)
    assert len(pairs) == len(sources)*n
    maximum = 0.
    for j, source in enumerate(sources):
        rows = slice(j*n, (j+1)*n)
        bare_ids = pairs[rows, 1]
        weights = np.array([mixing[np.flatnonzero(ids == i)[0],
                                   np.flatnonzero(ids == source)[0]] for i in bare_ids])
        weights[abs(weights) < 1e-12] = 0
        for prediction in predictions:
            # Raw archived polyad coefficients and ordinary matrix multiplication,
            # independently of the benchmark's sparse support construction/einsum.
            moment = weights @ prediction[rows].sum(axis=1).conjugate()
            gap = ref['energies_cm'][source]-ref['energies_cm'][0]
            rate = EINSTEIN_PER_CM3_AU2*gap**3*np.array([
                sum(abs(v)**2 for v in moment[:3]),
                sum(abs(v)**2 for v in moment[3:])])
            with np.load(a.acquisition/f'source_{source:06d}.npz') as z:
                expected = z['rates'][:, np.flatnonzero(z['lower'] == 0)[0]]
            np.testing.assert_allclose(rate, expected, rtol=2e-10, atol=2e-10)
            maximum = max(maximum, float(max(abs(rate-expected)/np.maximum(abs(expected), 1e-20))))
    times = {arm: median(t['seconds'] for t in report['trials'] if t['arm'] == arm)
             for arm in ('A', 'B')}
    assert times == report['median_seconds']
    assert times['A']/times['B'] == report['speedup']
    result = dict(all_complex_orders_bitwise_identical=True, timing_medians_reproduced=True,
        raw_polyad_projection_matches_archived_rates=True, maximum_rate_relative_error=maximum,
        all_frozen_inputs_unchanged=True, predictor_or_native_kernel_called=False)
    (a.results/'independent_verification.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
