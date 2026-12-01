"""Reproducible GVPT2 energy/rate surrogate qualification from saved modal fields.

No molecular parameters are embedded here. One-quantum lowering channels are
an explicit demonstration subset, not a complete radiative endpoint inventory.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in sorted((CODE/'packages').glob('*/src'))]
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input, solve_sonic_gvpt2
from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives
from matrix_trinity.gvpt2_rates import GVPT2RateReference, gvpt2_rate_reference
from matrix_trinity.gvpt2_rate_model import fit_gvpt2_rate_model


def save(path, value):
    def encode(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, np.generic):
            return v.item()
        raise TypeError(type(v).__name__)
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=encode)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--field', type=Path, required=True)
    parser.add_argument('--dipole', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-quanta', type=int, default=4)
    parser.add_argument('--rate-degree', type=int, default=1)
    parser.add_argument('--rate-floor', type=float, default=1e-3)
    parser.add_argument('--max-nfev', type=int, default=300)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    provenance = dict(source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (args.field, args.dipole)}, quantum_support=args.max_quanta,
        quartic_coverage='semidiagonal', property_coverage='D1,D2 and source repeated-index D3 model',
        resonance_policy='gdv', martin_threshold_cm=1., channels='one-quantum lowering only',
        complete_radiative_endpoints=False)
    reference_path = out/'reference.json'
    if reference_path.exists():
        reference = GVPT2RateReference.load(reference_path)
        if any(reference.provenance.get(key) != value for key, value in provenance.items()):
            raise ValueError('cached reference provenance differs')
        print('Reusing reference', len(reference.occupations), len(reference.pairs), flush=True)
    else:
        a, d = np.load(args.field), np.load(args.dipole)
        w, c, q = (a[key] for key in ('frequencies_cm', 'cubic_cm', 'semidiagonal_quartic_cm'))
        metric_scale = HESSIAN_EIGENVALUE_TO_CM**2/CM_PER_HARTREE
        field = SonicVPT2Input(np.diag(w/CM_PER_HARTREE), c/CM_PER_HARTREE,
            q/CM_PER_HARTREE, np.diag(w/metric_scale), np.zeros_like(c), np.zeros_like(q),
            0., quartic_coverage='semidiagonal')
        start = perf_counter()
        result = solve_sonic_gvpt2(field, max_quanta=args.max_quanta,
            max_mode_quanta=args.max_quanta, resonance_policy='gdv', martin_threshold_cm=1.)
        print('GVPT2', len(result.states), 'states;', len(result.blocks), 'blocks;',
              round(perf_counter()-start, 2), 's', flush=True)
        states = np.array(result.states)
        lookup = {tuple(n): i for i, n in enumerate(states)}
        pairs = []
        for i, n in enumerate(states):
            for mode in np.flatnonzero(n):
                final = n.copy()
                final[mode] -= 1
                pairs.append((i, lookup[tuple(final)]))
        pairs = np.array(pairs)
        reference = gvpt2_rate_reference(result, field,
            SonicPropertyDerivatives(d['D1'], d['D2'], d['D3_repeated_model']), pairs,
            coordinate_id='saved-modal-field:'+provenance['source_sha256'][str(args.field)],
            allowed=np.ones(len(pairs), bool), provenance=provenance)
        reference.save(reference_path)
        print('Rate reference', len(pairs), 'pairs;', round(perf_counter()-start, 2), 's', flush=True)
    n = reference.occupations
    # Fixed occupation-based holdout, independent of energies and rates. Keep
    # ground and pure-mode rows to retain the full prediction envelope.
    holdout = np.array([np.count_nonzero(row) > 1 and
        int(hashlib.sha256(np.asarray(row, '<i8').tobytes()).hexdigest()[:8], 16) % 5 == 0 for row in n])
    train = ~holdout
    pair_train = np.all(train[reference.pairs], axis=1)
    mapping = np.full(len(n), -1, int)
    mapping[train] = np.arange(sum(train))
    calibration = GVPT2RateReference(n[train], reference.energies_cm[train],
        mapping[reference.pairs[pair_train]], reference.rates_s_inverse[pair_train],
        reference.allowed[pair_train], reference.coordinate_id,
        tuple(np.array(reference.sectors)[train]), tuple(np.array(reference.branches)[train]),
        dict(reference.provenance, split='SHA256 occupations modulo 5; mixed occupations only'))
    calibration.save(out/'calibration.json')
    start = perf_counter()
    print('Joint fit', sum(train), 'states', sum(pair_train), 'rates; degree', args.rate_degree, flush=True)
    model = fit_gvpt2_rate_model(calibration, rate_degree=args.rate_degree, max_nfev=args.max_nfev,
        rate_floor_s_inverse=args.rate_floor)
    model.save(out/'model.json')
    print('Fit', round(perf_counter()-start, 2), 's', model.diagnostics['energy_rmse_cm'], flush=True)
    predicted_e = model.energies(n)
    left, right = reference.pairs.T
    high = np.where(reference.energies_cm[left] > reference.energies_cm[right], left, right)
    low = np.where(high == left, right, left)
    predicted_a = model.rates(n[high], n[low], allowed=reference.allowed)
    reference_total = np.bincount(high, weights=reference.rates_s_inverse, minlength=len(n))
    predicted_total = np.bincount(high, weights=predicted_a, minlength=len(n))
    reference_probability = np.divide(reference.rates_s_inverse, reference_total[high],
        out=np.zeros(len(high)), where=reference_total[high] > 0)
    predicted_probability = np.divide(predicted_a, predicted_total[high],
        out=np.zeros(len(high)), where=predicted_total[high] > 0)
    branching_variation = .5*np.bincount(high,
        weights=abs(reference_probability-predicted_probability), minlength=len(n))
    scales = np.maximum(reference.rates_s_inverse, 1e-6)
    metrics = {}
    for name, esel, asel in (('calibration', train, pair_train), ('held_out', holdout, ~pair_train)):
        error = predicted_e[esel]-reference.energies_cm[esel]
        a, ar = predicted_a[asel], reference.rates_s_inverse[asel]
        metrics[name] = dict(states=int(sum(esel)), transitions=int(sum(asel)),
            energy_rmse_cm=float(np.sqrt(np.mean(error**2))), energy_maximum_error_cm=float(max(abs(error))),
            rate_relative_l1=float(sum(abs(a-ar))/sum(ar)),
            rate_scaled_rmse=float(np.sqrt(np.mean(((a-ar)/scales[asel])**2))),
            rate_median_relative_error=float(np.median(abs(a-ar)/scales[asel])),
            branching_total_variation_mean=float(branching_variation[esel & (reference_total > 0)].mean()),
            branching_total_variation_maximum=float(branching_variation[esel & (reference_total > 0)].max()))
    np.savez_compressed(out/'predictions.npz', occupations=n, reference_energies=reference.energies_cm,
        predicted_energies=predicted_e, pairs=reference.pairs, reference_rates=reference.rates_s_inverse,
        predicted_rates=predicted_a, held_out_states=holdout, held_out_pairs=~pair_train)
    save(out/'fit_report.json', dict(provenance=provenance, metrics=metrics,
        fit_diagnostics=model.diagnostics, fit_seconds=perf_counter()-start))
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=2, user_api='blas'):
        main()
