"""Evaluate exact-low/predicted-high GVPT2 rates on an existing development split."""
from pathlib import Path
import argparse
import json
import sys
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in sorted((CODE/'packages').glob('*/src'))]
from matrix_trinity.gvpt2_rates import GVPT2RateReference
from matrix_trinity.gvpt2_rate_model import EffectiveQuantumRateModel
from matrix_trinity.gvpt2_rate_selection import subset_reference, prediction_metrics
from matrix_trinity.gvpt2_conditional_rates import fit_transitionwise_quantum_rates
from matrix_trinity.gvpt2_hybrid_rates import fit_polynomial_quantum_energies, HybridQuantumRateModel


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', type=Path, required=True)
    p.add_argument('--exact-quanta', type=int, default=2)
    p.add_argument('--sampler-smoke', action='store_true', help='brief compiled sampler integration check, not thermal qualification')
    args = p.parse_args()
    d = args.directory
    reference = GVPT2RateReference.load(d/'reference.json')
    split = np.load(d/'predictions.npz')
    n = reference.occupations
    low = n.sum(axis=1) <= args.exact_quanta
    # Newly supplied low-state data become calibration, never evaluation data.
    held = split['held_out_states'] & ~low
    pheld = np.any(held[reference.pairs], axis=1)
    calibration = subset_reference(reference, ~held)
    base = EffectiveQuantumRateModel.load(d/'regularized_selection/model.json')
    start = perf_counter()
    energy = fit_polynomial_quantum_energies(calibration, base, exact_quanta=args.exact_quanta)
    tail = fit_transitionwise_quantum_rates(calibration, base_model=energy)
    model = HybridQuantumRateModel(tail)
    out = d/f'hybrid_rates_q{args.exact_quanta}'
    out.mkdir(exist_ok=True)
    model.save(out/'model.json')
    model = HybridQuantumRateModel.load(out/'model.json')
    fit_seconds = perf_counter()-start
    labels = dict(sectors=reference.sectors, branches=reference.branches)
    energies = model.energies(n, **labels)
    a, b = reference.pairs.T
    high = np.where(reference.energies_cm[a] > reference.energies_cm[b], a, b)
    lower = np.where(high == a, b, a)
    rates = model.rates(n[high], n[lower], allowed=reference.allowed,
        initial_sectors=tuple(reference.sectors[i] for i in high),
        final_sectors=tuple(reference.sectors[i] for i in lower),
        initial_branches=tuple(reference.branches[i] for i in high),
        final_branches=tuple(reference.branches[i] for i in lower))
    exact_pairs = np.all(low[reference.pairs], axis=1)
    metrics = prediction_metrics(model, reference, held, pheld)
    old = np.load(d/'transitionwise_rates/predictions.npz')['predicted_rates']
    comparison = {}
    for name, values in (('previous_same_high_subset', old), ('hybrid', rates)):
        target = reference.rates_s_inverse[pheld]
        error = abs(values[pheld]-target)/np.maximum(target, 1e-12)
        comparison[name] = dict(pairs=int(sum(pheld)), median_relative_error=float(np.median(error)),
            p90_relative_error=float(np.quantile(error, .9)),
            relative_l1=float(abs(values[pheld]-target).sum()/target.sum()),
            fraction_within_25_percent=float(np.mean(error < .25)),
            fraction_within_10_percent=float(np.mean(error < .1)))
    # Independent comparison of Python and the compiled sampler's energy map.
    from matrix_sentinel._effective_quantum_wl_cpu import model_energy
    from matrix_sentinel.effective_quantum_rewl import _domains, _energy_enclosure
    domains = {cat: {} for cat in model.categories}
    cats, lo, hi, caps, matrices, moduli, residues, sizes, offsets, counts = _domains(model, domains, 1000000, False)
    extension = model.compiled_energy_extension(cats)
    compiled = np.array([model_energy(row, cats.index((s, b)), model.scales,
        np.asarray(model.mode_pairs, np.int64).reshape(-1, 2), model.latent_parameters,
        offsets, model.energy_coefficients_cm, extension)
        for row, s, b in zip(n, reference.sectors, reference.branches)])
    enclosure = _energy_enclosure(model, lo, hi, offsets, extension)
    checks = dict(low_states=int(sum(low)), exact_listed_pairs=int(sum(exact_pairs)),
        exact_low_energy_max_error_cm=float(abs(energies[low]-reference.energies_cm[low]).max()),
        exact_low_rate_max_error_s_inverse=float(abs(rates[exact_pairs]-reference.rates_s_inverse[exact_pairs]).max()),
        compiled_energy_max_difference_cm=float(abs(compiled-energies).max()),
        compiled_all_inside_enclosure=bool(np.all((compiled > enclosure[0]) & (compiled < enclosure[1]))),
        energy_enclosure_cm=list(enclosure))
    if args.sampler_smoke:
        controls = dict(inverse_temperatures=[.001], ladders=2, adaptation_steps=0,
            measurement_steps=8192, burn_in_steps=512, block_steps=256, energy_bins=64,
            target_log_modification_factor=1., seed=81427)
        started = perf_counter()
        sampled = model.sample_wang_landau(**controls)
        if not np.all(np.isfinite(sampled.partition_sums)):
            raise ArithmeticError('brief sampler integration produced no finite measurement')
        checks['sampler_smoke'] = dict(completed=True, seconds=perf_counter()-started,
            controls=controls, numerical_precision_qualified=False,
            partition_sums=np.asarray(sampled.partition_sums).tolist())
    if (checks['exact_low_energy_max_error_cm'] != 0 or checks['exact_low_rate_max_error_s_inverse'] != 0
            or checks['compiled_energy_max_difference_cm'] > 1e-8 or not checks['compiled_all_inside_enclosure']):
        raise ArithmeticError('exact-low or compiled-energy comparison failed')
    report = dict(exact_quanta=args.exact_quanta, calibration_states=len(calibration.occupations),
        evaluated_high_states=int(sum(held)), held_out_high=metrics, comparison=comparison,
        checks=checks, energy_selection=energy.diagnostics['polynomial_selection'],
        rate_selection=tail.diagnostics, fit_seconds=fit_seconds,
        scope='Reused development split. All low states supplied as exact calibration; only remaining high states evaluated. Internal selection sees calibration only.')
    (out/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    np.savez_compressed(out/'predictions.npz', occupations=n, pairs=reference.pairs,
        energies_cm=energies, predicted_rates=rates, held_out_states=held, held_out_pairs=pheld,
        exact_states=low, exact_pairs=exact_pairs)
    print(json.dumps(dict(metrics=metrics, comparison=comparison, checks=checks,
        degree=energy.diagnostics['polynomial_selection']['selected_degree'], fit_seconds=fit_seconds), indent=2), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=2, user_api='blas'):
        main()
