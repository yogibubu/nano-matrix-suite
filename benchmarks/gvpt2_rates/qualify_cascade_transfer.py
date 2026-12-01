"""Frozen-kernel cascades for new preparations with cumulative exact acquisition."""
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
from matrix_trinity.gvpt2_rates import GVPT2RateReference
from matrix_trinity.gvpt2_hybrid_rates import HybridQuantumRateModel
from matrix_trinity.cascade_reference import exact_cascade_frontier, refine_exact_cascade_reference
from matrix_trinity.radiative_cascade import solve_downward_cascade


def frozen_identity(model):
    base = model.tail.base
    coefficients = {name: np.asarray(getattr(base, name)).tolist() for name in
        ('scales', 'latent_parameters', 'energy_coefficients_cm', 'energy_powers',
         'energy_residual_coefficients_cm', 'rate_coefficients', 'rate_scales')}
    coefficients.update(heads=model.tail.to_dict()['heads'], categories=base.categories,
        mode_pairs=base.mode_pairs, channels=base.channels, coordinate_id=base.coordinate_id,
        maximum_occupations=base.maximum_occupations.tolist(), maximum_total_quanta=base.maximum_total_quanta)
    return hashlib.sha256(json.dumps(coefficients, sort_keys=True, allow_nan=False).encode()).hexdigest()


def evaluate(model, reference, population, target, grid, target_spectrum):
    energy = model.energies(reference.occupations, sectors=reference.sectors, branches=reference.branches)
    channels = model.cascade_channels(reference.occupations, reference.pairs, allowed=reference.allowed,
                                      sectors=reference.sectors, branches=reference.branches)
    result = solve_downward_cascade(energy, reference.pairs, channels['rates_s_inverse'], population,
                                    times_s=target.times_s)
    spectrum = result.photon_spectrum(grid, fwhm_cm=10.)
    metrics = dict(spectrum_relative_l1=float(np.trapezoid(abs(spectrum-target_spectrum), grid)/np.trapezoid(target_spectrum, grid)),
        mean_absorption_time_relative_difference=result.mean_absorption_time_s/target.mean_absorption_time_s-1,
        cooling_time_90_relative_difference=(result.cooling_time_90_s/target.cooling_time_90_s-1)
            if result.cooling_time_90_s is not None and target.cooling_time_90_s is not None else None,
        maximum_mean_energy_error_over_reference_initial=float(abs(result.mean_energies_cm-target.mean_energies_cm).max()/target.diagnostics['initial_energy_cm']),
        diagnostics=result.diagnostics)
    return metrics, result, spectrum


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', required=True, type=Path)
    p.add_argument('--centers-cm', nargs=2, type=float, default=[6000., 7000.])
    p.add_argument('--half-width-cm', type=float, default=250.)
    args = p.parse_args()
    if (not np.all(np.isfinite(args.centers_cm)) or args.centers_cm[0] == args.centers_cm[1]
            or not np.isfinite(args.half_width_cm) or args.half_width_cm < 0):
        p.error('distinct finite preparation energies and finite nonnegative width required')
    start = perf_counter()
    d = args.directory
    reference = GVPT2RateReference.load(d/'reference.json')
    seed_path = d/'hybrid_cascade/model_cascade_frontier.json'
    seed = HybridQuantumRateModel.load(seed_path)
    identity = frozen_identity(seed)
    cumulative = seed
    out = d/'cascade_transfer'
    out.mkdir(exist_ok=True)
    records = []
    for center in args.centers_cm:
        selected = abs(reference.energies_cm-center) <= args.half_width_cm
        if not np.any(selected):
            raise ValueError('no reference states in a declared initial window')
        population = selected.astype(float)/sum(selected)
        target = solve_downward_cascade(reference.energies_cm, reference.pairs, reference.rates_s_inverse, population)
        grid = np.arange(0., 2*np.ptp(reference.energies_cm)+51., 1.)
        target_spectrum = target.photon_spectrum(grid, fwhm_cm=10.)
        before_pairs = dict(cumulative._exact_rates)
        before_metrics, before, before_spectrum = evaluate(cumulative, reference, population, target, grid, target_spectrum)
        frontier_before = float(exact_cascade_frontier(cumulative, reference, population).sum())
        cumulative, acquisition = refine_exact_cascade_reference(cumulative, reference, population,
            maximum_unresolved_probability=.001)
        cumulative.save(out/f'model_{center:g}.json')
        cumulative = HybridQuantumRateModel.load(out/f'model_{center:g}.json')
        fresh, fresh_acquisition = refine_exact_cascade_reference(seed, reference, population,
            maximum_unresolved_probability=.001)
        if (frozen_identity(cumulative) != identity or frozen_identity(fresh) != identity
                or any(cumulative._exact_rates.get(key) != rate for key, rate in before_pairs.items())):
            raise ArithmeticError('frozen coefficients or acquired references changed during transfer')
        after_metrics, after, after_spectrum = evaluate(cumulative, reference, population, target, grid, target_spectrum)
        fresh_metrics, _, _ = evaluate(fresh, reference, population, target, grid, target_spectrum)
        added_pairs = len(cumulative._exact_rates)-len(before_pairs)
        fresh_pairs = len(fresh._exact_rates)-len(seed._exact_rates)
        record = dict(center_cm=center, half_width_cm=args.half_width_cm, initial_states=int(sum(selected)),
            reference_initial_energy_cm=target.diagnostics['initial_energy_cm'],
            reference_cooling_time_90_s=target.cooling_time_90_s,
            exact_pairs_before=len(before_pairs), frontier_probability_before=frontier_before,
            before=before_metrics, after=after_metrics, fresh=fresh_metrics,
            cumulative_added_sources=acquisition['added_source_states'], cumulative_added_pairs=added_pairs,
            cumulative_exact_pairs=len(cumulative._exact_rates),
            fresh_added_sources=fresh_acquisition['added_source_states'], fresh_added_pairs=fresh_pairs,
            saved_pair_acquisitions=fresh_pairs-added_pairs, acquisition=acquisition,
            frozen_coefficients_unchanged=True, previous_exact_values_preserved=True)
        record['within_one_percent'] = bool(after_metrics['spectrum_relative_l1'] <= .01
            and abs(after_metrics['mean_absorption_time_relative_difference']) <= .01
            and after_metrics['cooling_time_90_relative_difference'] is not None
            and abs(after_metrics['cooling_time_90_relative_difference']) <= .01
            and after_metrics['maximum_mean_energy_error_over_reference_initial'] <= .01)
        records.append(record)
        np.savez_compressed(out/f'cascade_{center:g}.npz', initial_population=population,
            times_s=target.times_s, mean_energies_cm=np.stack((target.mean_energies_cm, before.mean_energies_cm, after.mean_energies_cm)),
            grid_cm=grid, photon_spectra=np.stack((target_spectrum, before_spectrum, after_spectrum)))
    report = dict(schema='matrix.trinity.cascade-transfer-qualification.v1',
        seed_exact_pairs=len(seed._exact_rates), preparations=records, frozen_identity_sha256=identity,
        no_fit_performed=True, maximum_unresolved_probability=.001,
        all_preparations_within_one_percent=all(r['within_one_percent'] for r in records),
        input_sha256={str(path.relative_to(d)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (d/'reference.json', seed_path)},
        source_sha256={str(path.relative_to(CODE)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (Path(__file__), CODE/'packages/matrix-trinity/src/matrix_trinity/cascade_reference.py',
                CODE/'packages/matrix-trinity/src/matrix_trinity/radiative_cascade.py')},
        seconds=perf_counter()-start,
        scope='Two fixed preparations on the existing four-quanta selected-channel inventory. Newly acquired values are supplied GVPT2 data, not blind kernel predictions. No new QC or mechanical-domain extension.')
    (out/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    rows = []
    for r in records:
        columns = [f"{r['center_cm']:.0f}", str(r['initial_states']), str(r['fresh_added_pairs']),
            str(r['cumulative_added_pairs']), str(r['cumulative_exact_pairs']),
            f"{100*r['after']['spectrum_relative_l1']:.4f}",
            f"{100*abs(r['after']['cooling_time_90_relative_difference']):.4f}"]
        rows.append(' & '.join(columns)+' '+chr(92)*2)
    table = [r'\begin{tabular}{rrrrrrr}', r'\toprule',
        r'Center (cm$^{-1}$) & Initial states & Independent new rates & Cumulative new rates & Total exact rates & Spectrum (\%) & $|\delta t_{90}|$ (\%) \\',
        r'\midrule', *rows, r'\bottomrule', r'\end{tabular}']
    (out/'transfer_rows.tex').write_text('\n'.join(table)+'\n')
    print(json.dumps(dict(seconds=report['seconds'], frozen=True, accepted=report['all_preparations_within_one_percent'],
        preparations=[{k: r[k] for k in ('center_cm','initial_states','cumulative_added_sources','cumulative_added_pairs',
        'fresh_added_pairs','saved_pair_acquisitions','cumulative_exact_pairs','after')} for r in records]), indent=2), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=2, user_api='blas'):
        main()
