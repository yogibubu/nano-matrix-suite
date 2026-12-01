"""Compare a common GVPT2 cascade with two exact-window/kernel hybrids."""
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
from matrix_trinity.gvpt2_hybrid_rates import HybridQuantumRateModel, with_exact_energy_window
from matrix_trinity.radiative_cascade import solve_downward_cascade
from matrix_trinity.cascade_reference import refine_exact_cascade_reference


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', type=Path, required=True)
    p.add_argument('--initial-energy-cm', type=float, default=5000.)
    p.add_argument('--initial-half-width-cm', type=float, default=250.)
    p.add_argument('--exact-half-widths-cm', type=float, nargs=2, default=[250., 500.])
    p.add_argument('--fwhm-cm', type=float, default=10.)
    args = p.parse_args()
    if (not np.isfinite(args.initial_energy_cm) or not np.isfinite(args.initial_half_width_cm)
            or args.initial_half_width_cm < 0 or not np.all(np.isfinite(args.exact_half_widths_cm))
            or not 0 <= args.exact_half_widths_cm[0] < args.exact_half_widths_cm[1]
            or not np.isfinite(args.fwhm_cm) or args.fwhm_cm <= 0):
        p.error('finite ordered window widths and a positive spectral width required')
    started = perf_counter()
    d = args.directory
    ref = GVPT2RateReference.load(d/'reference.json')
    base = HybridQuantumRateModel.load(d/'hybrid_rates_q2/model.json')
    selected = abs(ref.energies_cm-args.initial_energy_cm) <= args.initial_half_width_cm
    if not np.any(selected):
        p.error('no initial states in the supplied inventory')
    population = selected.astype(float)/sum(selected)
    reference = solve_downward_cascade(ref.energies_cm, ref.pairs, ref.rates_s_inverse, population)
    out = d/'hybrid_cascade'
    out.mkdir(exist_ok=True)
    results, records, models = [reference], [], []
    n = ref.occupations
    specifications = [('initial_window', args.exact_half_widths_cm[0], False),
                      ('wider_window', args.exact_half_widths_cm[1], False),
                      ('cascade_frontier', args.exact_half_widths_cm[0], True)]
    for name, width, refine in specifications:
        model = with_exact_energy_window(base, ref, initial_energy_cm=args.initial_energy_cm,
                                         half_width_cm=width)
        refinement = None
        if refine:
            model, refinement = refine_exact_cascade_reference(model, ref, population,
                maximum_unresolved_probability=.001)
        model.save(out/f'model_{name}.json')
        model = HybridQuantumRateModel.load(out/f'model_{name}.json')
        energy = model.energies(n, sectors=ref.sectors, branches=ref.branches)
        channels = model.cascade_channels(n, ref.pairs, allowed=ref.allowed,
                                         sectors=ref.sectors, branches=ref.branches)
        cascade = solve_downward_cascade(energy, ref.pairs, channels['rates_s_inverse'], population,
                                         times_s=reference.times_s)
        if reference.cooling_time_90_s is None or cascade.cooling_time_90_s is None:
            raise ArithmeticError('time horizon does not include 90-percent cooling')
        exact = np.array([frozenset(((tuple(n[a]), ref.sectors[a], ref.branches[a]),
            (tuple(n[b]), ref.sectors[b], ref.branches[b]))) in model._exact_rates for a, b in ref.pairs])
        records.append(dict(model_kind=name, half_width_cm=width, window=model.energy_window, refinement=refinement,
            exact_listed_pairs=int(sum(exact)),
            reference_photon_fraction_from_exact_pairs=float(reference.integrated_photon_yields[exact].sum()/reference.integrated_photon_yields.sum()),
            reference_energy_fraction_from_exact_pairs=float(np.dot(reference.integrated_photon_yields[exact],
                reference.photon_wavenumbers_cm[exact])/reference.diagnostics['emitted_energy_cm']),
            mean_absorption_time_s=cascade.mean_absorption_time_s,
            mean_absorption_time_relative_difference=cascade.mean_absorption_time_s/reference.mean_absorption_time_s-1,
            cooling_time_90_s=cascade.cooling_time_90_s,
            cooling_time_90_relative_difference=cascade.cooling_time_90_s/reference.cooling_time_90_s-1,
            maximum_mean_energy_error_over_initial_energy=float(abs(cascade.mean_energies_cm-reference.mean_energies_cm).max()/reference.diagnostics['initial_energy_cm']),
            photon_yield_relative_difference=float(cascade.integrated_photon_yields.sum()/reference.integrated_photon_yields.sum()-1),
            emitted_energy_relative_difference=cascade.diagnostics['emitted_energy_cm']/reference.diagnostics['emitted_energy_cm']-1,
            diagnostics=cascade.diagnostics))
        results.append(cascade)
        models.append(model)
    maximum = max(float(r.photon_wavenumbers_cm.max()) for r in results)+5*args.fwhm_cm
    grid = np.arange(0., maximum+1., 1.)
    spectra = [r.photon_spectrum(grid, fwhm_cm=args.fwhm_cm) for r in results]
    norm = float(np.trapezoid(spectra[0], grid))
    for record, spectrum in zip(records, spectra[1:]):
        record['broadened_photon_spectrum_relative_l1'] = float(np.trapezoid(abs(spectrum-spectra[0]), grid)/norm)
    convergence = dict(
        broadened_photon_spectrum_relative_l1=float(np.trapezoid(abs(spectra[2]-spectra[1]), grid)/norm),
        mean_absorption_time_relative_change=results[2].mean_absorption_time_s/results[1].mean_absorption_time_s-1,
        cooling_time_90_relative_change=results[2].cooling_time_90_s/results[1].cooling_time_90_s-1)
    # Closure criteria are reported, not enforced by altering windows or rates.
    criteria = dict(spectrum_relative_l1_tolerance=.01, cooling_time_relative_tolerance=.01,
        mean_energy_curve_relative_tolerance=.01)
    def meets_criteria(r):
        return (r['broadened_photon_spectrum_relative_l1'] <= .01
        and abs(r['cooling_time_90_relative_difference']) <= .01
        and abs(r['mean_absorption_time_relative_difference']) <= .01
        and r['maximum_mean_energy_error_over_initial_energy'] <= .01)
    accepted = all(meets_criteria(r) for r in records[:2])
    report = dict(initial_preparation=dict(center_cm=args.initial_energy_cm,
        half_width_cm=args.initial_half_width_cm, states=int(sum(selected)), weighting='uniform over resolved states'),
        reference=dict(mean_absorption_time_s=reference.mean_absorption_time_s,
            cooling_time_90_s=reference.cooling_time_90_s,
            integrated_photons=float(reference.integrated_photon_yields.sum()), diagnostics=reference.diagnostics),
        comparisons=records, window_enlargement=convergence, closure_criteria=criteria,
        both_windows_meet_closure_criteria=bool(accepted), fwhm_cm=args.fwhm_cm,
        refined_model_meets_closure_criteria=bool(meets_criteria(records[2])),
        source_sha256={str(path.relative_to(CODE)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (Path(__file__), CODE/'packages/matrix-trinity/src/matrix_trinity/radiative_cascade.py',
                CODE/'packages/matrix-trinity/src/matrix_trinity/cascade_reference.py',
                CODE/'packages/matrix-trinity/src/matrix_trinity/gvpt2_hybrid_rates.py')},
        input_sha256={str(path.relative_to(d)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (d/'reference.json', d/'hybrid_rates_q2/model.json')},
        seconds=perf_counter()-started,
        scope='Deterministic selected-channel cascades on the same 210-state GVPT2 development inventory. Exact-window reference values are supplied inputs, not blind predictions. No new QC, full-radiative completeness or high-energy domain convergence is asserted.')
    (out/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    np.savez_compressed(out/'cascade.npz', times_s=reference.times_s, initial_population=population,
        mean_energies_cm=np.stack([r.mean_energies_cm for r in results]), grid_cm=grid,
        photon_spectra=np.stack(spectra), integrated_yields=np.stack([r.integrated_photon_yields for r in results]))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), layout='constrained')
    labels = ['GVPT2 reference']+[f'Exact window ±{w:g} cm$^{{-1}}$' for w in args.exact_half_widths_cm]+['Cascade frontier']
    styles = ['-', '--', ':', '-.']
    for result, spectrum, label, style in zip(results, spectra, labels, styles):
        axes[0].plot(grid, spectrum, style, label=label, linewidth=1.4)
        axes[1].plot(result.times_s[1:], result.mean_energies_cm[1:], style, linewidth=1.4)
    axes[0].set(xlabel='Emitted wavenumber (cm$^{-1}$)', ylabel='Photons per cm$^{-1}$', xlim=(800, maximum))
    axes[0].legend(fontsize=7)
    axes[1].set(xlabel='Time (s)', ylabel='Mean vibrational energy (cm$^{-1}$)', xscale='log')
    axes[1].set_xlim(reference.cooling_time_90_s/100, reference.cooling_time_90_s*100)
    for ax, panel in zip(axes, ['(a)', '(b)']):
        ax.text(.02, .97, panel, transform=ax.transAxes, va='top')
    fig.savefig(out/'hybrid_cascade.pdf')
    fig.savefig(out/'hybrid_cascade.png', dpi=180)
    print(json.dumps(dict(reference=report['reference'], comparisons=records,
        enlargement=convergence, original_windows_accepted=accepted,
        refined_accepted=report['refined_model_meets_closure_criteria'], seconds=report['seconds']), indent=2), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=2, user_api='blas'):
        main()
