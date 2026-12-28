"""Compare state-resolved and energy-grained rewards from saved complete rates.

Postprocessing only: no molecular operator or transition rate is acquired.
Every preparation uses the same saved graph. Waiting times are mean first
arrival at a terminal state, not 90%-energy cooling times.
"""
import argparse
import hashlib
import json
from pathlib import Path
import socket

import numpy as np
from scipy.ndimage import gaussian_filter1d
from threadpoolctl import threadpool_limits


def residence_times(rates, initial):
    """Exact downward absorbing-chain rewards; columns are source states."""
    rates = np.asarray(rates, float)
    initial = np.asarray(initial, float)
    if (rates.shape != (len(initial), len(initial)) or
            not np.all(np.isfinite(rates)) or np.any(rates < 0) or
            np.any(np.tril(rates) != 0) or np.any(initial < 0) or
            not np.isclose(initial.sum(), 1., atol=1e-12, rtol=0)):
        raise ValueError('Finite downward rates and normalized preparation required')
    gamma = rates.sum(axis=0)
    visits = initial.copy()
    residence = np.zeros_like(initial)
    for source in range(len(initial)-1, -1, -1):
        if gamma[source] > 0:
            residence[source] = visits[source]/gamma[source]
            visits[:source] += rates[:source, source]*residence[source]
    terminal = np.where(gamma == 0, visits, 0.)
    if abs(terminal.sum()-1) > 1e-10:
        raise ArithmeticError('Absorbing-chain probability balance failed')
    return residence, terminal


def grain_rates(energies, lower, source, values, width, explicit_below=0.):
    """Uniform state averages, with intragrain events retained as rewards."""
    if width <= 0 or np.any(np.diff(energies) < 0):
        raise ValueError('Positive grain width and ordered energies required')
    explicit = energies < explicit_below
    n_explicit = int(explicit.sum())
    labels = np.arange(len(energies))
    _, labels[~explicit] = np.unique(np.floor(energies[~explicit]/width).astype(int),
        return_inverse=True)
    labels[~explicit] += n_explicit
    count = np.bincount(labels)
    n = len(count)
    gl, gu = labels[lower], labels[source]
    between = gl != gu
    rates = np.bincount(gl[between]*n+gu[between],
        weights=values[between]/count[gu[between]], minlength=n*n).reshape(n, n)
    return labels, count, rates, np.bincount(labels, weights=energies)/count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cascade', 'report', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--centers-cm', type=float, nargs='+', required=True)
    parser.add_argument('--grain-widths-cm', type=float, nargs='+', default=[100., 50., 25.])
    parser.add_argument('--explicit-below-cm', type=float, nargs='+', default=[0.])
    parser.add_argument('--compute-host', required=True)
    args = parser.parse_args()
    if socket.gethostname() != args.compute_host or args.compute_host != 'oracle.sns.it':
        raise RuntimeError('Verified Oracle host required')
    args.output.mkdir(parents=True, exist_ok=True)
    report = json.loads(args.report.read_text())
    if not report['all_selected_pairs_known'] or any(
            r['unresolved_first_hit_probability'] != 0 for r in report['summary']):
        raise ValueError('Complete finite graph required')
    sources = [args.cascade, args.report, Path(__file__)]
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    with np.load(args.cascade) as z:
        energy = z['energies_cm']
        all_rates = z['rates_s_inverse']
    if np.any(np.diff(energy) < 0) or len(energy) != report['roots']:
        raise ValueError('Saved ordered root inventory differs')
    lower, source = np.triu_indices(len(energy), 1)
    gaps = energy[source]-energy[lower]
    step = .5
    grid = np.arange(0., energy[-1]+2., step)+step/2
    frequency_bin = np.floor(gaps/step).astype(int)
    arrays = {'grid_cm': grid}
    records = []
    for model_index, model in enumerate(('M+E', 'M')):
        rates = all_rates[model_index]
        values = rates[lower, source]
        grouped = {(w, cutoff): grain_rates(energy, lower, source, values, w, cutoff)
                   for w in args.grain_widths_cm for cutoff in args.explicit_below_cm}
        for center in args.centers_cm:
            initial = ((energy >= center-100.) & (energy < center+100.)).astype(float)
            prepared = int(initial.sum())
            if not prepared:
                raise ValueError('Empty preparation')
            initial /= prepared
            residence, terminal = residence_times(rates, initial)
            flux = values*residence[source]
            density = gaussian_filter1d(np.bincount(frequency_bin, weights=flux,
                minlength=len(grid)), 10/np.sqrt(8*np.log(2))/step)/step
            explicit = dict(photons=float(flux.sum()),
                mean_terminal_arrival_s=float(residence.sum()),
                initial_energy_cm=float(initial@energy), terminal_energy_cm=float(terminal@energy),
                terminal_probability=float(terminal.sum()), emitted_energy_cm=float(flux@gaps))
            if abs(explicit['initial_energy_cm']-explicit['terminal_energy_cm']-
                   explicit['emitted_energy_cm']) > 1e-7:
                raise ArithmeticError('Explicit energy balance failed')
            if np.isclose(center, sum(report['window_cm'])/2):
                saved = report['summary'][model_index]
                np.testing.assert_allclose([explicit['photons'], explicit['mean_terminal_arrival_s']],
                    [saved['resolved_photons_per_preparation'],
                     saved['mean_time_until_terminal_or_unresolved_s']], rtol=1e-10, atol=1e-10)
            arrays[f'{model}_{center:g}_explicit'] = density
            for (width, cutoff), (labels, count, averaged, mean_energy) in grouped.items():
                population = np.bincount(labels, weights=initial, minlength=len(count))
                grain_residence, grain_terminal = residence_times(averaged, population)
                statistical_flux = values*grain_residence[labels[source]]/count[labels[source]]
                statistical_density = gaussian_filter1d(np.bincount(frequency_bin,
                    weights=statistical_flux, minlength=len(grid)),
                    10/np.sqrt(8*np.log(2))/step)/step
                statistical = dict(photons=float(statistical_flux.sum()),
                    mean_terminal_arrival_s=float(grain_residence.sum()),
                    terminal_probability=float(grain_terminal.sum()),
                    emitted_energy_cm=float(statistical_flux@gaps),
                    physical_energy_balance_difference_cm=float(population@mean_energy-
                        grain_terminal@mean_energy-statistical_flux@gaps))
                ch = (grid >= 2400) & (grid <= 3400)
                narrow = (grid >= 2800) & (grid <= 3400)
                def relative_l1(mask):
                    return float(np.abs(statistical_density[mask]-density[mask]).sum()/density[mask].sum())
                records.append(dict(model=model, center_cm=center, prepared_states=prepared,
                    roots=len(energy), grain_width_cm=width, explicit_below_cm=cutoff,
                    grains=len(count), explicit=explicit,
                    statistical=statistical, CH_profile_relative_L1=relative_l1(ch),
                    CH_2800_3400_relative_L1=relative_l1(narrow),
                    CH_unit_area_TV=float(.5*np.abs(statistical_density[ch]/statistical_density[ch].sum()-
                        density[ch]/density[ch].sum()).sum()),
                    photon_profile_relative_L1=relative_l1(np.ones(len(grid), bool))))
                arrays[f'{model}_{center:g}_grain_{width:g}_cutoff_{cutoff:g}'] = statistical_density
                print(model, center, width, cutoff, records[-1]['CH_profile_relative_L1'], flush=True)
    for path, digest in hashes.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError('Postprocessing input changed')
    np.savez_compressed(args.output/'spectra.npz', **arrays)
    result = dict(reference_identity=report['reference_identity'], input_sha256=hashes,
        roots=len(energy), comparisons=records, new_electronic_jobs=0, new_rate_acquisitions=0,
        spectral_step_cm=step, fwhm_cm=10., CH_interval_cm=[2400., 3400.],
        scope='Matched instantaneous uniform energy-grain redistribution on the complete saved finite graph; fixed property partition, no global virtual-partner or force-field accuracy certificate.')
    (args.output/'report.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
