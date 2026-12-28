"""Measure a conservative capture refit with independently integrated control fluxes."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import qmc, t

from guide_h2s_scans_by_flux import context, load, sample_surface
from matrix_core import atomic_json_write, sha256_file
from matrix_kinetics.capture_pes import EnvelopedHermiteResidual
from matrix_kinetics.capture_scan_patch import ScanCompletedPairInteraction
from two_molecular_reactions import host_identity


def half_width(values, correction=None):
    variance = values.var(axis=0, ddof=1) / len(values)
    degrees = len(values) - 1
    if correction is not None:
        variance += correction.var(axis=0, ddof=1) / len(correction)
        degrees = min(degrees, len(correction) - 1)
    return t.ppf(.975, degrees) * np.sqrt(variance)


def aggregate(weights, owners, count):
    """Report the union and the two exclusive, symmetry-related contact sectors."""
    return np.vstack((weights.sum(axis=0), weights[owners == 0].sum(axis=0),
                      weights[owners == 1].sum(axis=0))) / count


def compare(case, parent, fit, paired, reference, enclosure_file, workers):
    host = host_identity()
    paired_id, reference_id = (load(path / 'request.json') for path in (paired, reference))
    for key in ('coordinate_id', 'channel_ids', 'temperatures_kelvin', 'power', 'replicates'):
        if paired_id[key] != reference_id[key]:
            raise ValueError(f'Archived quadrature differs in {key}')
    reps, power = paired_id['replicates'], paired_id['power']
    starts = paired_id['seed'], reference_id['seed']
    seeds = [set(range(start, start + reps)) for start in starts]
    if seeds[0] & seeds[1]:
        raise ValueError('The reference integral and the paired correction must be independent')

    radii = paired_id['radii_angstrom']
    enclosure = load(enclosure_file)['enclosure']
    indices = enclosure['eligible_surfaces']
    binding, earlier, model_path, _, binding_radii = context(parent, case, extra_radii=radii)
    baseline_id = sha256_file(model_path)
    fit_record = load(fit / 'fit.json')
    if not (baseline_id == paired_id['model_sha256'] == reference_id['model_sha256']
            == fit_record['source_model_sha256'] and binding.coordinate_id == paired_id['coordinate_id']
            and fit_record['model_sha256'] == sha256_file(fit / 'model.json')):
        raise ValueError('The completed field and reuse archives refer to different models')
    if len(paired_id['channel_ids']) != 1 or any(len(surface) != 2 for surface in binding.surfaces):
        raise ValueError('Expected the H2S abstraction channel and its two contact facets')
    engine = binding.engine(earlier, potential_id=baseline_id, rotationally_invariant=True, batch_size=128)
    increment = EnvelopedHermiteResidual.from_dict(load(fit / 'increment.json'))
    updated = ScanCompletedPairInteraction.from_dict(load(fit / 'model.json'))
    temperatures = np.asarray(paired_id['temperatures_kelvin'])
    beta = 1. / (3.166811563e-6 * temperatures)

    def evaluate_surface(index):
        radius = radii[index]
        surface = binding_radii.index(radius)
        independent_index = reference_id['radii_angstrom'].index(radius)
        ap = paired / f'surface_{index:02d}.npz'
        ar = reference / f'surface_{independent_index:02d}.npz'
        checkpoint = fit / f'flux_{index:02d}.json'
        hashes = dict(fitted=fit_record['model_sha256'], increment=sha256_file(fit / 'increment.json'),
                      paired=sha256_file(ap), reference=sha256_file(ar))
        if checkpoint.is_file():
            saved = load(checkpoint)
            if saved['inputs'] != hashes:
                raise ValueError('Flux checkpoint does not match the saved inputs')
            return saved
        start = perf_counter()
        base, correction, paired_baseline = [], [], []
        min_energy_change, max_energy_change = np.inf, -np.inf
        for archive, seed, use_increment in ((ar, starts[1], False), (ap, starts[0], True)):
            offset = 0
            with np.load(archive, allow_pickle=False) as data:
                for rep in range(reps):
                    points = qmc.Sobol(6, scramble=True, seed=seed + rep).random_base2(power)
                    active, xyz, owners = sample_surface(binding, engine, surface, points)
                    sl = slice(offset, offset + len(active))
                    np.testing.assert_allclose(xyz, data['xyz'][sl], atol=2.e-10, rtol=0.)
                    np.testing.assert_array_equal(owners, data['owners'][sl])
                    weights = data['contributions'][sl]
                    original = aggregate(weights, owners, len(points))
                    np.testing.assert_allclose(original[0], data['replicate_flux'][rep, 0],
                                               rtol=1.e-12, atol=0.)
                    if use_increment:
                        energy = np.concatenate([
                            increment.energy_values(earlier.parent.chart.features(xyz[first:first + 128]))
                            for first in range(0, len(xyz), 128)])
                        if rep == 0:
                            check = slice(0, min(len(xyz), 64))
                            np.testing.assert_allclose(updated(xyz[check]) - earlier(xyz[check]),
                                                       energy[check], atol=2.e-10, rtol=0.)
                        change = weights * np.expm1(-energy[:, None] * beta)
                        correction.append(aggregate(change, owners, len(points)))
                        paired_baseline.append(original)
                        min_energy_change = min(min_energy_change, float(energy.min()))
                        max_energy_change = max(max_energy_change, float(energy.max()))
                    else:
                        base.append(original)
                    offset += len(active)
                if offset != len(data['xyz']):
                    raise ValueError('Incomplete archived surface reconstruction')
        report = dict(radius_angstrom=radius, index=index, inputs=hashes, reference=np.asarray(base).tolist(),
                      paired_reference=np.asarray(paired_baseline).tolist(),
                      paired_correction=np.asarray(correction).tolist(),
                      energy_change_hartree=[min_energy_change, max_energy_change],
                      elapsed_seconds=perf_counter() - start)
        atomic_json_write(checkpoint, report, allow_nan=False)
        print(f'{radius:.4f} A: {reps} paired scrambles saved', flush=True)
        return load(checkpoint)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(evaluate_surface, indices))
    base = np.array([s['reference'] for s in results])
    delta = np.array([s['paired_correction'] for s in results])
    old = base.mean(axis=1)
    new = old + delta.mean(axis=1)
    if np.any(new <= 0):
        raise ValueError('Nonpositive control-variate flux estimate')
    labels = ['total', 'first S-H contact', 'second S-H contact']
    surfaces, minima = [], []
    for pos, result in enumerate(results):
        for contact, label in enumerate(labels):
            for j, temp in enumerate(temperatures):
                b, d = base[pos, :, contact, j], delta[pos, :, contact, j]
                surfaces.append(dict(radius_angstrom=result['radius_angstrom'], channel=label,
                    temperature_kelvin=float(temp), previous_flux=float(b.mean()),
                    refitted_flux=float(b.mean() + d.mean()), relative_change=float(d.mean() / b.mean()),
                    paired_95_half_width=float(half_width(d) / b.mean()),
                    refitted_95_half_width=float(half_width(b, d) / (b.mean() + d.mean())),
                    pose_energy_change_hartree=result['energy_change_hartree']))
    for j, temp in enumerate(temperatures):
        prior_index = old[:, 0, j].argmin()
        order = np.argsort(new[:, 0, j])
        first, second = order[:2]
        changed = first != prior_index
        difference = new[first, 0, j] - old[prior_index, 0, j]
        b_gap = base[second, :, 0, j] - base[first, :, 0, j]
        d_gap = delta[second, :, 0, j] - delta[first, :, 0, j]
        half = (half_width(base[first, :, 0, j] - base[prior_index, :, 0, j],
                           delta[first, :, 0, j]) if changed else half_width(delta[first, :, 0, j]))
        minima.append(dict(temperature_kelvin=float(temp),
            previous_radius_angstrom=results[prior_index]['radius_angstrom'],
            refitted_radius_angstrom=results[first]['radius_angstrom'],
            previous_flux=float(old[prior_index, 0, j]), refitted_flux=float(new[first, 0, j]),
            relative_change=float(difference / old[prior_index, 0, j]),
            relative_change_95_half_width=float(half / old[prior_index, 0, j]),
            refitted_flux_95_half_width=float(half_width(base[first, :, 0, j], delta[first, :, 0, j])),
            runner_up_angstrom=results[second]['radius_angstrom'],
            runner_up_gap=float(b_gap.mean() + d_gap.mean()),
            runner_up_gap_95_half_width=float(half_width(b_gap, d_gap))))
    summary = dict(host=host, model_sha256=fit_record['model_sha256'], independent_seeds=starts,
                   power=power, replicates=reps, minima=minima, surfaces=surfaces)
    atomic_json_write(fit / 'flux_comparison.json', summary, allow_nan=False)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('case', 'parent', 'fit', 'paired', 'reference', 'enclosure'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    compare(args.case, args.parent, args.fit, args.paired, args.reference, args.enclosure, args.workers)
