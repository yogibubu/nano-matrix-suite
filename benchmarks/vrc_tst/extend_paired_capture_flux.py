"""Extend independent, paired Sobol integration for a frozen one-channel capture fit."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from guide_h2s_scans_by_flux import compare_replicate_fluxes, comparison_enclosure, context, load
from matrix_core import atomic_json_write, sha256_file
from matrix_kinetics.vrc_adaptive import canonical_flux_function
from scipy.stats import qmc
from two_molecular_reactions import host_identity


def integrators(case, fields, radii, temperatures):
    host_identity()
    bound = [context(field, case, extra_radii=radii) for field in fields]
    if any(b.coordinate_id != bound[0][0].coordinate_id or r != radii
           or len(set(b.domain_partition.channel_ids)) != 1 for b, _, _, _, r in bound):
        raise ValueError('The frozen poses must bind to the same single-channel surface family')
    return [[canonical_flux_function(b.engine(m, potential_id=sha256_file(p),
                                              rotationally_invariant=True, batch_size=128),
                                     facets, temperatures)
             for facets in b.surfaces] for b, m, p, _, _ in bound]


def initialize(case, fields, radii, temperatures, power):
    global evaluate, sobol_power, temperature_count
    evaluate = integrators(case, fields, radii, temperatures)
    sobol_power = power
    temperature_count = len(temperatures)


def integrate(task):
    surface, first, last, path = task
    values = np.empty((2, last-first, temperature_count))
    for j, seed in enumerate(range(first, last)):
        poses = qmc.Sobol(6, scramble=True, seed=seed).random_base2(sobol_power)
        for k, field in enumerate(evaluate):
            values[k, j] = field[surface](poses).sum(axis=0)/len(poses)
    pending = path.with_suffix('.partial.npy')
    np.save(pending, values, allow_pickle=False)
    pending.replace(path)
    return surface, first


def run(case, fields, archives, enclosure_path, output, temperatures, total, workers,
        fresh_reference=None, seed=None):
    host = host_identity()
    identities = [[load(path/'summary.json')['identity'] for path in pair] for pair in archives]
    if bool(archives) == bool(fresh_reference) or (fresh_reference is not None and seed is None):
        raise ValueError('Provide matched archives or a reference grid and new seeds')
    baseline = identities[0][0] if identities else load(fresh_reference/'summary.json')['identity']
    keys = ('coordinate_id', 'channel_ids', 'temperatures_kelvin', 'radii_angstrom', 'power')
    first_seed = baseline['seed'] if identities else seed
    if not identities and first_seed < baseline['seed']+baseline['replicates']:
        raise ValueError('Use fresh Sobol seeds for a new comparison')
    next_seed = first_seed
    for pair in identities:
        for index, identity in enumerate(pair):
            expected = fields[index]/'demonstrated_scan_complete/model.json'
            if (identity['host'] != host or any(identity[k] != baseline[k] for k in keys)
                    or identity['model_sha256'] != sha256_file(expected)
                    or identity['seed'] != next_seed or identity['replicates'] != pair[0]['replicates']):
                raise ValueError('Existing quadrature must form consecutive matched scrambles on the frozen fields')
        next_seed += pair[0]['replicates']
    if total < next_seed-first_seed:
        raise ValueError('Keep all completed independent scrambles')
    radii, power = baseline['radii_angstrom'], baseline['power']
    output.mkdir(parents=True, exist_ok=True)
    if identities and len(temperatures) == 1:
        request = dict(host=host, archived_identities=identities, enclosure_sha256=sha256_file(enclosure_path),
                       temperature=temperatures[0], total=total)
    else:
        request = dict(host=host, archived_identities=identities, enclosure_sha256=sha256_file(enclosure_path),
                       temperatures=temperatures, total=total, first_seed=first_seed, baseline=baseline,
                       model_hashes=[sha256_file(f/'demonstrated_scan_complete/model.json') for f in fields])
    request_path = output/'request.json'
    if request_path.exists() and load(request_path) != request:
        raise ValueError('The independent extension request is frozen')
    atomic_json_write(request_path, request)
    model_identity = dict(baseline, model_sha256=sha256_file(fields[1]/'demonstrated_scan_complete/model.json'))
    enclosure = comparison_enclosure(case, fields[1], enclosure_path, model_identity)
    eligible = enclosure['eligible_surfaces']
    indices = [baseline['temperatures_kelvin'].index(t) for t in temperatures]
    archived = {}
    for surface in eligible:
        batches = []
        for pair in archives:
            with (np.load(pair[0]/f'surface_{surface:02d}.npz', allow_pickle=False) as before,
                  np.load(pair[1]/f'surface_{surface:02d}.npz', allow_pickle=False) as after):
                if not (np.array_equal(before['xyz'], after['xyz'])
                        and np.array_equal(before['owners'], after['owners'])):
                    raise ValueError('Archived paired poses differ')
                batches.append(np.array([a['replicate_flux'][:, 0][:, indices] for a in (before, after)]))
        archived[surface] = batches

    # Check that summing the native contributions reproduces the saved
    # one-channel integration, where every exposed contact belongs to it.
    check_surface = eligible[len(eligible)//2]
    models = integrators(case, fields, radii, temperatures)
    pose_check = qmc.Sobol(6, scramble=True, seed=baseline['seed']).random_base2(power)
    check = np.array([funcs[check_surface](pose_check).sum(axis=0)/len(pose_check) for funcs in models])
    if identities:
        expected = archived[check_surface][0][:, 0]
    else:
        with np.load(fresh_reference/f'surface_{check_surface:02d}.npz', allow_pickle=False) as saved:
            expected = saved['replicate_flux'][0, 0, indices]
        check = check[0]
    if not np.allclose(check, expected, rtol=1.e-12, atol=0.):
        raise ValueError('Integrated extension does not reproduce the archived native flux')

    end = first_seed + total
    tasks = [(surface, seed, min(end, seed+8), output/f'surface_{surface:02d}_{seed}.npy')
             for seed in range(next_seed, end, 8) for surface in eligible]
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize,
                             initargs=(case, fields, radii, temperatures, power)) as pool:
        for surface, seed in pool.map(integrate, [task for task in tasks if not task[3].exists()]):
            print(f'Completed surface {surface}, first seed {seed}', flush=True)
    for surface, start, stop, path in tasks:
        chunk = np.load(path, allow_pickle=False)
        if chunk.ndim == 2 and len(temperatures) == 1:
            chunk = chunk[..., None]
        if chunk.shape != (2, stop-start, len(temperatures)) or not np.isfinite(chunk).all():
            raise ValueError(f'Invalid checkpoint {path}')
        archived[surface].append(chunk)
    values = np.full((2, len(radii), total, 1, len(temperatures)), np.nan)
    for surface, batches in archived.items():
        values[:, surface, :, 0] = np.concatenate(batches, axis=1)
    result = compare_replicate_fluxes(values, dict(baseline, temperatures_kelvin=temperatures),
                                      enclosure=enclosure, check_guard=True)
    result.update(paired_scrambles=total, archived_scrambles=next_seed-first_seed,
                  first_seed=first_seed, last_seed=end-1, configurations_per_scramble=2**power)
    np.save(output/'replicate_flux.npy', values, allow_pickle=False)
    atomic_json_write(output/'comparison.json', result, allow_nan=False)
    print(result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('case', 'reference', 'candidate', 'enclosure', 'output'):
        parser.add_argument(argument, type=Path)
    parser.add_argument('--archived-pair', type=Path, nargs=2, action='append', default=[])
    parser.add_argument('--fresh-reference', type=Path)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--temperature', type=float, nargs='+', required=True)
    parser.add_argument('--total', type=int, required=True)
    parser.add_argument('--workers', type=int, required=True)
    args = parser.parse_args()
    run(args.case, (args.reference, args.candidate), args.archived_pair, args.enclosure,
        args.output, args.temperature, args.total, args.workers, args.fresh_reference, args.seed)
