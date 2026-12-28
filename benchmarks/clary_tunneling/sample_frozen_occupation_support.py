"""Record occupations under an already qualified molecular density of states.

The resident replica-exchange owner uses the supplied, frozen log density as
its importance bias. There is no adaptation or new molecular acquisition.
The saved source DOS remains the measure; new conditional occupation counts
provide the observable needed for a changed transmission model.
"""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import subprocess
import numpy as np
from matrix_sentinel.quantum_rewl import sample_integer_windowed_wang_landau
from matrix_sentinel.occupation_regularization import radial_tangent_energies


def run(args):
    host = subprocess.check_output(['scutil', '--get', 'ComputerName'], text=True).strip()
    if host != 'Mac Studio di Vincenzo':
        raise RuntimeError('verified Mac Studio required')
    raw = pickle.loads(args.input.read_bytes())
    d = raw['input'] if 'input' in raw else raw['inputs'][0]
    model = d['model']
    meta = json.loads(args.density.read_text())
    if not meta['converged'] or not meta['measurement_complete'] or not meta['energy_range_certified']:
        raise ValueError('qualified source density required')
    rho = np.array(meta['density_of_states_by_ladder'])
    bins = rho.shape[1]
    mean = rho.mean(axis=0)
    occupied = np.flatnonzero(mean > 0)
    log_bias = np.interp(np.arange(bins), occupied, np.log(mean[occupied]))
    args.output.mkdir(parents=True, exist_ok=True)
    identity = dict(input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
                    density_sha256=hashlib.sha256(args.density.read_bytes()).hexdigest(),
                    driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    seed=args.seed, source_density_used_as_frozen_bias=True)
    path = args.output/'identity.json'
    if path.exists() and json.loads(path.read_text()) != identity:
        raise ValueError('frozen observable input identity changed')
    path.write_text(json.dumps(identity, indent=2)+'\n')
    path = args.output/'checkpoint.pickle'
    checkpoint = pickle.loads(path.read_bytes()) if path.exists() else None
    path = args.output/'occupation_measure.pickle'
    archive = pickle.loads(path.read_bytes()) if path.exists() else {}
    replicas = int(meta['ladders']*meta['windows'])

    def record(rows):
        if len(rows) % replicas:
            raise ValueError('ladder ordering in resident observations changed')
        groups = np.tile(np.repeat(np.arange(meta['ladders']), meta['windows']), len(rows)//replicas)
        unique, counts = np.unique(np.column_stack([groups, rows]), axis=0, return_counts=True)
        for row, count in zip(unique, counts):
            key = tuple(map(int, row))
            archive[key] = archive.get(key, 0)+int(count)
        return radial_tangent_energies(rows, model.fundamentals_cm, model.x_matrix_cm,
                                       eta=meta['regularization_eta'])[:, None]

    # target=1 leaves the explicitly supplied DOS frozen from initialization.
    # This records a new observable, not a claim of a fresh WL adaptation.
    sample = sample_integer_windowed_wang_landau(model.fundamentals_cm, model.x_matrix_cm,
        inverse_temperatures=1.438776877/d['T'], max_total_quanta=meta['physical_max_total_quanta'],
        energy_bins=bins, window_bins=64, ladders=meta['ladders'], overlap_fraction=.5,
        energy_max_cm=45000., regularization_eta=meta['regularization_eta'], energy_tail_tolerance=1e-5,
        adaptation_steps=0, measurement_steps=args.steps, burn_in_steps=25000,
        target_log_modification_factor=1., initial_log_density=log_bias, observable_stride=128,
        multi_quantum_move_probability=.1, observables={'occupation_support': record},
        seed=args.seed, resume=checkpoint)
    for name, value in [('checkpoint.pickle', sample.checkpoint), ('occupation_measure.pickle', archive)]:
        target = args.output/name
        temporary = target.with_suffix('.tmp')
        temporary.write_bytes(pickle.dumps(value))
        temporary.replace(target)
    if not sample.diagnostics['measurement_complete']:
        raise ValueError('incomplete frozen observable; checkpoint preserved')
    (args.output/'diagnostics.json').write_text(json.dumps(sample.diagnostics, default=lambda v:
        v.tolist() if isinstance(v, np.ndarray) else v.item(), indent=2)+'\n')
    print('FROZEN SUPPORT COMPLETE', len(archive), 'ladder/occupation records', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--density', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=1000000)
    p.add_argument('--seed', type=int, default=921108)
    run(p.parse_args())
