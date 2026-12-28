"""Continue a cascade by acquiring complete columns of one frozen ranked operator."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
from time import monotonic

import numpy as np

from complete_fixed_ranked_column import atomic, save, sha
from replay_verified_cascade import propagate


def read(path):
    return json.loads(path.read_text())


def load_column(folder, source, identity, energies, partners, receipt_path=None):
    path = folder / f'source_{source:06d}.npz'
    receipt = read(receipt_path or folder / 'verification.json')
    if (not receipt['complete'] or receipt['source'] != source
            or receipt['identity'] != identity or receipt['states'] != len(energies)
            or receipt['partners'] != partners or receipt['column_sha256'] != sha(path)):
        raise ValueError('Column receipt does not match the fixed checkpoint')
    with np.load(path) as z:
        if (str(z['identity']) != identity or int(z['source']) != source
                or int(z['ranked_partners']) != partners):
            raise ValueError('Column is for a different fixed reference')
        lower, rates = z['lower'], z['rates']
        np.testing.assert_array_equal(lower, np.flatnonzero(energies < energies[source]))
        np.testing.assert_array_equal(z['frequency_cm'], energies[source] - energies[lower])
        if rates.shape != (2, len(lower)) or np.any(rates < 0) or not np.isfinite(rates).all():
            raise ValueError('Invalid rates in completed column')
        np.testing.assert_allclose(rates.sum(1), receipt['total_rates_s_inverse'], rtol=1e-13)
        allowance = z['rate_error_allowance_s_inverse']
        if (allowance.shape != rates.shape or not np.all(np.isfinite(allowance))
                or np.any(allowance < 0)
                or np.any(allowance > np.maximum(1e-10, 1e-6 * rates))):
            raise ValueError('Column is missing numerical rate coverage')
    return (lower, rates), receipt


def additional_column_lower_bound(frontier, energies, initial_energy, target):
    # Unprocessed first-hit mass already at a source cannot disappear until that
    # source is acquired. Even perfect terminal branching cannot beat this bound.
    required = 0
    for weights in np.concatenate((frontier, frontier * energies / initial_energy)):
        ordered = np.sort(weights)[::-1]
        remaining = np.cumsum(ordered[::-1])[::-1]
        required = max(required, int(np.count_nonzero(remaining >= target)))
    return required


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('column-command', 'seed', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--seed-receipt', type=Path)
    parser.add_argument('--target', default=.005, type=float)
    args = parser.parse_args()
    if socket.gethostname() != 'oracle.sns.it':
        raise RuntimeError('Verified Oracle required')
    if not 0 < args.target < 1:
        raise ValueError('Fractional coverage target required')
    command = read(args.column_command)
    model = Path(command[command.index('--model') + 1])
    partners = int(command[command.index('--partners') + 1])
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / 'owner.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with np.load(model / 'reference.npz') as z:
        energies, identity = z['energies_cm'], str(z['identity'])
    with np.load(model / 'preparation.npz') as z:
        if str(z['identity']) != identity:
            raise ValueError('Preparation belongs to a different reference')
        initial, edges = z['initial_population'], z['frequency_edges_cm']
        np.testing.assert_array_equal(z['energies_cm'], energies)
    if np.any(initial < 0) or not np.isfinite(initial).all() or not np.isclose(initial.sum(), 1):
        raise ValueError('Invalid initial population')
    initial_energy = initial @ energies
    seed_receipt = args.seed_receipt or args.seed / 'verification.json'
    seed_source = read(seed_receipt)['source']
    seed, _ = load_column(args.seed, seed_source, identity, energies, partners, seed_receipt)
    acquired = {seed_source: seed}
    fingerprints = {str(path.resolve()): sha(path) for path in (
        args.column_command, Path(command[3]), model / 'preparation.npz',
        seed_receipt, Path(__file__))}
    provenance = dict(identity=identity, partners=partners, target=args.target, files=fingerprints)
    inputs = output / 'inputs.json'
    if inputs.exists() and read(inputs) != provenance:
        raise ValueError('Cannot resume with different fixed inputs')
    atomic(inputs, provenance)
    history_path = output / 'history.json'
    history = read(history_path) if history_path.exists() else []
    columns = output / 'columns'
    columns.mkdir(exist_ok=True)
    for folder in sorted(columns.glob('source_*')):
        if (folder / 'verification.json').is_file():
            source = int(folder.name.removeprefix('source_'))
            acquired[source] = load_column(folder, source, identity, energies, partners)[0]
    history = [row for row in history if row['source'] in acquired]
    while True:
        result = propagate(energies, initial, acquired, edges)
        frontier = result['frontier']
        probability = frontier.sum(1)
        energy_fraction = frontier @ energies / initial_energy
        metrics = dict(identity=identity, states=len(energies), partners=partners,
            completed_columns=len(acquired), unresolved_probability=probability.tolist(),
            unresolved_energy_fraction=energy_fraction.tolist(), target=args.target,
            additional_columns_at_least=additional_column_lower_bound(
                frontier, energies, initial_energy, args.target))
        if history:
            history[-1].update(unresolved_probability=probability.tolist(),
                               unresolved_energy_fraction=energy_fraction.tolist())
            atomic(history_path, history)
        save(output / 'cascade.npz', identity=identity, energies_cm=energies, initial_population=initial,
             frequency_edges_cm=edges, acquired_sources=np.array(sorted(acquired)),
             **{name: result[name] for name in ('frontier', 'terminal', 'visits', 'photon_yields',
                                                'emitted_energy_histogram_cm')})
        if max(probability.max(), energy_fraction.max()) < args.target:
            status = dict(phase='fixed-ranked-cascade-verified', **metrics, summary=result['summary'])
            atomic(output / 'status.json', status)
            print(json.dumps(status), flush=True)
            return
        weights = np.concatenate((frontier[probability >= args.target],
            (frontier * energies / initial_energy)[energy_fraction >= args.target]))
        scores = weights.max(0)
        source = int(scores.argmax())
        partial = [folder for folder in columns.glob('source_*')
                   if not (folder / 'verification.json').is_file()]
        if partial:
            if len(partial) != 1:
                raise ValueError('Multiple incomplete columns require a restart decision')
            source = int(partial[0].name.removeprefix('source_'))
        status = dict(phase='acquiring', **metrics, source=source,
                      source_energy_cm=float(energies[source]), first_hit=frontier[:, source].tolist())
        atomic(output / 'status.json', status)
        print(json.dumps(status), flush=True)
        folder = columns / f'source_{source:06d}'
        worker = command.copy()
        worker[worker.index('--output') + 1] = str(folder)
        worker.extend(('--source', str(source)))
        start = monotonic()
        with (columns / f'{folder.name}.log').open('a') as log:
            subprocess.run(worker, check=True, stdout=log, stderr=subprocess.STDOUT,
                           env={**os.environ, 'OPENBLAS_NUM_THREADS': '1'})
        if not (folder / 'verification.json').is_file():
            atomic(output / 'status.json', dict(status, phase='column-time-budget-checkpoint'))
            return
        acquired[source], receipt = load_column(folder, source, identity, energies, partners)
        history.append(dict(source=source, wall_seconds=monotonic() - start,
                            pairs=receipt['baseline_pairs'], channels=receipt['channels']))
        atomic(history_path, history)


if __name__ == '__main__':
    main()
