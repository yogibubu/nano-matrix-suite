"""Replay the complete fundamental-band comparison on archived quartic references."""
import argparse
from functools import reduce
import json
from pathlib import Path

import numpy as np

from compare_formamide_full_field_lam_treatments import (
    LAM, PDVCI, PrunedSineMoments, coefficient_memory_policy, field_operators,
    fixed_solve, load_reference, prepare_reference, require_compute_host, sha, small_modes,
)
from check_formamide_nh_lam import IR_TRANSITION_FACTOR
from matrix_pdvci.recycled_roots import assign_roots_by_overlap_and_character, embedded_root_overlaps


def mode_probes(field, archive, lam, dimensions):
    """Apply each GVPT2 normal coordinate to the bare product vacuum."""
    sam = small_modes(lam)
    vacuum = (0,) * (len(sam) + 1)
    _, force, kinetic, _, hybrid = field_operators(field, lam)
    _, _, _, _, normal = field_operators(field, ())
    normal_from_local = np.linalg.solve(normal, hybrid)[np.ix_(lam, lam)]
    with np.load(archive / 'lam_pruned_dvr.npz') as data:
        basis, bounds, vectors = data['shape'], data['bounds'], data['vectors']
    if vectors.shape[1] != dimensions:
        raise ValueError('DVR vectors disagree with coefficient archive')
    # Restore the same 1D functions and phases that defined the saved product basis.
    axes = [PrunedSineMoments(force, kinetic, (int(n),), (bound,), 1, (i,)).axis[0]
            for n, bound, i in zip(basis, bounds, lam, strict=True)]
    projected = []
    for i, (x, u, _) in enumerate(axes):
        matrices = [np.eye(int(n)) for n in basis]
        matrices[i] = u.T @ (x[:, None] * u)
        projected.append(vectors[:, 1:].T @ (reduce(np.kron, matrices) @ vectors[:, 0]))
    probes = {}
    for mode, column in zip(lam, normal_from_local @ projected, strict=True):
        column /= np.linalg.norm(column)
        probes[mode] = { (i, *vacuum[1:]): float(v) for i, v in enumerate(column, 1) }
    for mode in sam:
        state = tuple(int(i == sam.index(mode) + 1) for i in range(len(vacuum)))
        probes[mode] = {state: 1.}
    return vacuum, [probes[i] for i in range(12)]


def compare(root, name, lam, thresholds, prepared=None):
    source = root / name
    field = root / 'common_curvilinear_field.npz'
    ref, provenance = prepared if prepared is not None else load_reference(
        source / 'reference', properties=('mu0', 'mu1', 'mu2'))
    if sha(field) != provenance['field_sha256'] or tuple(provenance.get('lam_indices', LAM)) != lam:
        raise ValueError('Reference field or coordinate mismatch')
    vacuum, probes = mode_probes(field, source, lam, provenance['keep'])
    seeds = [vacuum]
    for probe in probes:
        cutoff = .1 * max(abs(value)**2 for value in probe.values())
        seeds.extend(state for state, value in probe.items() if abs(value)**2 >= cutoff)
    seeds = tuple(dict.fromkeys(seeds))
    previous = None
    rows = []
    for threshold in thresholds:
        solver = PDVCI(ref, seeds, promoted_contact_pairs=(), resonance_expansion='targeted',
                       resonance_seed_states=seeds, resonance_membership_threshold=threshold,
                       resonance_coupling_tolerance_cm=1e-8, max_states=256)
        result = fixed_solve(ref, solver.states)
        ground = int(np.argmax(abs(result.vectors[result.states.index(vacuum)])**2))
        if ground != 0:
            raise ArithmeticError('The followed vacuum is not the lowest root')
        excited = np.arange(1, len(result.states))
        coordinate = np.array([[p.get(state, 0.) for state in result.states] for p in probes])
        character = abs(coordinate @ result.vectors[:, excited])**2
        overlaps = None
        if previous is not None:
            old, roots = previous
            overlaps = embedded_root_overlaps(old.states, old.vectors[:, roots], result.states,
                                              result.vectors[:, excited])
        ids, assignment = assign_roots_by_overlap_and_character(character, overlaps,
                                                                minimum_relative_character=.5)
        roots = excited[ids]
        energies = result.energies_cm[excited] - result.energies_cm[ground]
        moments = np.array([result.transition_moments(f'mu{i}', bra_roots=(ground,), ket_roots=excited)[0]
                            for i in range(3)])
        strengths = IR_TRANSITION_FACTOR * energies * np.sum(abs(moments)**2, axis=0)
        bands = []
        for mode, index in enumerate(ids):
            share = character[mode]
            components = [dict(origin_cm=float(energies[j]), intensity_km_mol=float(strengths[j]),
                               probe_weight=float(share[j]), root=int(excited[j]))
                          for j in np.flip(np.argsort(share)) if share[j] >= .10 * max(share)]
            bands.append(dict(mode=mode+1, origin_cm=float(energies[index]),
                              intensity_km_mol=float(strengths[index]), probe_weight=float(share[index]),
                              root=int(roots[mode]), components=components))
        row = dict(threshold=threshold, products=len(solver.states), assignment=assignment, bands=bands)
        print(name, threshold, len(solver.states),
              [(b['mode'], round(b['origin_cm'], 3), round(b['intensity_km_mol'], 4),
                round(b['probe_weight'], 3)) for b in bands], flush=True)
        previous = result, roots
        rows.append(row)
    return dict(provenance=provenance, resonance_window_cm=ref.resonance_window_cm,
                seed_states=seeds, rows=rows)


def compare_pair(root, added_mode, shape, keep, thresholds):
    host = require_compute_host()
    lam = (0, added_mode)
    name = f"wagging_pair_{added_mode}_{'x'.join(map(str, shape))}_keep{keep}"
    out = root / name
    with coefficient_memory_policy(10 * 1024**3):
        prepared = prepare_reference(root, out, shape, 1., keep, lam)
        run = compare(root, name, lam, thresholds, prepared=prepared)
    (out / 'comparison.json').write_text(
        json.dumps(dict(host=host, promotions=0, **run), indent=2) + '\n')


def main(root, thresholds):
    host = require_compute_host()
    cases = (('wagging16', 'nh_full_field_dvr_mode0_16', (0,)),
             ('wagging20', 'nh_full_field_dvr_mode0_20', (0,)),
             ('coupled48', 'nh_full_field_pruned48_grid', LAM),
             ('coupled48_coarse', 'nh_full_field_pruned48_primary', LAM))
    out = root / 'nh_full_field_pruned48_grid' / 'wagging_all_fundamentals'
    out.mkdir(exist_ok=True)
    runs = {}
    for label, directory, lam in cases:
        path = out / (label + '.json')
        if path.exists():
            run = json.loads(path.read_text())
            if ([row['threshold'] for row in run['rows']] == list(thresholds)
                    and run['provenance']['field_sha256'] == sha(root / 'common_curvilinear_field.npz')):
                runs[label] = run
                continue
        with coefficient_memory_policy(10 * 1024**3):
            run = compare(root, directory, lam, thresholds)
        path.write_text(json.dumps(run, indent=2) + '\n')
        runs[label] = run
    (out / 'comparison.json').write_text(
        json.dumps(dict(host=host, promotions=0, runs=runs), indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--thresholds', nargs='+', type=float, default=(.025, .003125, .0015625, .00078125, .000390625))
    parser.add_argument('--add-to-wagging', type=int, choices=LAM[1:])
    parser.add_argument('--shape', type=int, nargs=2)
    parser.add_argument('--keep', type=int, default=48)
    args = parser.parse_args()
    if args.add_to_wagging is None:
        main(args.root, args.thresholds)
    else:
        if args.shape is None or min(args.shape) < 1 or not 0 < args.keep <= np.prod(args.shape):
            parser.error('Provide two positive basis sizes and a valid retained-state count')
        compare_pair(args.root, args.add_to_wagging, tuple(args.shape), args.keep, args.thresholds)
