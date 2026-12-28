"""Check zero or one explicit promotion against saved perturbative polyads."""
import argparse
import json
from pathlib import Path

import numpy as np

from matrix_pdvci.algebraic import PDVCI
from matrix_pdvci.recycled_roots import (
    assign_roots_by_overlap_and_character,
    embedded_root_overlaps,
)
from matrix_pdvci.vp2td_input import load_reference


def target_roots(result, targets, previous=None):
    ground = int(np.argmax(abs(result.vectors[result.states.index(targets[0])]) ** 2))
    if ground != 0:
        raise ArithmeticError('The followed vacuum is not the lowest root')
    excited = np.arange(1, len(result.energies_cm))
    weights = np.array([
        abs(result.transition_moments(f'character{i}', bra_roots=(ground,), ket_roots=excited)[0]) ** 2
        for i in range(len(targets) - 1)
    ])
    overlaps = None
    if previous is not None:
        old, roots = previous
        overlaps = embedded_root_overlaps(old.states, old.vectors[:, roots],
                                          result.states, result.vectors[:, excited])
    assignment, diagnostics = assign_roots_by_overlap_and_character(
        weights, overlaps, minimum_relative_character=.5)
    roots = excited[assignment]
    origins = result.energies_cm[roots] - result.energies_cm[ground]
    amplitudes = np.array([
        result.transition_moments(f'mu{i}', bra_roots=(ground,), ket_roots=roots)[0]
        for i in range(3)
    ])
    intensities = 16.194107547 * origins * np.sum(abs(amplitudes) ** 2, axis=0)
    return roots, dict(roots=roots.tolist(), origins_cm=origins.tolist(),
                       intensities_km_mol=intensities.tolist(), assignment=diagnostics)


def baseline_error(solver, result):
    h = sum(solver._project(p) for p in solver.reference.transformed.components)
    matrix_error = np.max(abs((h - sum(result.hamiltonian_grades)).data), initial=0.)
    moment_error = 0.
    for i in range(3):
        name = f'mu{i}'
        mu = sum(solver._project(p) for p in solver.reference.properties[name].components)
        expected = result.vectors[:, :1].conj().T @ (mu @ result.vectors)
        actual = result.transition_moments(name, bra_roots=(0,))
        moment_error = max(moment_error, np.max(abs(actual - expected), initial=0.))
    if matrix_error > 1e-10 or moment_error > 1e-10:
        raise ArithmeticError('Zero promotions changed the saved Hamiltonian or dipoles')
    return dict(hamiltonian_max_difference_cm=float(matrix_error),
                transition_amplitude_max_difference_au=float(moment_error))


def select_contact(solver, result, roots, minimum_generator):
    # The saved generator already contains the perturbative denominators.
    # Rank only contacts in the retained block, excluding the vacuum.
    ref = solver.reference
    first = solver._project(ref.generator_first).toarray()
    second = solver._project(ref.generator_second).toarray()
    mixing = np.maximum(abs(first), abs(second))
    weights = abs(result.vectors[:, roots]) ** 2
    left, right = np.triu_indices(len(solver.states), k=1)
    relevant = np.max(weights[left] + weights[right], axis=1)
    first_sam = ref.state_dimension - len(ref.frequencies_cm)
    stretches = tuple(first_sam + i for i in getattr(ref, 'protected_stretch_modes', ()))
    allowed = np.array([any(state) and all(state[i] <= 1 for i in stretches)
                        for state in solver.states])
    eligible = ((mixing[left, right] >= minimum_generator) & (relevant >= .5)
                & allowed[left] & allowed[right])
    candidates = np.flatnonzero(eligible)
    if not candidates.size:
        return None
    best = candidates[np.argmax((mixing[left, right] * relevant)[candidates])]
    i, j = left[best], right[best]
    return dict(products=(solver.states[i], solver.states[j]),
                generator_magnitude=float(mixing[i, j]),
                maximum_target_weight=float(relevant[best]),
                eligible_contacts=int(candidates.size))


def check(reference, local_targets, output, minimum_generator):
    from full_metric_benchmark_common import require_compute_host

    require_compute_host()
    print('LOADING_REFERENCE', reference, flush=True)
    ref, _ = load_reference(reference)
    sam_count = len(ref.frequencies_cm)
    local_count = ref.state_dimension - sam_count
    if local_count not in (0, 1) or (local_targets > 0) != (local_count == 1):
        raise ValueError('Expected a pure SAM reference or one contracted DVR factor')
    vacuum = (0,) * ref.state_dimension
    # Choose distinct local products from the actual coordinate transition
    # operators. Coupled DVR states ordered by energy need not correspond
    # to different fundamental motions.
    columns = [ref.bare_properties[f'character{i}'].zero.connected_column(vacuum)
               for i in range(local_targets + sam_count)]
    candidates = tuple(sorted(set().union(*(column.keys() for column in columns)) - {vacuum}))
    weights = np.array([[abs(column.get(state, 0.)) ** 2 for state in candidates]
                        for column in columns])
    chosen, seed_assignment = assign_roots_by_overlap_and_character(weights)
    targets = (vacuum, *(candidates[i] for i in chosen))
    print('REFERENCE_SEEDS', len(candidates), len(targets), flush=True)
    options = dict(resonance_coupling_tolerance_cm=1e-8, resonance_membership_threshold=.1,
                   resonance_expansion='targeted', resonance_seed_states=targets,
                   max_states=256)
    solver = PDVCI(ref, targets, promoted_contact_pairs=(), **options)
    baseline = solver.solve(roots=len(solver.states))
    roots, lines = target_roots(baseline, targets)
    report = dict(reference=str(reference), reference_signature=ref.partition_signature,
                  products=solver.states, seeds=targets, seed_assignment=seed_assignment,
                  baseline=lines, baseline_audit=baseline_error(solver, baseline),
                  thresholds=dict(retained_resonance_mixing=.1, promotion_generator=minimum_generator),
                  baseline_external_state_sums=baseline.diagnostics['external_state_sums'])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n')
    print('BASELINE', len(roots), len(solver.states), report['baseline_audit'], flush=True)
    contact = select_contact(solver, baseline, roots, minimum_generator)
    report['single_contact_trial'] = contact
    if contact is not None:
        refined = PDVCI(ref, solver.states, promoted_contact_pairs=(contact['products'],), **options)
        if refined.states != baseline.states:
            raise ArithmeticError('The contact test changed the perturbative polyad')
        result = refined.solve(roots=len(refined.states))
        _, refined_lines = target_roots(result, targets, (baseline, roots))
        contact['lines'] = refined_lines
        contact['external_state_sums'] = result.diagnostics['external_state_sums']
        contact['max_frequency_change_cm'] = float(np.max(abs(
            np.asarray(refined_lines['origins_cm']) - lines['origins_cm'])))
        contact['max_intensity_change_km_mol'] = float(np.max(abs(
            np.asarray(refined_lines['intensities_km_mol']) - lines['intensities_km_mol'])))
    output.write_text(json.dumps(report, indent=2) + '\n')
    print('CHECK_COMPLETE', output, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--local-targets', type=int, default=0)
    parser.add_argument('--minimum-generator', type=float, default=.25)
    args = parser.parse_args()
    check(args.reference, args.local_targets, args.output, args.minimum_generator)
