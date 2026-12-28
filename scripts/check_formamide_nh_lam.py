"""Matched N-H coupling control on the archived 48-state three-LAM model."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from full_metric_benchmark_common import require_compute_host
from matrix_pdvci import load_mode_archive
from matrix_pdvci.algebraic import PDVCI
from matrix_pdvci.product_algebraic import (
    _product_resonance_split, contract_product_polynomial, product_coordinate_terms,
    update_product_reference,
)
from matrix_pdvci.recycled_roots import assign_roots_by_overlap_and_character, embedded_root_overlaps
from matrix_pdvci.runtime import coefficient_memory_policy
from matrix_pdvci.vp2td_input import load_reference
from matrix_trinity.gvpt2_spectroscopy import IR_TRANSITION_FACTOR

LAM = (5, 6, 7)
SAM = (0, 1, 2, 3, 4, 8, 9, 10, 11)
NH = (3, 4)
PROPERTIES = ('mu0', 'mu1', 'mu2', 'character10', 'character11')


def json_file(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def potential_terms(rows):
    for row in rows:
        local = []
        normal = []
        for i, count in Counter(row['indices']).items():
            if i in LAM:
                local.append((LAM.index(i), 'q' if count == 1 else '_'.join('q' * count)))
            else:
                normal.append((SAM.index(i), 'q' if count == 1 else '_'.join('q' * count)))
        yield row['coefficient_cm'], tuple(local), tuple(normal)


def mixed_nh(term):
    _, finite, small = term
    return bool(finite) and any(SAM[i] in NH for i, _ in small)


def switched_reference(root, on):
    matched = root / 'shared_gradient_local_LAM_start/coupled_matched'
    metadata = json_file(matched / 'model_identity.json')
    kinetic_dir = root / 'complete_kinetic_quadratic/K48'
    kinetic_path, = kinetic_dir.glob('complete_reference_*.npz')
    base, provenance = load_reference(kinetic_path, properties=PROPERTIES)
    archived_digest = metadata['saved_reference_sha256']
    digests = {sha(kinetic_path / 'reference.json')}
    if (kinetic_dir / 'model_identity.json').exists():
        digests.add(sha(kinetic_dir / 'model_identity.json'))
    if archived_digest not in digests:
        raise ValueError('Saved kinetic stage does not match the shared-gradient reference')
    if on.lam_energies_cm != base.lam_energies_cm or len(on.lam_energies_cm) != 48:
        raise ValueError('Expected the same frozen 48-state DVR')
    if on.frequencies_cm != base.frequencies_cm:
        raise ValueError('Mismatched small-amplitude reference')
    audit = provenance['mixed_increment']
    cache = Path(audit['coupled_DVR_cache'])
    with np.load(cache) as dvr:
        rotation = dvr['vectors'][:, :48]
        np.testing.assert_allclose(dvr['energies_cm'][:48], on.lam_energies_cm, atol=1e-10, rtol=0)
    modes = tuple(load_mode_archive(Path(row['mode_archive'])) for row in
                  json_file(root / 'harmonic_baseline/LAM_contraction.json')['cases'])
    contractions = {}

    def product(terms):
        return product_coordinate_terms(base.frequencies_cm, modes, terms)

    def project(polynomial):
        return contract_product_polynomial(polynomial, rotation, workspace=contractions)

    raw = json_file(kinetic_dir / 'acquired_operator_terms.json')
    diagonal = product(raw['diagonal_first'])
    _, diagonal_generator = _product_resonance_split(
        diagonal, base.frequencies_cm, tuple(tuple(mode.energies_cm) for mode in modes),
        base.resonance_window_cm)
    diagonal_generator = project(diagonal_generator)
    k1_terms = tuple(term for term in raw['first'] if mixed_nh(term))
    k2_terms = tuple(term for term in raw['second'] if mixed_nh(term))
    k1 = project(product(k1_terms))
    k2 = project(product(k2_terms)) + k1.commutator(diagonal_generator)
    potential = tuple(potential_terms(metadata['field_families']))
    p_on = project(product(potential))
    p_removed = project(product(tuple(term for term in potential if mixed_nh(term))))
    p_off = p_on - p_removed
    p2_removed = p_removed.commutator(diagonal_generator)
    expected_deltas = k1 + p_removed, k2 + p2_removed
    print('SWITCH_TERMS', len(k1_terms), len(k2_terms), sum(map(mixed_nh, potential)), flush=True)

    # Keep the original two perturbative preparation stages and their
    # different resonance windows. Mask physical terms before normal order
    # so vacuum contractions of the removed terms are removed as well.
    base_off = update_product_reference(base, -1. * k1, -1. * k2)
    print('KINETIC_CONTROL_READY', flush=True)
    off = update_product_reference(base_off, p_off, p_off.commutator(diagonal_generator),
                                   increment_resonance_window_cm=on.resonance_window_cm)
    print('POTENTIAL_CONTROL_READY', flush=True)
    metadata = dict(kinetic_first_terms=len(k1_terms), kinetic_second_terms=len(k2_terms),
                    potential_terms=sum(map(mixed_nh, potential)), dvr_sha256=sha(cache),
                    kinetic_source=archived_digest, field_source=metadata['input_sha256'])
    return off, expected_deltas, metadata


def labels(result, vacuum, previous=None):
    ground = int(np.argmax(abs(result.vectors[result.states.index(vacuum)])**2))
    if ground != 0:
        raise ArithmeticError('The followed vacuum is not the lowest root in the target block')
    excited = np.arange(1, len(result.states))
    weights = np.array([abs(result.transition_moments(name, bra_roots=(ground,), ket_roots=excited)[0])**2
                        for name in PROPERTIES[3:]])
    overlap = None
    if previous is not None:
        old, roots = previous
        overlap = embedded_root_overlaps(old.states, old.vectors[:, roots],
                                         result.states, result.vectors[:, excited])
    ids, assignment = assign_roots_by_overlap_and_character(weights, overlap, minimum_relative_character=.5)
    roots = excited[ids]
    if len(set(roots)) != 2:
        raise ArithmeticError('The N-H labels were not assigned to distinct roots')
    energies = result.energies_cm[roots] - result.energies_cm[ground]
    moments = np.array([result.transition_moments(name, bra_roots=(ground,), ket_roots=roots)[0]
                        for name in PROPERTIES[:3]])
    strengths = IR_TRANSITION_FACTOR * energies * np.sum(abs(moments)**2, axis=0)
    return roots, dict(origins_cm=energies.tolist(), intensities_km_mol=strengths.tolist(),
                       roots=roots.tolist(), assignment=assignment)


def candidate(reference, result, roots):
    s1 = reference.generator_first
    s2 = reference.generator_second
    stretches = reference.protected_stretch_modes
    nh = tuple(SAM.index(i) + 1 for i in NH)
    weights = np.max(abs(result.vectors[:, roots])**2, axis=1)
    candidates = {}
    for state, weight in zip(result.states, weights, strict=True):
        if not any(state) or weight < .1:
            continue
        first, second = s1.connected_column(state), s2.connected_column(state)
        for other in first.keys() | second.keys():
            if (state[0] == other[0] or not any(state[i] != other[i] for i in nh)
                    or any(other[1 + i] > 1 for i in stretches)):
                continue
            magnitude = max(abs(first.get(other, 0.)), abs(second.get(other, 0.)))
            if magnitude >= .1:
                pair = tuple(sorted((state, other)))
                score = magnitude * float(weight)
                if pair not in candidates or score > candidates[pair]['score']:
                    candidates[pair] = dict(pair=pair, generator_magnitude=magnitude,
                                            target_weight=float(weight), score=score)
    return max(candidates.values(), key=lambda row: (row['score'], row['pair']), default=None), len(candidates)


def fixed_solve(reference, products, pairs=()):
    solver = PDVCI(reference, products, promoted_contact_pairs=pairs, resonance_expansion='targeted',
                   resonance_seed_states=(), max_states=256)
    return solver.solve(roots=len(products))


def check(root, output):
    host = require_compute_host()
    with coefficient_memory_policy(8 * 1024**3):
        source = root / 'shared_gradient_local_LAM_start/coupled_matched/complete_reference.npz'
        on, _ = load_reference(source, properties=PROPERTIES)
        print('COUPLED_REFERENCE_LOADED', flush=True)
        off, deltas, metadata = switched_reference(root, on)
        vacuum = (0,) * on.state_dimension
        columns = [on.bare_properties[name].zero.connected_column(vacuum) for name in PROPERTIES[3:]]
        possible = tuple(sorted(set().union(*columns) - {vacuum}))
        weights = np.array([[abs(col.get(state, 0.))**2 for state in possible] for col in columns])
        chosen, _ = assign_roots_by_overlap_and_character(weights)
        targets = (vacuum, *(possible[i] for i in chosen))
        options = dict(resonance_expansion='targeted', resonance_seed_states=targets,
                       resonance_membership_threshold=.1, resonance_coupling_tolerance_cm=1e-8,
                       max_states=256, promoted_contact_pairs=())
        on_polyad = PDVCI(on, targets, **options)
        off_polyad = PDVCI(off, targets, **options)
        products = tuple(dict.fromkeys((*on_polyad.states, *off_polyad.states)))
        coupled = fixed_solve(on, products)
        roots, before = labels(coupled, vacuum)
        trial, candidate_count = candidate(on, coupled, roots)
        if trial is not None:
            products = tuple(dict.fromkeys((*products, *trial['pair'])))
            wider = fixed_solve(on, products)
            roots, before = labels(wider, vacuum, (coupled, roots))
            coupled = wider
        decoupled = fixed_solve(off, products)
        _, after = labels(decoupled, vacuum, (coupled, roots))
        bare_error = []
        for on_grade, off_grade, delta in zip(on.bare.components[1:], off.bare.components[1:], deltas, strict=True):
            error = on_grade.matrix(products) - off_grade.matrix(products) - delta.matrix(products)
            bare_error.append(float(np.max(abs(error.data), initial=0.)))
        if max(bare_error) > 1e-6:
            raise ArithmeticError(f'The bare switch changed unrelated terms: {bare_error}')
        if trial is not None:
            refined = fixed_solve(on, products, (trial['pair'],))
            _, trial['lines'] = labels(refined, vacuum, (coupled, roots))
            trial['external_state_sums'] = refined.diagnostics['external_state_sums']
            trial['same_reference_signature'] = (
                coupled.diagnostics['coefficient_reference_signature'] ==
                refined.diagnostics['coefficient_reference_signature'])
        report = dict(host=host, contraction=48, source=str(source), metadata=metadata,
                      products=products, anchors=targets, bare_switch_max_error_cm=bare_error,
                      coupled=before, decoupled=after, promotion=trial, promotion_candidates=candidate_count)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + '\n')
        print('RESULT', json.dumps({k: v for k, v in report.items() if k != 'products'}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    check(args.root, args.output)
