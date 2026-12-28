"""Solve the N-H quadratic block before transforming the saved anharmonic field."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations_with_replacement, product
import json
from math import factorial
from pathlib import Path

import numpy as np

from check_formamide_nh_lam import LAM, SAM, fixed_solve, json_file, labels, mixed_nh, potential_terms, sha
from full_metric_benchmark_common import require_compute_host
from matrix_pdvci import load_mode_archive
from matrix_pdvci.algebraic import GradedBosonOperator, PDVCI
from matrix_pdvci.mixed_algebraic import mixed_vp2td_reference
from matrix_pdvci.product_algebraic import (
    contract_product_polynomial, product_coordinate_terms, update_product_reference,
)
from matrix_pdvci.runtime import coefficient_memory_policy
from matrix_pdvci.vp2td_input import save_reference, load_reference
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM

CM = 219474.6313705
NH = (3, 4)
NAMES = ('mu0', 'mu1', 'mu2', 'character10', 'character11')


def split_words(words):
    return (tuple((LAM.index(i), word) for i, word in words if i in LAM),
            tuple((SAM.index(i), word) for i, word in words if i in SAM))


def transport(terms, coordinate, momentum):
    choices = {token: tuple(tuple((j, float(value)) for j, value in enumerate(row) if value)
                            for row in matrix) for token, matrix in (('q', coordinate), ('p', momentum))}
    result = defaultdict(float)
    for value, local, small in terms:
        local = tuple(map(tuple, local))
        letters = [token for _, word in small for token in word.split('_')]
        images = [choices[token][i] for i, word in small for token in word.split('_')]
        for factors in product(*images):
            ordered = defaultdict(list)
            coefficient = value
            for token, (j, multiplier) in zip(letters, factors, strict=True):
                ordered[j].append(token)
                coefficient *= multiplier
            key = tuple((j, '_'.join(ordered[j])) for j in sorted(ordered))
            result[local, key] += coefficient
    return [(value, local, small) for (local, small), value in result.items() if value]


def source_properties(mapping, path):
    with np.load(path) as dipole:
        tensors = [dipole['first'] @ mapping,
                   np.einsum('cab,ai,bj->cij', dipole['second'], mapping, mapping, optimize=True),
                   np.einsum('dabc,ai,bj,ck->dijk', dipole['third'], mapping, mapping, mapping, optimize=True)]
    for component in range(3):
        grades = []
        for degree, tensor in enumerate(tensors, 1):
            terms = []
            for indices in combinations_with_replacement(range(12), degree):
                counts = Counter(indices)
                value = float(tensor[(component, *indices)]) / np.prod([factorial(k) for k in counts.values()])
                if value:
                    local, small = split_words([(i, '_'.join('q' * k)) for i, k in counts.items()])
                    terms.append((value, local, small))
            grades.append(terms)
        yield f'mu{component}', grades
    for label in (10, 11):
        terms = [(float(value), *split_words([(i, 'q')])) for i, value in enumerate(mapping[label]) if value]
        yield f'character{label}', (terms, (), ())


def prepare(root, output, coupled_reference=None):
    original = root / 'harmonic_baseline'
    shared = root / 'shared_gradient_local_LAM_start'
    kinetic = root / 'complete_kinetic_quadratic/K48'
    model = json_file(shared / 'coupled_matched/model_identity.json')
    archive, = kinetic.glob('complete_reference_*.npz')
    reference_metadata = json_file(archive / 'reference.json')
    assert sha(archive / 'reference.json') == model['saved_reference_sha256']
    dvr_path = Path(reference_metadata['provenance']['mixed_increment']['coupled_DVR_cache'])
    with np.load(dvr_path) as dvr:
        energies = dvr['energies_cm'][:48]
        rotation = dvr['vectors'][:, :48]
    modes = tuple(load_mode_archive(Path(x['mode_archive'])) for x in json_file(original / 'LAM_contraction.json')['cases'])
    qdata = np.load(original / 'mixed_gf.npz')
    mapping = qdata['mapping']
    scale = HESSIAN_EIGENVALUE_TO_CM**2 / CM
    f, g = qdata['f2'] * CM, qdata['g0'] * scale
    w = np.sqrt(np.diag(f) * np.diag(g))[list(SAM)]
    raw = json_file(kinetic / 'acquired_operator_terms.json')
    np.testing.assert_allclose(w, raw['frequencies_cm'], rtol=0, atol=1e-8)
    field_path = shared / 'starting_field_matched_reference.npz'
    assert sha(field_path) == model['input_sha256']
    with np.load(field_path) as field:
        new_cross = float(field['f2_mixed'][NH]) * CM
    hyp = np.asarray(NH)
    force = np.diag(w[hyp])
    metric = np.diag(w[hyp])
    force[0, 1] = force[1, 0] = new_cross
    metric[0, 1] = metric[1, 0] = g[NH]
    lam, u = np.linalg.eigh(metric)
    half = (u * np.sqrt(lam)) @ u.T
    lam, u = np.linalg.eigh(half @ force @ half)
    new_w = np.sqrt(lam)
    q = half @ u / np.sqrt(new_w)[None, :]
    p = np.linalg.inv(q).T
    np.testing.assert_allclose(q.T @ force @ q, np.diag(new_w), atol=1e-10, rtol=0)
    np.testing.assert_allclose(p.T @ metric @ p, np.diag(new_w), atol=1e-10, rtol=0)
    coordinate, momentum = np.eye(len(w)), np.eye(len(w))
    coordinate[np.ix_(hyp, hyp)] = q
    momentum[np.ix_(hyp, hyp)] = p
    w[hyp] = new_w
    print('QUADRATIC_REFERENCE', new_w, flush=True)

    first = list(raw['diagonal_first'])
    first += [term for term in raw['first'] if term[2]]
    for i in range(12):
        for j in range(i):
            if (i, j) == NH[::-1] or ((i in LAM) != (j in LAM)) or i in LAM:
                continue
            for token, value in (('q', f[i, j]), ('p', g[i, j])):
                if value:
                    first.append((float(value), *split_words([(i, token), (j, token)])))
    second = [term for term in raw['second'] if term[2]]
    inverse = np.linalg.inv(mapping)
    ordering = np.argsort((0, 2, 3, 1, 4, 5, 6, 7, 8, 9, 10, 11))
    with np.load(root / 'full_metric.npz') as full_metric:
        g2 = np.einsum('ia,jb,abcd,ck,dl->ijkl', inverse, inverse,
                       full_metric['g2'][np.ix_(ordering, ordering, ordering, ordering)],
                       mapping, mapping, optimize=True)
    for row in json_file(original / 'SAM_diagonal_derivatives.json'):
        i = row['index']
        j = SAM.index(i)
        second += [(CM * row['f4_hartree'] / 24, (), ((j, 'q_q_q_q'),)),
                   (.25 * float(g2[i, i, i, i]), (), ((j, 'p_q_q_p'),))]
    potential = tuple(potential_terms(row for row in model['field_families']
                                     if not (row['degree'] == 2 and tuple(row['indices']) == NH)))
    workspace = {}

    def compile_terms(terms):
        return contract_product_polynomial(
            product_coordinate_terms(tuple(w), modes, transport(terms, coordinate, momentum)),
            rotation, workspace=workspace)

    dipole_path = Path.home() / 'pdvci_xh_20261117/formamide_dipole_tensors.npz'
    properties = {name: GradedBosonOperator(*(compile_terms(grade) for grade in grades))
                  for name, grades in source_properties(mapping, dipole_path)}
    removed = ()
    if coupled_reference is not None:
        removed = tuple(tuple(term for term in terms if mixed_nh(term))
                        for terms in (first, second, potential))
        first, second, potential = (tuple(term for term in terms if not mixed_nh(term))
                                    for terms in (first, second, potential))
    first, second, potential = map(compile_terms, (first, second, potential))
    print('OPERATORS_TRANSPORTED', flush=True)
    reference = mixed_vp2td_reference(w, energies, first, second, properties=properties,
                                      resonance_window_cm=reference_metadata['resonance_window_cm'],
                                      defer_properties=True,
                                      progress=lambda stage, **kw: print(stage, kw, flush=True))
    reference = update_product_reference(reference, potential, type(second).zero(len(w), len(energies)),
                                         increment_resonance_window_cm=model['new_interaction_resonance_window_cm'])
    provenance = dict(field_sha256=sha(field_path), dvr_sha256=sha(dvr_path), dipole_sha256=sha(dipole_path),
                      quadratic_origins_cm=new_w.tolist(), coordinate_map=q.tolist(), momentum_map=p.tolist(),
                      no_electronic_jobs=True)
    if removed:
        linear, quadratic, potential_delta = map(compile_terms, removed)
        expected = (type(second).zero(len(w), len(energies)), linear + potential_delta, quadratic)
        errors = [coefficient_error(a, b, delta) for a, b, delta in zip(
            coupled_reference.bare.components, reference.bare.components, expected, strict=True)]
        dipole_error = max(coefficient_error(a, b) for name in NAMES for a, b in zip(
            coupled_reference.bare_properties[name].components, reference.bare_properties[name].components,
            strict=True))
        if max(errors) > 1e-8 or dipole_error > 1e-12:
            raise ArithmeticError(f'The switch changed unrelated coefficients: {errors}, {dipole_error}')
        provenance.update(removed_term_counts=tuple(map(len, removed)),
                          mechanical_switch_max_error_cm=errors,
                          common_bare_dipole_max_error_au=dipole_error)
        print('MATCHED_SWITCH', provenance, flush=True)
    save_reference(output, reference, provenance=provenance, storage='directory', include_native=False)
    return reference, provenance


def coefficient_error(left, right, delta=None):
    a, b = left.coefficients, right.coefficients
    c = {} if delta is None else delta.coefficients
    keys = a.keys() | b.keys() | c.keys()
    return max((float(np.max(abs(a.get(k, 0) - b.get(k, 0) - c.get(k, 0))))
                for k in keys), default=0.)


def compare(root, out):
    host = require_compute_host()
    on, on_source = load_reference(out / 'reference', properties=NAMES)
    off_path = out / 'reference_mixed_off'
    if (off_path / 'reference.json').exists():
        off, off_source = load_reference(off_path, properties=NAMES)
    else:
        off, off_source = prepare(root, off_path, coupled_reference=on)
    for key in ('field_sha256', 'dvr_sha256', 'dipole_sha256', 'coordinate_map',
                'momentum_map', 'quadratic_origins_cm'):
        if on_source[key] != off_source[key]:
            raise ValueError(f'Mismatched source: {key}')
    if len(on.lam_energies_cm) != 48 or on.lam_energies_cm != off.lam_energies_cm:
        raise ValueError('The two cases must share all 48 DVR levels')
    vacuum = (0,) * on.state_dimension
    seeds = (vacuum, *(tuple(int(j == i + 1) for j in range(len(vacuum))) for i in NH))
    report = dict(host=host, dvr_contracted_states=48, promotions=0,
                  coupled_signature=on.partition_signature, decoupled_signature=off.partition_signature,
                  provenance=off_source, rows=[])
    previous_on = None
    for threshold in (.1, .05, .025, .0125):
        options = dict(resonance_expansion='targeted', resonance_seed_states=seeds,
                       resonance_membership_threshold=threshold, resonance_coupling_tolerance_cm=1e-8,
                       max_states=256, promoted_contact_pairs=())
        products = tuple(dict.fromkeys((*PDVCI(on, seeds, **options).states, *PDVCI(off, seeds, **options).states)))
        a, b = (fixed_solve(reference, products) for reference in (on, off))
        a_roots, coupled = labels(a, vacuum, previous_on)
        _, decoupled = labels(b, vacuum, (a, a_roots))
        for branch in (coupled, decoupled):
            assignment = branch['assignment']
            if assignment['ineligible_character_labels'] or assignment['unresolved_overlap_labels']:
                raise ArithmeticError(f'The two N-H assignments failed tracking: {assignment}')
        previous_on = a, a_roots
        row = dict(threshold=threshold, products=products, coupled=coupled, decoupled=decoupled,
                   shift_cm=(np.array(coupled['origins_cm']) - decoupled['origins_cm']).tolist(),
                   intensity_change_percent=(100 * (np.array(coupled['intensities_km_mol']) /
                                                    decoupled['intensities_km_mol'] - 1)).tolist())
        report['rows'].append(row)
        print('SWITCH_BANDS', json.dumps({k: v for k, v in row.items() if k != 'products'}), flush=True)
        (out / 'matched_switch.json').write_text(json.dumps(report, indent=2) + '\n')


def follow(reference, output):
    vacuum = (0,) * reference.state_dimension
    seeds = (vacuum, *(tuple(int(j == i + 1) for j in range(len(vacuum))) for i in NH))
    audit = []
    previous = None
    for threshold in (.1, .05, .025):
        options = dict(resonance_expansion='targeted', resonance_seed_states=seeds,
                       resonance_membership_threshold=threshold, resonance_coupling_tolerance_cm=1e-8,
                       max_states=256, promoted_contact_pairs=())
        solver = PDVCI(reference, seeds, **options)
        products = solver.states
        result = fixed_solve(reference, products)
        roots, row = labels(result, vacuum, previous)
        previous = result, roots
        row.update(threshold=threshold, product_count=len(products), products=products)
        audit.append(row)
        print('BANDS', json.dumps({k: v for k, v in row.items() if k != 'products'}), flush=True)
        output.write_text(json.dumps(audit, indent=2) + '\n')
    return audit


def main(root, out):
    require_compute_host()
    out.mkdir(parents=True, exist_ok=True)
    reference_path = out / 'reference'
    with coefficient_memory_policy(8 * 1024**3):
        if (reference_path / 'reference.json').exists():
            reference, provenance = load_reference(reference_path, properties=NAMES)
        else:
            reference, provenance = prepare(root, reference_path)
        follow(reference, out / 'spectrum.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--matched-switch', action='store_true')
    args = parser.parse_args()
    if args.matched_switch:
        with coefficient_memory_policy(8 * 1024**3):
            compare(args.root, args.out)
    else:
        main(args.root, args.out)
