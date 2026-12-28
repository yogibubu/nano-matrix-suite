"""Test archived anharmonic force terms on the corrected DVR reference."""
from collections import Counter
from itertools import combinations_with_replacement
import json
from math import factorial
from pathlib import Path
import sys

import numpy as np

from check_formamide_nh_lam import LAM, fixed_solve, labels, json_file, sha
from full_metric_benchmark_common import require_compute_host
from matrix_pdvci import load_mode_archive
from matrix_pdvci.algebraic import PDVCI
from matrix_pdvci.product_algebraic import (
    contract_product_polynomial, product_coordinate_terms, update_product_reference,
)
from matrix_pdvci.runtime import coefficient_memory_policy
from matrix_pdvci.vp2td_input import load_reference
from solve_formamide_nh_quadratic_reference import NH, NAMES, split_words, transport


def quartic_terms(tensor, fitted_diagonals, group):
    for indices in combinations_with_replacement(range(12), 4):
        support = set(indices)
        if not support.intersection(NH):
            continue
        if (group == 'diagonal') != (len(support) == 1):
            continue
        counts = Counter(indices)
        value = float(tensor[indices]) / np.prod([factorial(k) for k in counts.values()])
        if group == 'diagonal':
            value -= fitted_diagonals[indices[0]]
        if abs(value) > 1e-8:
            local, small = split_words([(i, '_'.join('q' * n)) for i, n in counts.items()])
            yield value, local, small


def completion_terms(tensor, degree, baseline):
    for indices in combinations_with_replacement(range(12), degree):
        if set(indices).issubset(LAM):
            continue
        counts = Counter(indices)
        value = float(tensor[indices]) / np.prod([factorial(k) for k in counts.values()])
        value -= baseline.get(indices, 0.)
        if abs(value) > 1e-8:
            local, small = split_words([(i, '_'.join('q' * n)) for i, n in counts.items()])
            yield value, local, small


def main(root, complete=False):
    host = require_compute_host()
    work = root / 'nh_quadratic_reference'
    base = root / 'harmonic_baseline'
    kinetic = root / 'complete_kinetic_quadratic/K48'
    archive, = kinetic.glob('complete_reference_*.npz')
    metadata = json_file(archive / 'reference.json')
    dvr = Path(metadata['provenance']['mixed_increment']['coupled_DVR_cache'])
    source = Path.home() / 'pdvci-vscf-20261027/experiments/20261028_formamide_zaff/full_quartic/full_quartic_field.npz'
    ref, provenance = load_reference(work / 'reference', properties=NAMES)
    if sha(dvr) != provenance['dvr_sha256']:
        raise ValueError('Unexpected DVR basis')
    with np.load(dvr) as data:
        rotation = data['vectors'][:, :48]
    modes = tuple(load_mode_archive(Path(x['mode_archive'])) for x in json_file(base / 'LAM_contraction.json')['cases'])
    with np.load(base / 'mixed_gf.npz') as data, np.load(source) as field:
        mapping = data['mapping']
        cubic = np.einsum('abc,ai,bj,ck->ijk', field['cubic_cm'],
                          mapping, mapping, mapping, optimize=True)
        quartic = np.einsum('abcd,ai,bj,ck,dl->ijkl', field['quartic_cm'],
                            mapping, mapping, mapping, mapping, optimize=True)
    derivatives = json_file(base / 'SAM_diagonal_derivatives.json')
    fitted = {item['index']: item['f4_hartree'] * 219474.6313705 / 24 for item in derivatives}
    third = {(item['index'],)*3: item['f3_hartree'] * 219474.6313705 / 6 for item in derivatives}
    model = json_file(root / 'shared_gradient_local_LAM_start/coupled_matched/model_identity.json')
    for row in model['field_families']:
        if row['degree'] == 3:
            key = tuple(row['indices'])
            third[key] = third.get(key, 0.) + row['coefficient_cm']
    coord, momentum = np.eye(len(ref.frequencies_cm)), np.eye(len(ref.frequencies_cm))
    coord[np.ix_(NH, NH)] = provenance['coordinate_map']
    momentum[np.ix_(NH, NH)] = provenance['momentum_map']
    workspace = {}
    vacuum = (0,) * ref.state_dimension
    seeds = (vacuum, *(tuple(int(j == k + 1) for j in range(len(vacuum))) for k in NH))
    options = dict(resonance_expansion='targeted', resonance_seed_states=seeds,
                   resonance_membership_threshold=.0125, resonance_coupling_tolerance_cm=1e-8,
                   max_states=256, promoted_contact_pairs=())
    output = work / 'anharmonic_field_control.json'
    report = json_file(output) if complete else dict(
        host=host, field_sha256=sha(source), source=provenance, cases=[])
    groups = ('full_external_potential',) if complete else ('mixed', 'diagonal')
    for group in groups:
        if complete:
            first = tuple(completion_terms(cubic, 3, third))
            terms = tuple(completion_terms(quartic, 4, {(i,)*4: v for i,v in fitted.items()}))
        else:
            first = ()
            terms = tuple(quartic_terms(quartic, fitted, group))

        def compile_terms(source_terms):
            return contract_product_polynomial(product_coordinate_terms(
                ref.frequencies_cm, modes, transport(source_terms, coord, momentum)),
                rotation, workspace=workspace)

        modified = update_product_reference(ref, compile_terms(first), compile_terms(terms))
        products = tuple(dict.fromkeys((*PDVCI(ref, seeds, **options).states,
                                       *PDVCI(modified, seeds, **options).states)))
        parent = fixed_solve(ref, products)
        roots, before = labels(parent, vacuum)
        _, after = labels(fixed_solve(modified, products), vacuum, (parent, roots))
        row = dict(term_group=group, terms=len(terms), cubic_terms=len(first), products=products, before=before, after=after,
                   delta_cm=(np.array(after['origins_cm'])-before['origins_cm']).tolist())
        report['cases'].append(row)
        output.write_text(json.dumps(report, indent=2) + '\n')
        print('FIELD_CONTROL', json.dumps({k:v for k,v in row.items() if k!='products'}), flush=True)


if __name__ == '__main__':
    with coefficient_memory_policy(8 * 1024**3):
        main(Path(sys.argv[1]), complete='--complete' in sys.argv[2:])
