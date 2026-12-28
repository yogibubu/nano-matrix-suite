"""Existing PDVCI/modal projection tools applied to correlated native blocks.

The full molecular Hamiltonian is never replaced by the conditional block
reference. That reference supplies orthonormal contraction columns only.
"""
import argparse
import hashlib
import json
import pickle
import time
from itertools import product
from pathlib import Path

import numpy as np
from scipy.sparse import csc_matrix
from full_metric_benchmark_common import require_compute_host
from matrix_pdvci import ContractedModeBasis, ProductOperator, ProductTerm, ProductSymmetry, product_states
from matrix_pdvci.symmetry import block_eigh
from matrix_trinity.polyspherical_kinetic import (pdvci_operator_from_modal_products,
    contract_modal_product_blocks)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--levels', type=int, default=64)
    p.add_argument('--workers', type=int, default=32)
    a = p.parse_args()
    host = require_compute_host()
    source_file = a.model/'modal_operators.pkl'
    model = pickle.loads(source_file.read_bytes())
    output = a.model/f'correlated_blocks_L{a.levels}'
    output.mkdir(exist_ok=True)
    groups = tuple(tuple(map(int, model['order'][i:i+3])) for i in range(0, 12, 3))
    identity = dict(parent_sha256=hashlib.sha256(source_file.read_bytes()).hexdigest(),
                    groups=groups, levels=a.levels, reference='conditional_product_ground_expectation')
    identity_file = output/'input_identity.json'
    if identity_file.exists() and json.loads(identity_file.read_text()) != json.loads(json.dumps(identity)):
        raise ValueError('Preserve prior coupled blocks; input identity differs')
    identity_file.write_text(json.dumps(identity, indent=2)+'\n')
    modes = tuple(ContractedModeBasis(str(i), 'native-cut-modal', e, len(e), len(e),
                 model['input_id']['grid'], {'identity': np.eye(len(e))})
                 for i, e in enumerate(model['cut_energies_cm']))
    source = pdvci_operator_from_modal_products(model['kinetic']['hamiltonian']+model['potential'], modes)
    characters = []
    for i, axis in enumerate(model['axes']):
        if i < 9:
            characters.append(np.ones(axis['values'].shape[1], int))
        else:
            parity = np.diag(axis['values'].T@axis['values'][::-1])
            if np.max(abs(abs(parity)-1)) > 1e-8:
                raise ValueError('Primitive torsional reflection character is unresolved')
            characters.append(np.sign(parity).astype(int))
    vectors, energies, block_characters = [], [], []
    for b, group in enumerate(groups):
        file = output/f'block_{b}.npz'
        if file.exists():
            saved = np.load(file)
            u, e, labels = saved['vectors'], saved['energies_cm'], saved['characters']
            print('RESUMED_BLOCK', b, flush=True)
        else:
            # Exactly the saved operator projected onto a group, with other
            # modal factors in their existing ground functions. No new PES.
            terms = []
            lookup = {i: k for k, i in enumerate(group)}
            for term in source.terms:
                coefficient, factors = term.coefficient, []
                for i, name in term.factors:
                    if i in lookup:
                        factors.append((lookup[i], name))
                    else:
                        coefficient *= source.modes[i].operators[name][0, 0]
                if coefficient != 0:
                    terms.append(ProductTerm(coefficient, tuple(factors)))
            local = ProductOperator(tuple(source.modes[i] for i in group), tuple(terms))
            states = tuple(product(*(range(modes[i].dimension) for i in group)))
            t0 = time.monotonic()
            h = local.compiled_matrix(states, workers=a.workers, maximum_workspace_bytes=32*1024**3)
            symmetry = tuple((int(np.prod([characters[i][n] for i, n in zip(group, row)])),) for row in states)
            symmetry_owner = ProductSymmetry(tuple(tuple((int(c),) for c in characters[i]) for i in group))
            h, leakage = symmetry_owner.project(csc_matrix(h), symmetry)
            e, u, labels = block_eigh(h, symmetry)
            e, u = e[:a.levels], u[:, :a.levels]
            labels = np.array([x[0] for x in labels[:a.levels]])
            residual = float(np.max(np.linalg.norm(h@u-u*e[None], axis=0)))
            if residual > 1e-7:
                raise ValueError('Coupled-block reference eigen-residual is too large')
            temp = file.with_suffix('.tmp')
            with temp.open('wb') as stream:
                np.savez(stream, vectors=u, energies_cm=e, characters=labels, residual_cm=residual,
                          reflection_leakage_cm=leakage)
            temp.replace(file)
            print('CONTRACTED_BLOCK', b, group, 'seconds', time.monotonic()-t0,
                  'origins', (e-e[0])[:10].tolist(), flush=True)
        vectors.append(u)
        energies.append(e-e[0])
        block_characters.append(labels)
    target = output/'block_operators.pkl'
    if not target.exists():
        t0 = time.monotonic()
        dimensions = [mode.dimension for mode in modes]
        all_terms = {'hamiltonian': model['kinetic']['hamiltonian']+model['potential']}
        all_terms.update({f'coriolis_{i}': terms for i, terms in enumerate(model['kinetic']['coriolis'])})
        all_terms.update({f'rotational_{i}_{j}': model['kinetic']['rotational'][i][j]
                         for i in range(3) for j in range(i, 3)})
        projected = {}
        for name, terms in all_terms.items():
            projected[name] = contract_modal_product_blocks(terms, dimensions, groups, vectors)
            print('PROJECTED_COMMON_SOP', name, len(terms), time.monotonic()-t0, flush=True)
        result = dict(operators=projected, block_vectors=vectors, block_energies_cm=energies,
                    block_characters=block_characters, groups=groups, input_identity=identity,
                    parent_model=str(a.model.resolve()), physical_model=model['input_id'])
        temp = target.with_suffix('.tmp')
        temp.write_bytes(pickle.dumps(result, protocol=pickle.HIGHEST_PROTOCOL))
        temp.replace(target)
    block_modes = tuple(ContractedModeBasis(str(i), 'correlated-modal-block', e, len(e), len(e),
                 vectors[i].shape[0], {'identity': np.eye(len(e))}) for i, e in enumerate(energies))
    counts = {}
    for cutoff in (4000., 6000., 8000.):
        count = len(product_states(block_modes, use_virtual_space=True, energy_cutoff_cm=cutoff))
        counts[str(cutoff)] = count
        print('BLOCK_PRODUCT_COUNT', cutoff, count, flush=True)
    (output/'contraction_report.json').write_text(json.dumps(dict(host=host, identity=identity,
                    candidate_counts=counts, physical_operator_changed=False,
                    molecular_intensity_accepted=False), indent=2)+'\n')


if __name__ == '__main__':
    main()
