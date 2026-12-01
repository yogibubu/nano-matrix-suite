"""Same-field selected variational hot bands with second-order external dressing.

The selected space is supplied, never inferred from molecular labels. Every
available internal cubic/quartic matrix element is retained. External cubic
states enter a Hermitian second-order Lowdin self-energy, not a fitted shift.
This is a local dressed reference, not a converged full-dimensional VCI.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix
from threadpoolctl import threadpool_limits

CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in sorted((CODE/'packages').glob('*/src'))]
from matrix_trinity.curvilinear_vpt2 import (
    SonicVPT2Input, SonicGVPT2Result, _modalize_sonic_field, _canonical_cubic_terms,
    _canonical_quartic_terms, _compiled_operator_couplings,
    _compiled_operator_matrix_element, _operator_terms_by_changed_modes,
)
from matrix_trinity.local_quadratic import _maximum_overlap_assignment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--field', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--assignments', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--external-mixing-limit', type=float)
    parser.add_argument('--max-reference-states', type=int, default=512)
    parser.add_argument('--max-quanta', type=int, default=4)
    parser.add_argument('--rates', action='store_true')
    args = parser.parse_args()
    started = perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)
    data = np.load(args.field)
    checkpoint = json.loads(args.checkpoint.read_text())
    assignments = json.loads(args.assignments.read_text())
    field_hash = hashlib.sha256(args.field.read_bytes()).hexdigest()
    if checkpoint['identity']['field_sha256'] != field_hash:
        raise ValueError('checkpoint and field differ')
    if checkpoint['identity']['assignments_sha256'] != hashlib.sha256(args.assignments.read_bytes()).hexdigest():
        raise ValueError('checkpoint and assignments differ')
    states = tuple(map(tuple, checkpoint['result']['states']))
    indices = {state: i for i, state in enumerate(states)}
    field = SonicVPT2Input(*(data[k] for k in ('f2','f3','f4','g0','g1','g2')), 0.,
                           quartic_coverage=assignments['quartic_coverage'])
    frequencies, _, f3, f4, g1, g2 = _modalize_sonic_field(field)
    harmonic = np.asarray(states) @ frequencies
    terms3 = _canonical_cubic_terms(f3, g1, 0.)
    terms4 = _canonical_quartic_terms(f4, g2)
    index4 = _operator_terms_by_changed_modes(terms4)
    targets = {(0,)*len(frequencies)}
    for case in assignments['sequences']:
        a = np.zeros(len(frequencies), int)
        b = a.copy()
        a[assignments['modes_one_based'][case['carrier']]-1] = 1
        b[assignments['modes_one_based'][case['spectator']]-1] = 1
        targets.update(map(tuple, (a,b,a+b)))
    groups = [tuple(block['indices']) for block in checkpoint['result']['blocks']
              if any(states[i] in targets for i in block['indices'])]
    grouped = {i for group in groups for i in group}
    groups.extend((indices[state],) for state in sorted(targets) if indices[state] not in grouped)
    cubic_by_state = {}
    def cubic_for(state):
        if state not in cubic_by_state:
            cubic_by_state[state] = _compiled_operator_couplings(state, terms3)
        return cubic_by_state[state]
    if args.external_mixing_limit is not None:
        if not np.isfinite(args.external_mixing_limit) or args.external_mixing_limit <= 0:
            raise ValueError('positive external mixing limit required')
        components = [set(states[i] for i in group) for group in groups]
        for iteration in range(args.max_reference_states):
            changed = False
            for component in components:
                added = set()
                for state in component:
                    energy = np.dot(frequencies, state)
                    for target, value in cubic_for(state).items():
                        if target in component or abs(value) < 1e-12:
                            continue
                        gap = energy - np.dot(frequencies, target)
                        if abs(value)/max(abs(gap),1e-6) > args.external_mixing_limit:
                            if sum(target) > args.max_quanta:
                                raise ValueError('strong external coupling crosses quantum boundary')
                            added.add(target)
                if added:
                    component.update(added)
                    changed = True
            merged = []
            for component in components:
                overlaps = [g for g in merged if g & component]
                for group in overlaps:
                    component.update(group)
                    merged.remove(group)
                merged.append(component)
            components = merged
            if len(set().union(*components)) > args.max_reference_states:
                raise ValueError('local reference state budget exceeded')
            if not changed:
                break
        else:
            raise ValueError('external cubic mixing closure did not converge')
        states = tuple(sorted(set(states).union(*components), key=lambda state:(sum(state), state)))
        indices = {state:i for i,state in enumerate(states)}
        harmonic = np.asarray(states) @ frequencies
        groups = [tuple(indices[state] for state in sorted(group)) for group in components]
    print('Assembling local polyads:', [len(g) for g in groups], flush=True)
    needed = sorted({i for group in groups for i in group})
    cubic = {i: cubic_for(states[i]) for i in needed}
    matrix = np.diag(harmonic.astype(complex))
    assigned = harmonic.copy()
    weights = np.ones(len(states))
    maximum_external_mixing = 0.
    minimum_external_gap = float('inf')
    external_count = 0
    local_blocks = []
    hermiticity_error = 0.
    for group in groups:
        members = {states[i] for i in group}
        local = np.diag(harmonic[list(group)].astype(complex))
        external = {}
        rr, cc, vv, dd = [], [], [], []
        for position, i in enumerate(group):
            for target, value in cubic[i].items():
                if abs(value) < 1e-12:
                    continue
                if target in members:
                    local[group.index(indices[target]), position] += value
                else:
                    gap = harmonic[i] - np.dot(frequencies, target)
                    if abs(gap) < 1e-6:
                        raise ValueError('unresolved external degeneracy: enlarge selected polyad')
                    maximum_external_mixing = max(maximum_external_mixing, abs(value/gap))
                    minimum_external_gap = min(minimum_external_gap, abs(gap))
                    rr.append(position)
                    cc.append(external.setdefault(target, len(external)))
                    vv.append(value.conjugate())
                    dd.append(gap)
            for other in range(position+1):
                j = group[other]
                value = _compiled_operator_matrix_element(states[i], states[j], terms4, index4)
                local[other, position] += value
                if other != position:
                    local[position, other] += value.conjugate()
        shape = (len(group), len(external))
        coupling = coo_matrix((vv, (rr, cc)), shape=shape).tocsr()
        resolvent = coo_matrix((np.asarray(vv)/dd, (rr, cc)), shape=shape).tocsr()
        sigma = (resolvent @ coupling.conjugate().T).toarray()
        local += (sigma+sigma.conjugate().T)/2
        hermiticity_error = max(hermiticity_error, float(np.max(abs(local-local.conjugate().T))))
        if hermiticity_error > 1e-8:
            raise ValueError('assembled reference is not Hermitian')
        energies, vectors = np.linalg.eigh(local)
        assignment = np.asarray(_maximum_overlap_assignment(abs(vectors)**2), dtype=int)
        assigned[list(group)] = energies[assignment]
        weights[list(group)] = abs(vectors[np.arange(len(group)), assignment])**2
        local_blocks.append(dict(indices=group, hamiltonian_cm=local,
            eigenvalues_cm=energies, eigenvectors=vectors, basis_to_root=assignment,
            direct_resonance_states=[(states[i],states[j]) for i in group for j in group if i<j]))
        matrix[np.ix_(group, group)] = local
        external_count += len(external)
    ground = indices[(0,)*len(frequencies)]
    rows = []
    pairs = []
    for case in assignments['sequences']:
        a = np.zeros(len(frequencies), int)
        b = a.copy()
        a[assignments['modes_one_based'][case['carrier']]-1] = 1
        b[assignments['modes_one_based'][case['spectator']]-1] = 1
        ia, ib, upper = (indices[tuple(s)] for s in (a,b,a+b))
        spacing = float(assigned[upper]-assigned[ib]-assigned[ia]+assigned[ground])
        pairs.extend(((ia,ground),(upper,ib)))
        rows.append(dict(label=case['label'], spacing_cm=spacing,
            experimental_spacing_cm=case['experimental_spacing_cm'],
            spacing_error_cm=spacing-case['experimental_spacing_cm'],
            carrier_cm=float(assigned[ia]-assigned[ground]),
            minimum_endpoint_assignment_weight=float(min(weights[[ground,ia,ib,upper]]))))
    if args.rates:
        from matrix_trinity.gvpt2_rates import gvpt2_rate_reference
        from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives
        from scipy.constants import h, c, k
        result = SonicGVPT2Result(frequencies_cm=frequencies, states=states,
            deperturbed_cm=assigned.copy(), energies_cm=assigned,
            fundamentals_cm=np.array([assigned[indices[tuple(int(i==j) for i in range(len(frequencies)))]]-assigned[ground]
                                      for j in range(len(frequencies))]),
            resonances=(), blocks=tuple(local_blocks),
            zero_point_cm=checkpoint['result']['zero_point_cm'], report='Local dressed polyad reference',
            diagnostics=dict(reference='local dressed polyads', external_cubic_mixing=maximum_external_mixing))
        unique, inverse = np.unique(np.asarray(pairs,int),axis=0,return_inverse=True)
        print('Contracting local-reference rates:',len(unique),'transitions',flush=True)
        reference = gvpt2_rate_reference(result, field,
            SonicPropertyDerivatives(data['d1'],data['d2'],data['d3']), unique,
            coordinate_id='saved-modal-field:'+field_hash, allowed=np.ones(len(unique),bool),
            provenance=dict(local_reference='complete available internal couplings with external cubic PT2'))
        reference.save(args.output/'selected_rate_reference.json')
        beta=h*c*100/(k*assignments['temperature_K'])
        for position,row in enumerate(rows):
            cold,hot = reference.rates_s_inverse[inverse[2*position:2*position+2]]
            upper,lower = pairs[2*position+1]
            hot_frequency=assigned[upper]-assigned[lower]
            row.update(cold_A_s_inverse=float(cold),hot_A_s_inverse=float(hot),
                intrinsic_strength_ratio_hot_over_cold=float(hot/cold*(row['carrier_cm']/hot_frequency)**3),
                net_absorption_area_ratio_hot_over_cold=float(hot/cold*(row['carrier_cm']/hot_frequency)**2
                    *np.exp(-beta*(assigned[lower]-assigned[ground]))
                    *np.expm1(-beta*hot_frequency)/np.expm1(-beta*row['carrier_cm'])))
    report = dict(schema='matrix.trinity.local-dressed-hotband-diagnosis.v1',
        reference='Each target resonance polyad: P(H0+V3+V4)P plus Hermitian external cubic second-order self-energy',
        scope='All supplied internal couplings; semidiagonal source polynomial retained. External quartic and higher orders omitted. Distinct nonresonant polyads are not diagonalized together. Finite local reference, not full VCI convergence.',
        field_sha256=field_hash, checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        states=len(needed), source_states=len(checkpoint['result']['states']),
        external_mixing_limit=args.external_mixing_limit, polyad_sizes=[len(g) for g in groups],
        external_state_occurrences=external_count,
        maximum_external_cubic_mixing=float(maximum_external_mixing),
        minimum_external_cubic_gap_cm=float(minimum_external_gap),
        hermiticity_error_cm=hermiticity_error, sequences=rows,
        spacing_rmse_cm=float(np.sqrt(np.mean([r['spacing_error_cm']**2 for r in rows]))),
        seconds=perf_counter()-started)
    (args.output/'comparison.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    np.savez_compressed(args.output/'local_reference.npz', states=states,
                        hamiltonian_cm=matrix, energies_cm=assigned, assignment_weights=weights)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=2, user_api='blas'):
        main()
