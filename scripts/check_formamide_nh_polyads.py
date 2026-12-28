"""Replay the two N-H fundamentals and their complete GVPT2 polyads."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from full_metric_benchmark_common import require_compute_host
from matrix_pdvci.algebraic import _reverse
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input, _modalize_sonic_field, solve_sonic_gvpt2
from matrix_trinity.gvpt2_operator import GVPT2EffectiveOperator
from matrix_trinity.gvpt2_spectroscopy import (
    IR_TRANSITION_FACTOR, SonicPropertyDerivatives, sonic_gvpt2_spectrum,
)
from matrix_trinity.local_quadratic import _maximum_overlap_assignment


def promote_single_fermi(result, field, dipole, edge, target_states, operator):
    """Undo a single eliminated contact using the same graded PDVCI action."""
    pair = tuple(result.states.index(state) for state in edge['states'])
    members = sorted(set(pair).union(*(block['indices'] for block in result.blocks
                                       if set(pair) & set(block['indices']))))
    states = tuple(result.states[i] for i in members)
    spectrum = sonic_gvpt2_spectrum(result, dipole=dipole, field=field,
                                   transition_states=states)
    reference_roots = [spectrum.states.index(state) for state in states]
    reference_vectors = spectrum.polyad_eigenvectors[np.ix_(members, reference_roots)]
    reference_energies = spectrum.transition_energies_cm[reference_roots]
    h_reference = (reference_vectors * reference_energies) @ reference_vectors.T
    np.testing.assert_allclose(reference_vectors.T @ reference_vectors, np.eye(len(states)), atol=1e-12)
    harmonic = np.array([operator.harmonic(state) for state in states])
    h0 = np.diag(harmonic)
    h1 = np.zeros_like(h0)
    positions = {member: i for i, member in enumerate(members)}
    for entry in result.resonances:
        if (entry['kind'] == '1-2' and entry['decision'] == 'accepted'
                and entry['i'] in positions and entry['j'] in positions):
            i, j = positions[entry['i']], positions[entry['j']]
            h1[i, j] = h1[j, i] = entry['coupling_cm']
    h2 = h_reference - h0 - h1
    i, j = map(positions.__getitem__, pair)
    coupling = edge['coupling_cm']
    generator_element = coupling / (harmonic[j] - harmonic[i])
    generator = np.zeros_like(h0)
    generator[i, j], generator[j, i] = generator_element, -generator_element
    # The projected reference already contains the perturbative shift from
    # this contact. Reverse it once and keep all original polyad couplings.
    h = sum(_reverse((h0, h1, h2), generator, np.zeros_like(h0)))
    energies, vectors = np.linalg.eigh(h)
    weights = abs(reference_vectors.T @ vectors) ** 2
    assignment = _maximum_overlap_assignment(weights)
    # Restore the product representation of the saved graded dipoles before
    # applying exactly the same generator to the vacuum-to-polyad row.
    size = len(states) + 1
    generator_with_ground = np.zeros((size, size))
    generator_with_ground[1:, 1:] = generator
    zero_with_ground = np.zeros_like(generator_with_ground)
    moments = []
    for component in range(3):
        grades = np.zeros((3, size, size))
        grades[:, 0, 1:] = spectrum.dipole_moment_orders_au[:, reference_roots, component] @ reference_vectors.T
        grades[:, 1:, 0] = grades[:, 0, 1:]
        dipole_matrix = sum(_reverse(grades, generator_with_ground, zero_with_ground))
        moments.append(dipole_matrix[0, 1:] @ vectors)
    intensities = IR_TRANSITION_FACTOR * energies * np.sum(np.asarray(moments)**2, axis=0)
    lines = [dict(state=state, origin_cm=float(energies[root]), intensity_km_mol=float(intensities[root]),
                  reference_squared_overlap=float(weights[i, root]),
                  product_character_weight=float(abs(vectors[i, root])**2),
                  reference_origin_cm=float(reference_energies[i]),
                  reference_intensity_km_mol=float(spectrum.ir_intensities_km_mol[reference_roots[i]]),
                  nh_fundamental=state in target_states)
             for i, (state, root) in enumerate(zip(states, assignment, strict=True))]
    return dict(edge=edge, first_order_generator=generator_element,
                removed_diagonal_contributions_cm=np.diag(h_reference - h).tolist(),
                reference_hamiltonian_cm=h_reference.tolist(),
                promoted_hamiltonian_cm=h.tolist(), lines=lines, external_state_sums_in_update=0)


def check(field_path, metric_path, chart_path, reference_path, output):
    host = require_compute_host()
    reference = json.loads(reference_path.read_text())
    wavenumbers = 219474.6313705
    with np.load(field_path) as data, np.load(metric_path) as metric:
        field = SonicVPT2Input(*(data[key] for key in ('f2', 'f3', 'f4', 'g0', 'g1', 'g2')),
                              float(metric['scalar0']))
        frequencies, mapping, *_ = _modalize_sonic_field(field)
        transform = mapping / (np.sqrt(frequencies * wavenumbers) / HESSIAN_EIGENVALUE_TO_CM)[None, :]
        dipole = SonicPropertyDerivatives(
            data['mu1'] @ transform,
            np.einsum('cab,ai,bj->cij', data['mu2'], transform, transform, optimize=True),
            np.einsum('dabc,ai,bj,ck->dijk', data['mu3'], transform, transform, transform, optimize=True),
        )
        with np.load(chart_path) as chart:
            positions = chart['reference_A']
            masses = chart['masses_amu']
            np.testing.assert_array_equal(positions, data['reference_A'])
            np.testing.assert_array_equal(chart['sonic_displacement_per_q'], data['sonic_displacement_per_q'])
            cartesian = np.einsum('mac,mi->aci', chart['modal_displacement_A_per_q'], transform)
    nitrogen = int(np.argmin(abs(masses - 14)))
    hydrogens = sorted(np.flatnonzero(masses < 2),
                       key=lambda h: np.linalg.norm(positions[h] - positions[nitrogen]))[:2]
    bond_changes = []
    for hydrogen in hydrogens:
        axis = positions[hydrogen] - positions[nitrogen]
        bond_changes.append((axis / np.linalg.norm(axis)) @ (cartesian[hydrogen] - cartesian[nitrogen]))
    workspace = {}
    result = solve_sonic_gvpt2(field, max_quanta=3, resonance_policy='gdv', _workspace=workspace)
    targets = tuple(tuple(int(j == i) for j in range(len(frequencies))) for i in (10, 11))
    target_indices = tuple(result.states.index(state) for state in targets)
    blocks = [block for block in result.blocks if set(block['indices']) & set(target_indices)]
    members = sorted(set(target_indices).union(*(block['indices'] for block in blocks)))
    spectrum = sonic_gvpt2_spectrum(result, dipole=dipole, field=field,
                                   transition_states=tuple(result.states[i] for i in members))
    rows = []
    for index in members:
        state = result.states[index]
        line = spectrum.states.index(state)
        weight = abs(spectrum.polyad_eigenvectors[index, line]) ** 2
        rows.append(dict(assignment=state, root_index=line, origin_cm=float(spectrum.transition_energies_cm[line]),
                         intensity_km_mol=float(spectrum.ir_intensities_km_mol[line]),
                         dipole_moment_au=spectrum.dipole_moments_au[line].tolist(),
                         assignment_weight=float(weight)))
    target_rows = [next(row for row in rows if row['assignment'] == target) for target in targets]
    for mode, row in zip((10, 11), target_rows, strict=True):
        displacement = [float(changes[mode]) for changes in bond_changes]
        row['nh_bond_displacements'] = displacement
        row['nh_character'] = 'symmetric' if np.prod(displacement) > 0 else 'antisymmetric'
    assert [row['nh_character'] for row in target_rows] == ['symmetric', 'antisymmetric']
    assert len({row['root_index'] for row in rows}) == len(members)
    archived = next(case for case in reference['cases'] if case['field'] == 'full_quartic')
    for row in target_rows:
        line = archived['states'].index(list(row['assignment']))
        np.testing.assert_allclose(row['origin_cm'], archived['transition_energies_cm'][line], atol=1e-7, rtol=0)
        np.testing.assert_allclose(row['intensity_km_mol'], archived['intensities_km_mol'][line], atol=1e-7, rtol=0)
    operator = GVPT2EffectiveOperator(field, workspace=workspace)
    coupling = operator.dd_coupling(*targets, '1-1')
    harmonic_gap = abs(float(frequencies[11] - frequencies[10]))
    fundamental_gap = abs(float(target_rows[1]['origin_cm'] - target_rows[0]['origin_cm']))
    # Stable expression for the change of either root of a two-state
    # Hamiltonian with this fixed diagonal and off-diagonal element.
    shift = 2 * coupling**2 / (np.hypot(fundamental_gap, 2 * coupling) + fundamental_gap)
    pair = dict(harmonic_gap_cm=harmonic_gap, fundamental_gap_cm=fundamental_gap,
                effective_coupling_cm=coupling,
                absolute_coupling_over_fundamental_gap=abs(coupling) / fundamental_gap,
                isolated_pair_shift_cm=float(shift))
    contacts = [dict(edge, states=[result.states[edge[key]] for key in ('i', 'j')],
                     deperturbed_gap_cm=float(abs(result.deperturbed_cm[edge['i']] -
                                                 result.deperturbed_cm[edge['j']])))
                for edge in result.resonances if set(target_indices) & {edge['i'], edge['j']}]
    intensity_result = solve_sonic_gvpt2(field, max_quanta=3, resonance_policy='intensity')
    intensity_spectrum = sonic_gvpt2_spectrum(intensity_result, dipole=dipole, field=field,
                                             transition_states=targets)
    intensity_control = []
    for target in targets:
        state_index = intensity_result.states.index(target)
        root_index = intensity_spectrum.states.index(target)
        intensity_control.append(dict(
            state=target, root_index=root_index,
            origin_cm=float(intensity_spectrum.transition_energies_cm[root_index]),
            intensity_km_mol=float(intensity_spectrum.ir_intensities_km_mol[root_index]),
            assignment_weight=float(abs(intensity_spectrum.polyad_eigenvectors[state_index, root_index])**2)))
    if len({row['root_index'] for row in intensity_control}) != len(targets):
        raise ArithmeticError('Intensity-based screening assigned two labels to the same state')

    # Screen the already catalogued Fermi pairs in the declared reference
    # window with the deperturbed detuning. Trial only the strongest ratio.
    eligible = [edge for edge in contacts if edge['kind'] == '1-2'
                and edge['decision'] == 'resonance test'
                and abs(edge['coupling_cm']) >= .1 * edge['deperturbed_gap_cm']]
    strongest = max(eligible, key=lambda edge: abs(edge['coupling_cm']) /
                    max(1e-9, edge['deperturbed_gap_cm']), default=None)
    promotion = None if strongest is None else promote_single_fermi(
        result, field, dipole, strongest, targets, operator)

    report = dict(host=host, field_sha256=hashlib.sha256(field_path.read_bytes()).hexdigest(),
                  chart_sha256=hashlib.sha256(chart_path.read_bytes()).hexdigest(),
                  metric_sha256=hashlib.sha256(metric_path.read_bytes()).hexdigest(),
                  reference_sha256=hashlib.sha256(reference_path.read_bytes()).hexdigest(),
                  resonance_profile=result.diagnostics['effective_operator_profile'],
                  target_fundamentals=target_rows, all_component_lines=rows,
                  direct_nh_pair=pair, screened_contacts=contacts,
                  intensity_screen_control=intensity_control, single_fermi_promotion=promotion,
                  blocks=[dict(states=[result.states[i] for i in block['indices']],
                               effective_hamiltonian_cm=block['hamiltonian_cm'].tolist(),
                               eigenvalues_cm=block['eigenvalues_cm'].tolist(),
                               weights=(abs(block['eigenvectors']) ** 2).tolist(),
                               basis_to_root=list(map(int, block['basis_to_root'])))
                          for block in blocks])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(lines=target_rows, direct_nh_pair=pair,
                          screened_contacts=len(contacts), polyads=len(blocks),
                          intensity_screen_control=intensity_control,
                          single_fermi_promotion=promotion), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('field', type=Path)
    parser.add_argument('metric', type=Path)
    parser.add_argument('chart', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    check(args.field, args.metric, args.chart, args.reference, args.output)
