#!/usr/bin/env python3
"""Compare nested relaxed-density PMM spaces on the twelve frozen controls.

Vacuum: subtract PMM evaluated at the representative from PMM at the member.
Local: perturb the representative by the member-minus-representative field.
PCM absolute diagonalization waits for a qualified native reaction-field AO
operator; its separately reported first-order density comparison remains valid.
No electronic jobs or unrelaxed diagonal substitutions are performed.
"""
import argparse
import hashlib
import json
import socket
from pathlib import Path

import numpy as np
from matrix_apoc.electrostatic_pmm import (
    cached_coulomb_ao_operator, diagonalize_pmm,
    project_ground_and_tda_one_body, relaxed_local_excitation_change,
)
from matrix_zaff.tip3p_fb import ANGSTROM_TO_BOHR, tip3p_fb_parameters

EV = 27.211386245988


def spectrum(base, coupling, diagonal):
    """Replace all excited diagonals and subtract the perturbed ground energy."""
    matrix = coupling.copy()
    indices = np.arange(1, len(base)+1)
    matrix[indices, indices] = diagonal
    energies, vectors = diagonalize_pmm(np.r_[0., base], matrix)
    return energies[1:]-energies[0], np.diag(vectors)**2


def diagnose_extension(small, large, target):
    """Resolve an extension using the exact Schur complement, without fitting.

    The added-state block is diagonalized only for this diagnostic. Its terms
    sum to the exact self-energy evaluated at the full assigned eigenvalue.
    """
    size = len(small)
    np.testing.assert_allclose(small, large[:size, :size], atol=2e-12, rtol=0)
    old_e, old_u = diagonalize_pmm(np.zeros(size), small)
    new_e, new_u = diagonalize_pmm(np.zeros(len(large)), large)
    scores = (old_u[:, target] @ new_u[:size])**2
    best = int(np.argmax(scores))
    p = new_u[:size, target]
    norm = float(p @ p)
    if norm < 1e-12:
        raise ValueError('assigned target has vanished from the original space')
    p = p/np.sqrt(norm)
    q_e, q_u = np.linalg.eigh(large[size:, size:])
    numerator = (q_u.T @ large[size:, :size] @ p)**2
    denominator = new_e[target]-q_e
    if np.min(abs(denominator)) < 1e-12:
        raise ValueError('singular diagnostic Schur denominator')
    terms = numerator/denominator
    p_expectation = float(p @ small @ p)
    residual = float(new_e[target]-p_expectation-terms.sum())
    if abs(residual) > 2e-10:
        raise ValueError('Schur diagnostic does not close')
    order = np.argsort(abs(terms))[::-1]
    return dict(excited_shift_ev=float((new_e[target]-old_e[target])*EV),
        ground_shift_ev=float((new_e[0]-old_e[0])*EV),
        excitation_shift_ev=float(((new_e[target]-new_e[0])-(old_e[target]-old_e[0]))*EV),
        added_space_weight=1-norm,
        previous_target_overlap=float(scores[target]),
        best_previous_target_overlap=float(scores[best]),
        best_overlap_assigned_root=best,
        assigned_root=target,
        self_energy_ev=float(terms.sum()*EV),
        old_space_reorientation_ev=float((p_expectation-old_e[target])*EV),
        schur_residual_hartree=residual,
        added_block_modes=[dict(contribution_ev=float(terms[i]*EV),
            gap_ev=float(denominator[i]*EV),
            coupling_ev=float(np.sqrt(numerator[i])*EV),
            reference_root_weights={str(size+j):float(q_u[j,i]**2)
                for j in range(len(q_e)) if q_u[j,i]**2 > .01}) for i in order])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campaign', type=Path)
    args = parser.parse_args()
    root = args.campaign.resolve()
    plan = json.loads((root/'plan.json').read_text())
    if socket.getfqdn() != plan['compute_host']:
        raise RuntimeError('analysis requires the verified compute host')
    sampling = Path(plan['source_sampling_directory'])
    controls = json.loads((sampling/'control_plan.json').read_text())['controls']
    direct = json.loads((sampling/'exact_electrostatic/direct_controls.json').read_text())
    if direct['status'] != 'COMPLETE' or direct['controls'] != 12:
        raise ValueError('all twelve original controls are required')
    native = {row['id']: row for row in direct['results']}
    from pyscf import gto
    molecule = gto.loads((root/'basis/molecule.json').read_text())
    overlap = molecule.intor_symmetric('int1e_ovlp')
    with np.load(root/'basis/basis.npz') as data:
        transform = data['native_to_integral']
        coordinates = data['coordinates_bohr']
    np.testing.assert_allclose(molecule.atom_coords(), coordinates, atol=1e-8, rtol=0)
    with np.load(sampling/'membership.npz') as data:
        labels, representatives, replicas = (data[key] for key in
            ['labels', 'representative_indices', 'replica_indices'])
    needed = set(representatives.tolist()+[row['frame_index'] for row in controls])
    fields = {}
    for replica in np.unique(replicas):
        with np.load(sampling/'frames'/f'replica_{replica}.npz') as data:
            frames = data['frames_bohr']
        for local, index in enumerate(np.flatnonzero(replicas == replica)):
            if int(index) not in needed:
                continue
            xyz = frames[local]/(ANGSTROM_TO_BOHR*.529177210903)
            np.testing.assert_allclose(xyz[:len(coordinates)], coordinates, atol=1e-7, rtol=0)
            bath = xyz[len(coordinates):]
            charges = np.tile(tip3p_fb_parameters().charges_e, len(bath)//3)
            fields[int(index)] = cached_coulomb_ao_operator(
                molecule, bath, charges, root/'ao_potential_cache')[0]
    report = dict(new_snapshot_qm_jobs=0, controls=12, prefixes={},
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        PCM='absolute nonlinear comparison pending qualified native reaction-field AO operator')
    matrices = {}
    for count in [8, 16, 24]:
        banks, missing = {}, []
        for tag in plan['references']:
            if tag == 'PCM':
                continue
            certificates = [root/tag/f'root_{i:02d}/qualified.json' for i in range(1, count+1)]
            if not all(path.exists() for path in certificates):
                missing.append(tag)
                continue
            with np.load(root/tag/'root_01/density.npz') as data:
                bank = {key: data[key] for key in data.files}
            bank['coefficients'] = transform @ bank['coefficients']
            ground = transform @ bank['ground_density_native'] @ transform.T
            densities = []
            for certificate in certificates:
                cert = json.loads(certificate.read_text())
                if cert['native_label'] != 'ALPHA CI DENSITY MATRIX' or not cert['geometry_and_state_identity_qualified']:
                    raise ValueError('unqualified state density')
                with np.load(certificate.parent/'density.npz') as data:
                    densities.append(transform @ data['relaxed_density_native'] @ transform.T)
            bank.update(ground=ground, densities=np.array(densities),
                targets=json.loads(certificates[0].read_text())['target_roots'])
            if bank['targets']['La'] != 1:
                raise ValueError('extension diagnostic requires the qualified La root 1 bank')
            banks[tag] = bank
        if 'VAC' in missing:
            report['prefixes'][str(count)] = dict(status='WAITING_FOR_RELAXED_DENSITIES', missing=missing)
            continue
        rows = []
        for control in controls:
            index = control['frame_index']
            centroid = int(representatives[int(labels[index])])
            row = dict(id=control['id'], cluster=control['cluster'])
            for model, tag in [('VAC', 'VAC'), ('local', control['cluster'])]:
                if tag not in banks:
                    row[model] = None
                    continue
                bank = banks[tag]
                params = {key: bank[key] for key in ['coefficients', 'occupied', 'virtual']}
                params['amplitudes'] = bank['amplitudes'][:count]
                base = bank['excitation_energies_hartree'][:count]
                spectra, weights = [], []
                operators = ([fields[index], fields[centroid]] if model == 'VAC'
                             else [fields[index]-fields[centroid], np.zeros_like(overlap)])
                for operator in operators:
                    coupling = project_ground_and_tda_one_body(operator, **params)
                    diagonal = relaxed_local_excitation_change(operator, bank['ground'], bank['densities'], overlap)
                    matrix = coupling.copy()
                    matrix[np.arange(1, count+1), np.arange(1, count+1)] = diagonal
                    matrix += np.diag(np.r_[0., base])
                    endpoint = 'member' if not spectra else 'representative'
                    matrices[count, control['id'], model, endpoint] = matrix
                    energies, weight = spectrum(base, coupling, diagonal)
                    spectra.append(energies)
                    weights.append(weight)
                row[model] = {state: float((spectra[0]-spectra[1])[target-1]*EV)
                              for state, target in bank['targets'].items()}
                row[model+'_minimum_assignment_weight'] = float(np.min(weights))
                row[model+'_target_assignment_weights'] = {
                    state: [float(weight[target]) for weight in weights]
                    for state, target in bank['targets'].items()}
            for state in ['Lb', 'La']:
                row[state+'_direct_ev'] = native[control['id']][state+'_direct_fluctuation_ev']
            rows.append(row)
        summary = {}
        for model in ['VAC', 'local']:
            usable = [row for row in rows if row[model] is not None]
            summary[model] = {state: dict(controls=len(usable),
                MAE_ev=float(np.mean([abs(row[model][state]-row[state+'_direct_ev']) for row in usable])) if usable else None,
                signed_error_ev=float(np.mean([row[model][state]-row[state+'_direct_ev'] for row in usable])) if usable else None)
                for state in ['Lb', 'La']}
        report['prefixes'][str(count)] = dict(status='PARTIAL' if missing else 'COMPLETE',
            missing=missing, results=rows, summary=summary)
        print(count, json.dumps(summary), flush=True)
    report['La_extension_diagnostics'] = []
    for small, large in [(8, 16), (16, 24)]:
        for control in controls:
            for model in ['VAC', 'local']:
                member_key = large, control['id'], model, 'member'
                if member_key not in matrices:
                    continue
                endpoints = {}
                for endpoint in ['member', 'representative']:
                    endpoints[endpoint] = diagnose_extension(
                        matrices[small, control['id'], model, endpoint],
                        matrices[large, control['id'], model, endpoint], 1)
                report['La_extension_diagnostics'].append(dict(
                    control=control['id'], model=model, small=small, large=large,
                    fluctuation_change_ev=endpoints['member']['excitation_shift_ev']
                        -endpoints['representative']['excitation_shift_ev'], **endpoints))
    output = root/'analysis/state_space_controls.json'
    temporary = output.with_suffix('.tmp')
    temporary.write_text(json.dumps(report, indent=2)+'\n')
    temporary.replace(output)


if __name__ == '__main__':
    main()
