#!/usr/bin/env python3
"""Audit the existing common-vacuum PMM cache without new electronic jobs.

Reconstruct fields directly from saved native input coordinates; compare the
atomic-operator and independent AO/MO contractions; separate first-order
diagonal shifts from retained-state mixing. All alternative quantities here
are diagnostics, never replacements for the production PMM cache.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from matrix_apoc.pmm import (
    assign_pmm_roots,
    load_pmm_reference,
    tda_transition_overlaps,
)
from matrix_gaussian.scf_checkpoint import (
    overlap_from_complete_orbitals,
    read_gaussian_binary_arrays,
)
from matrix_zaff.tip3p_fb import ANGSTROM_TO_BOHR, tip3p_fb_parameters

EV = 27.211386245988
GDV_BOHR_ANGSTROM = .529177210903


def input_geometry(text):
    body = text.split('\n0 1\n', 1)[1].splitlines()
    solute = np.array([s.split()[1:] for s in body[:16]], float)
    k = 16
    while not body[k].strip():
        k += 1
    end = k
    while body[end].strip():
        end += 1
    return solute, np.array([s.split() for s in body[k:end]], float)


def project_mo_operator(mo, x, occupied, virtual):
    oo = mo[np.ix_(occupied, occupied)]
    vv = mo[np.ix_(virtual, virtual)]
    return (np.einsum('ria,ab,sib->rs', x, vv, x, optimize=True)
            - np.einsum('ria,ji,sja->rs', x, oo, x, optimize=True))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_directory', type=Path)
    p.add_argument('--direct-controls', type=Path,
                   help='collected native-control snapshot, including its PMM model identity')
    args = p.parse_args()
    root = args.run_directory
    out = root/'audit'; out.mkdir(exist_ok=True)
    ref = load_pmm_reference(root/'reference_isolated/reference.npz')
    with np.load(root/'reference_isolated/reference.npz') as z:
        c, x, oi, va = (z[k] for k in ['coefficients', 'amplitudes', 'occupied', 'virtual'])
    s = overlap_from_complete_orbitals(c)
    occupied, virtual = np.unique(oi), np.unique(va)
    x = x.reshape(len(x), len(occupied), len(virtual))
    from matrix_gaussian.fchk import _read_fchk_blocks
    b = _read_fchk_blocks(root/'reference_isolated/reference.fchk')
    atom = []
    for shell, site in zip(b['Shell types'], b['Shell to atom map']):
        shell = int(shell)
        n = 4 if shell == -1 else (2*abs(shell)+1 if shell < -1 else (shell+1)*(shell+2)//2)
        atom.extend([int(site)-1]*n)
    atom = np.array(atom)
    with np.load(root/'membership.npz') as z:
        labels, replica, reps = (z[k] for k in ['labels', 'replica_indices', 'representative_indices'])
    with np.load(root/'results/pmm_absolute.npz') as z:
        cached = z['absolute_energies_ev']
        vectors = z['eigenvectors']
    fields = np.empty((len(labels), len(ref.coordinates_bohr)))
    raw_frames = {}
    checks = {}
    triplet = tip3p_fb_parameters().charges_e
    for r in np.unique(replica):
        with np.load(root/'frames'/f'replica_{r}.npz') as z:
            xyz = z['frames_bohr']/(ANGSTROM_TO_BOHR*GDV_BOHR_ANGSTROM)
        raw_frames[int(r)] = xyz
        points = xyz[:, 16:]
        q = np.tile(triplet, points.shape[1]//3)
        # Independent direct Coulomb sum, with no APOC potential helper.
        fields[replica == r] = (q[None, None, :]/np.linalg.norm(
            ref.coordinates_bohr[None, :, None, :]-points[:, None], axis=-1)).sum(axis=-1)
    perturbation = np.einsum('fa,aij->fij', fields, ref.atomic_root_operators)
    diagonal = np.diagonal(perturbation, axis1=1, axis2=2)*EV
    h = np.diag(ref.excitation_energies_hartree)+perturbation
    reconstructed = np.empty_like(cached)
    for i, matrix in enumerate(h):
        e, u = np.linalg.eigh(matrix)
        reconstructed[i] = e[assign_pmm_roots(u)]*EV
    checks['absolute_cache_max_residual_ev'] = float(abs(reconstructed-cached).max())
    checks['constant_potential_operator_residual'] = float(abs(ref.atomic_root_operators.sum(axis=0)).max())
    checks['reference_has_zero_external_field'] = bool(not len(ref.point_charges_electron)
        and not np.any(ref.reference_atomic_potential_hartree_per_electron))
    checks['representative_delta_max_ev'] = float(abs((cached-cached[reps[labels]])[reps]).max())
    plan = json.loads((root/'control_plan.json').read_text())
    controls = []
    ao_checks = []
    for control in plan['controls']:
        i = control['frame_index']; r = control['replica']; local = control['local_index']
        path = root/'inputs'/f"{control['id']}.gjf"
        # The same control inputs may be stored only in their native host batch.
        if not path.exists():
            path = root/'audit_inputs'/f"controls_{control['host']}.gjf"
        if not path.exists():
            path = root/'controls'/f"controls_{control['host']}.gjf"
        if path.exists():
            sections = path.read_text().split('--Link1--')
            section = next(t for t in sections if f"%Chk={control['id']}.chk" in t)
            solute, pc = input_geometry(section)
            checks[control['id']+'_solute_bohr_residual'] = float(abs(solute/GDV_BOHR_ANGSTROM-ref.coordinates_bohr).max())
            checks[control['id']+'_bath_bohr_residual'] = float(abs(pc[:, :3]/GDV_BOHR_ANGSTROM-raw_frames[r][local, 16:]).max())
            checks[control['id']+'_charge_residual'] = float(abs(pc[:, 3]-np.tile(triplet, len(pc)//3)).max())
        # Independent AO anticommutator, then MO contraction and TDA projection.
        phi = fields[i, atom]
        ao = -.5*s*(phi[:, None]+phi[None, :])
        projected = project_mo_operator(c.T @ ao @ c, x, occupied, virtual)
        ao_checks.append(float(abs(projected-perturbation[i]).max()))
        k = int(labels[i]); rep = reps[k]
        row = {'id': control['id'], 'cluster': control['cluster']}
        for state, index in [('Lb', 1), ('La', 0)]:
            delta = cached[i, index]-cached[rep, index]
            linear_delta = diagonal[i, index]-diagonal[rep, index]
            row[state] = {'pmm_delta_ev': float(delta), 'diagonal_delta_ev': float(linear_delta),
                'mixing_delta_ev': float(delta-linear_delta),
                'reference_character': float(abs(vectors[i, index, index])),
                'representative_character': float(abs(vectors[rep, index, index]))}
        controls.append(row)
    checks['independent_AO_projection_max_residual_hartree'] = max(ao_checks)
    # Independent native dipole diagnostic of the atomic-potential approximation.
    # Root phases are arbitrary; compare both signs, retaining norm errors.
    dipoles = read_gaussian_binary_arrays(root/'reference_isolated/reference.faf',
        labels=['ETRAN ELECTRIC TRANSITION DIPOLE (L)'])
    native_mu = dipoles['ETRAN ELECTRIC TRANSITION DIPOLE (L)'].values.reshape(-1, 3)
    projected_mu = []
    for direction in range(3):
        position = ref.coordinates_bohr[atom, direction]
        ao_mu = -.5*s*(position[:, None]+position[None, :])
        mo_mu = c[:, occupied].T @ ao_mu @ c[:, virtual]
        projected_mu.append(np.sqrt(2.)*np.einsum('ria,ia->r', x, mo_mu))
    projected_mu = np.array(projected_mu).T
    dipole_report = []
    for i, (native, projected) in enumerate(zip(native_mu, projected_mu)):
        phase = 1 if np.dot(native, projected) >= 0 else -1
        dipole_report.append({'root': i+1, 'native_au': native.tolist(),
            'mulliken_au': (phase*projected).tolist(),
            'native_norm_au': float(np.linalg.norm(native)),
            'mulliken_norm_au': float(np.linalg.norm(projected)),
            'relative_vector_error': float(np.linalg.norm(native-phase*projected)/np.linalg.norm(native))})
    clusters = []
    summary = json.loads((root/'results/summary.json').read_text())
    for k, rep in enumerate(reps):
        mask = labels == k; population = float(mask.mean())
        row = {'cluster': f'C{k+1:03d}', 'population': population}
        with np.load(root/'references'/f'C{k+1:03d}'/'reference.npz') as z:
            cc, xx = z['coefficients'], z['amplitudes'].reshape(x.shape)
        cross = c.T @ s @ cc
        fingerprint = tda_transition_overlaps(x, xx,
            cross[np.ix_(occupied, occupied)], cross[np.ix_(virtual, virtual)])
        order = assign_pmm_roots(fingerprint)
        for state, index in [('Lb', 1), ('La', 0)]:
            origin = ref.excitation_energies_hartree[index]*EV
            shifts = cached[:, index]-origin
            delta = shifts[mask]-shifts[rep]
            ld = diagonal[mask, index]-diagonal[rep, index]
            mix = shifts-diagonal[:, index]
            weights = vectors[rep, :, index]**2
            row[state] = {'centroid_pmm_shift_ev': float(shifts[rep]),
                'mean_absolute_pmm_shift_ev': float(shifts[mask].mean()),
                'centroid_diagonal_shift_ev': float(diagonal[rep, index]),
                'centroid_mixing_shift_ev': float(mix[rep]),
                'mean_diagonal_delta_ev': float(ld.mean()),
                'mean_mixing_delta_ev': float((delta-ld).mean()),
                'mean_delta_ev': float(delta.mean()), 'sd_delta_ev': float(delta.std()),
                'contribution_to_weighted_delta_ev': float(population*delta.mean()),
                'representative_root_weights': weights.tolist(),
                'direct_centroid_root': int(order[index]+1),
                'direct_centroid_fingerprint_overlap': float(abs(fingerprint[index, order[index]])),
                'accurate_anchor_minus_pmm_ev': float(summary['clusters'][k][state+'_TDA_centroid_excitation_ev']-cached[rep, index])}
        clusters.append(row)
    report = {'electronic_reference': 'isolated solute', 'no_new_electronic_jobs': True,
        'checks': checks, 'controls': controls, 'clusters': clusters,
        'native_transition_dipole_diagnostic': dipole_report,
        'eigenvalues_reference_ev': (ref.excitation_energies_hartree*EV).tolist()}
    assert checks['absolute_cache_max_residual_ev'] < 1e-10
    assert checks['independent_AO_projection_max_residual_hartree'] < 1e-10
    assert checks['constant_potential_operator_residual'] < 1e-10
    assert checks['reference_has_zero_external_field']
    assert checks['representative_delta_max_ev'] == 0
    for key, value in checks.items():
        if key.endswith('solute_bohr_residual'):
            assert value < 1e-7, key
        if key.endswith(('bath_bohr_residual', 'charge_residual')):
            assert value < 1e-10, key
    report['numerical_implementation_checks'] = 'PASS'
    if args.direct_controls:
        snapshot = json.loads(args.direct_controls.read_text())
        direct = {row['id']: row for row in snapshot['results']}
        with np.load(root/'results/pmm_absolute.npz') as z:
            expected_model = str(z['model']); expected_identity = str(z['identity_sha256'])
        for row in controls:
            if row['id'] not in direct:
                continue
            native = direct[row['id']]
            assert native['pmm_model'] == expected_model
            assert native['pmm_cache_identity_sha256'] == expected_identity
            for state in ['Lb', 'La']:
                value = native[state+'_direct_fluctuation_ev']
                delta = row[state]['pmm_delta_ev']
                assert abs(delta-native[state+'_PMM_fluctuation_ev']) < 1e-10
                row[state].update(direct_tda_delta_ev=value, error_ev=delta-value,
                    native_transition_density_overlap=native[state+'_transition_density_overlap'])
        metrics = {}
        for state in ['Lb', 'La']:
            used = [row[state] for row in controls if 'direct_tda_delta_ev' in row[state]]
            metrics[state] = {'controls': len(used),
                'pmm_MAE_ev': sum(abs(row['error_ev']) for row in used)/len(used),
                'zero_fluctuation_MAE_ev': sum(abs(row['direct_tda_delta_ev']) for row in used)/len(used)}
        report['direct_control_metrics'] = metrics
        report['direct_control_snapshot_status'] = snapshot['status']
        report['physical_accuracy_status'] = 'NOT QUALIFIED: significant direct-control errors'
    (out/'implementation_audit.json').write_text(json.dumps(report, indent=2)+'\n')
    np.savez_compressed(out/'decomposition.npz', diagonal_shift_ev=diagonal,
                        perturbation_hartree=perturbation)
    print(json.dumps(checks), flush=True)
    print(json.dumps(clusters), flush=True)


if __name__ == '__main__':
    main()
