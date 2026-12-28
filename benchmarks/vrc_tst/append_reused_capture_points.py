"""Append authorized saved E/G observations without new electronic acquisition.

The original data and exclusion indices remain unchanged. A separate, explicit
user authorization lists the saved validation observations promoted to training.
Other points from the same check remain excluded. Calibration and fragment-force
subtraction reuse their existing owners.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def fingerprint(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


def approved_promotions(plan, request_path, request, approval):
    source_hash = hashlib.sha256(request_path.read_bytes()).hexdigest()
    approved = approval.get('promoted_training_ids', [])
    validation_only = approval.get('validation_only') is True
    ids = [j['id'] for j in request['jobs']]
    if (Path(plan.input_path) != request_path.resolve() or plan.input_sha256 != source_hash
            or approval.get('source_request_sha256') != source_hash
            or approval.get('schema') != 'matrix.saved-observation-role-authorization.v1'
            or not approval.get('authorized_by') or not isinstance(approved, list)
            or (not approved and not (validation_only and request.get('validation_only') is True))
            or (validation_only and bool(approved))
            or not all(isinstance(v, str) for v in approved)
            or len(set(ids)) != len(ids) or len(set(approved)) != len(approved)
            or not set(approved).issubset(ids)):
        raise ValueError('explicit matching source and saved-observation role authorization required')
    return approved


def append(root, base, check, authorization, output):
    from matrix_architect.capture_refit import BoundedRadialHybrid
    from matrix_chem import read_oracle_sonic_contract
    from matrix_core.calculation_launch import read_calculation_authorization_bundle
    from matrix_kinetics import compile_oracle_smith_surfaces
    from matrix_pyscf.parameter_response import rigid_fragment_interaction, linear_parameter_energy_gradient
    from matrix_smith import read_gic_definition_from_xyzin
    from reduce_electronic_completion import _qualify_internal_reference

    f = root / 'electronic_completion'
    original = json.loads((f / 'request.json').read_text())
    request_path = check / 'request.json'
    request = json.loads(request_path.read_text())
    plan, _ = read_calculation_authorization_bundle(check / 'authorization.json')
    approval = json.loads(authorization.read_text())
    approved = approved_promotions(plan, request_path, request, approval)
    if output.exists():
        raise FileExistsError('write a new data version; never overwrite existing observations')
    calibration = json.loads((base / 'calibration.json').read_text())
    public = json.loads((root / 'public_command/request.json').read_text())
    coordinates = Path(public['coordinate_file'])
    if hashlib.sha256(coordinates.read_bytes()).hexdigest() != original['coordinate_file_sha256']:
        raise ValueError('the original coordinate binding changed')
    binding = compile_oracle_smith_surfaces(read_oracle_sonic_contract(coordinates),
        read_gic_definition_from_xyzin(coordinates), public['masses_amu'], [3., 6.])
    groups = [np.asarray(group, int)-1 for group in binding.fragment_atoms]
    hybrid = BoundedRadialHybrid(tuple(calibration['coefficients']),
                                calibration['scale_angstrom'], calibration['source_sha256'])
    data = dict(np.load(base / 'interaction_targets.npz'))
    # Resolve fragment references by immutable content, including repaired runs.
    fragments = []
    for i in range(len(groups)):
        name = f'mc_fragment_{i}'
        expected = calibration['source_result_sha256'][name]
        matches = [p for p in root.parent.rglob(name + '/result.json')
                   if fingerprint(json.loads(p.read_text())) == expected]
        if not matches:
            raise ValueError('missing immutable calibrated fragment reference: ' + name)
        fragments.append(json.loads(matches[0].read_text()))
    reference_job = next(j for j in original['jobs'] if j['id'].startswith('mc_dimer'))
    method_keys = ('operation', 'atoms', 'basis', 'charge', 'multiplicity',
                   'active_orbitals', 'active_electrons', 'ontop_functional', 'grids_level')
    extra_xyz, extra_e, extra_g, provenance = [], [], [], []
    excluded = data['validation_indices'].tolist()
    for job in request['jobs']:
        path = check / 'results' / job['id'] / 'result.json'
        record = json.loads(path.read_text())
        if (record['input_sha256'] != fingerprint(record['input'])
                or record['input'] != job
                or any(job.get(k) != reference_job.get(k) for k in method_keys)
                or record['result'].get('gradient_response_converged') is not True):
            raise ValueError('saved E/G observation does not match its qualified acquisition')
        _qualify_internal_reference(record, path, [])
        xyz = np.asarray(job['coordinates_angstrom'], float)
        if job['id'] in approved and any(np.allclose(xyz, original_xyz, rtol=0., atol=1.e-10)
                for original_xyz in data['xyz_angstrom'][data['validation_indices']]):
            raise ValueError('an original excluded geometry cannot be relabeled through an appended duplicate')
        endpoints = []
        for name in ('pdft', 'casscf'):
            refs = [dict(atom_indices_zero_based=group,
                         coordinates_angstrom=ref['input']['coordinates_angstrom'],
                         energy_hartree=ref['result'][f'energy_{name}_hartree'],
                         gradient_hartree_per_bohr=ref['result'][f'gradient_{name}_hartree_per_bohr'])
                    for group, ref in zip(groups, fragments)]
            endpoints.append(rigid_fragment_interaction(
                record['result'][f'energy_{name}_hartree'],
                record['result'][f'gradient_{name}_hartree_per_bohr'], xyz, refs))
        a, b = original['reference_contact_atoms_zero_based']
        delta = xyz[a] - xyz[b]
        radius = np.linalg.norm(delta)
        value, first, _ = hybrid.jets(radius)
        dp = np.zeros_like(xyz)
        dp[a] = first * delta / radius * .529177210903
        dp[b] = -dp[a]
        energy, gradient = linear_parameter_energy_gradient(*endpoints[0], *endpoints[1], value, dp.ravel())
        index = len(data['xyz_angstrom']) + len(extra_xyz)
        role = 'training' if job['id'] in approved else 'excluded'
        if role == 'excluded':
            excluded.append(index)
        extra_xyz.append(xyz)
        extra_e.append(energy)
        extra_g.append(gradient)
        provenance.append(dict(index=index, id=job['id'], role=role,
                               original_role=job.get('role'),
                               source_result_sha256=fingerprint(record), source=str(path)))
    data['xyz_angstrom'] = np.concatenate((data['xyz_angstrom'], extra_xyz))
    data['energy_hartree'] = np.r_[data['energy_hartree'], extra_e]
    data['gradient_hartree_per_bohr'] = np.concatenate((data['gradient_hartree_per_bohr'], extra_g))
    data['validation_indices'] = np.asarray(excluded, int)
    output.mkdir(parents=True)
    np.savez(output / 'interaction_targets.npz', **data)
    (output / 'calibration.json').write_text(json.dumps(dict(calibration,
        appended_observations=provenance, role_authorization=approval,
        parent_data_sha256=hashlib.sha256((base / 'interaction_targets.npz').read_bytes()).hexdigest(),
        target_data_sha256=hashlib.sha256((output / 'interaction_targets.npz').read_bytes()).hexdigest(),
        dimer_job_ids=[*calibration['dimer_job_ids'], *[v['id'] for v in provenance]],
        dimer_roles=[*calibration['dimer_roles'], *[v['role'] for v in provenance]],
        electronic_points=calibration['electronic_points']+len(provenance),
        excluded_indices=excluded, new_electronic_jobs=0), indent=2))
    return dict(observations=len(data['xyz_angstrom']), excluded_indices=excluded,
                promoted_training_ids=approved, new_electronic_jobs=0)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'base', 'check', 'authorization', 'output'):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    print(json.dumps(append(**vars(args)), indent=2))
