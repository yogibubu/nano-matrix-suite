"""General saved-data capture fitting; no electronic acquisition is performed.

All numerical work is restricted to MAC-STUDIO. Complete configurations keep
their frozen training/control roles throughout calibration and fitting.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

from two_molecular_reactions import host_identity


def stage(case_path, root, *, root_followed=False):
    import numpy as np
    from matrix_core import atomic_json_write, sha256_file
    from matrix_pyscf.reference_precision import verify_reference_force_precision
    from matrix_pyscf.parameter_response import rigid_fragment_interaction
    from matrix_smith.fragment_response import relative_rigid_fragment_tangent_frames

    host_identity()
    out = root/('fit_root_followed' if root_followed else 'fit'); out.mkdir(exist_ok=True)
    case = json.loads(case_path.read_text())
    construction = json.loads((root/'construction.json').read_text())
    request_path = root/'electronic/request.json'
    request = json.loads(request_path.read_text())
    identity = dict(case_sha256=sha256_file(case_path), request_sha256=sha256_file(request_path),
                    coordinate_file_sha256=sha256_file(root/'complex.xyzin'))
    if root_followed:
        identity['root_request_sha256'] = sha256_file(root/'root_replay_request.json')
        replay = json.loads((root/'root_replay_request.json').read_text())
        replay_jobs = {j['id']: j for j in replay['jobs']}
    if (out/'stage.json').exists():
        prior = json.loads((out/'stage.json').read_text())
        if prior['inputs'] != identity:
            raise ValueError('saved observation stage has different input identities')
        return
    packets = {}
    sources = {}
    for job in request['jobs']:
        source = root/('root_followed' if root_followed else 'electronic/results')/job['id']/'result.json'
        packet = json.loads(source.read_text())
        if packet['input'] != job or (not root_followed and packet['input_sha256'] != hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()):
            raise ValueError('electronic job identity changed')
        result = packet['result']
        if root_followed:
            from matrix_pyscf.reference_replay import replay_reference
            # The native read-only completed-result branch verifies source
            # identities, root search, continuity and force precision.
            replay_reference(replay_jobs[job['id']], source.parent,
                             compute_host=replay['host'], processors=1)
        verify_reference_force_precision(result['reference_force_precision'])
        if not result['reference_internal_stability']['internally_stable']:
            raise ValueError('unstable electronic reference')
        packets[job['id']] = result
        sources[job['id']] = sha256_file(source)
    groups = [np.array(g)-1 for g in construction['fragment_atoms']]
    fragments = [j for j in request['jobs'] if j['role'] == 'separated_fragment']
    molecular = [j for j in request['jobs'] if j['role'] != 'separated_fragment']
    xyz = np.array([j['coordinates_angstrom'] for j in molecular])
    frames = relative_rigid_fragment_tangent_frames(xyz, groups)
    energies, gradients = [], []
    for job in molecular:
        block_e, block_g = [], []
        for endpoint in ('pdft', 'casscf'):
            separated = [dict(atom_indices_zero_based=ix, coordinates_angstrom=f['coordinates_angstrom'],
                energy_hartree=packets[f['id']]['energy_'+endpoint+'_hartree'],
                gradient_hartree_per_bohr=packets[f['id']]['gradient_'+endpoint+'_hartree_per_bohr'])
                for ix, f in zip(groups, fragments)]
            result = packets[job['id']]
            e, g = rigid_fragment_interaction(result['energy_'+endpoint+'_hartree'],
                result['gradient_'+endpoint+'_hartree_per_bohr'], job['coordinates_angstrom'], separated)
            block_e.append(e); block_g.append(g)
        energies.append(block_e); gradients.append(block_g)
    energies = np.array(energies); gradients = np.array(gradients)
    derivatives = np.einsum('nka,nea->nek', frames, gradients)
    held = np.array([i for i,j in enumerate(molecular) if j['role'] == 'excluded'])
    ia, ib = case['reference_atoms_zero_based']
    radii = np.linalg.norm(xyz[:,ia]-xyz[:,ib], axis=1)
    np.savez_compressed(out/'endpoints.npz', xyz=xyz, frames=frames, energies=energies,
        gradients=gradients, derivatives=derivatives, held=held, radii=radii,
        ids=np.array([j['id'] for j in molecular]), owners=np.array([j['contact_owner'] for j in molecular]))
    rows = []
    for index, radius in enumerate(request['radial_nodes_angstrom']):
        indices = [i for i,j in enumerate(molecular) if j['role']=='training'
                   and j['design_block']=='radial' and j['radial_index']==index]
        reference = -sum(c/radius**p for c,p in zip(case['coefficients_hartree_angstrom_n'],case['powers']))
        rows.append(dict(radius_angstrom=radius, published_radial_hartree=reference,
                         pdft_range_hartree=[float(energies[indices,0].min()),float(energies[indices,0].max())],
                         casscf_range_hartree=[float(energies[indices,1].min()),float(energies[indices,1].max())]))
    report = dict(inputs=identity, electronic_results_sha256=sources, training_count=len(xyz)-len(held),
        excluded_count=len(held), relative_dimension=frames.shape[1], radial_blocks=rows,
        endpoint_energy_range_hartree=[energies.min(0).tolist(),energies.max(0).tolist()],
        maximum_endpoint_relative_gradient_hartree_per_bohr=np.max(abs(derivatives),axis=(0,2)).tolist(),
        radial_reference_scope='published relaxed curve; rigid angular observations; radial-path correspondence must be explicit')
    atomic_json_write(out/'stage.json', report, allow_nan=False)
    print(json.dumps(dict(case=case['id'], **{k:report[k] for k in ('training_count','excluded_count','radial_blocks')})), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', type=Path); parser.add_argument('root', type=Path)
    parser.add_argument('--root-followed', action='store_true')
    args = parser.parse_args()
    stage(args.case.resolve(), args.root.resolve(), root_followed=args.root_followed)
