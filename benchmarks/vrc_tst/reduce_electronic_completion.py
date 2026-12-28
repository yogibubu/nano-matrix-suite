"""Reduce a completed finite electronic acquisition, without new QM calls.

Calibrate the bounded electronic mixing fraction on the acquired radial
reference, subtract isolated-fragment forces in their proper frames, and
export complete E/G targets. Excluded configurations retain their roles.
This stage does not qualify an intermolecular fit or predict reaction rates.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np


def _training_completion(folder, request, additional_requests):
    """Merge only authorized supplements; retain every original role and order."""
    jobs=list(request['jobs'])
    result_roots={job['id']:folder/'results' for job in jobs}
    additional_provenance=[]
    if additional_requests:
        from matrix_core.calculation_launch import read_calculation_authorization_bundle
        parent_hash=hashlib.sha256((folder/'request.json').read_bytes()).hexdigest()
        endpoint_keys=('operation','basis','charge','multiplicity','active_orbitals',
                       'active_electrons','ontop_functional','grids_level','atoms')
        reference=next(j for j in jobs if j['id'].startswith('mc_dimer'))
        for path in map(Path,additional_requests):
            extra=json.loads(path.read_text())
            plan,_=read_calculation_authorization_bundle(path.parent/'authorization.json')
            if (Path(plan.input_path)!=path.resolve()
                    or plan.input_sha256!=hashlib.sha256(path.read_bytes()).hexdigest()
                    or extra.get('parent_request_sha256')!=parent_hash):
                raise ValueError('supplement does not match the authorized parent acquisition')
            for job in extra['jobs']:
                if (job['id']in result_roots or job.get('role')!='training_completion'
                        or any(job.get(key)!=reference.get(key) for key in endpoint_keys)):
                    raise ValueError('supplement must retain the method and add unique training points only')
                jobs.append(job);result_roots[job['id']]=path.parent/'results'
            additional_provenance.append(dict(request=str(path.resolve()),plan_sha256=plan.sha256))
    return jobs, result_roots, additional_provenance


def _qualify_internal_reference(record, result_path, audits):
    """Require native qualification or a matching immutable legacy audit."""
    native = record['result'].get('reference_internal_stability')
    if native is not None:
        if native.get('internally_stable') is not True:
            raise ValueError('internally unstable electronic reference')
        return dict(source='endpoint acquisition', qualification=native)
    checkpoint = result_path.with_name('reference.chk')
    fingerprint = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    matching = [a for a in audits if a.get('source_checkpoint_sha256') == fingerprint]
    if not matching or any(a.get('stable_within_declared_symmetry') is not True for a in matching):
        raise ValueError('missing or failed immutable internal-reference stability audit')
    return dict(source='immutable checkpoint audit', checkpoint_sha256=fingerprint,
                internally_stable=True)


def reduce(root, output, override_results=None, additional_requests=(), reference_stability_audits=()):
    from matrix_core import atomic_json_write
    from matrix_chem import read_oracle_sonic_contract
    from matrix_smith import read_gic_definition_from_xyzin
    from matrix_kinetics import compile_oracle_smith_surfaces
    from matrix_pyscf.parameter_response import rigid_fragment_interaction, linear_parameter_energy_gradient
    from matrix_architect.capture_refit import fit_bounded_radial_hybrid
    folder = root/'electronic_completion'
    request = json.loads((folder/'request.json').read_text())
    jobs, result_roots, additional_provenance = _training_completion(
        folder, request, additional_requests)
    records = {};record_paths={};response_qualification={};stability_qualification={}
    stability_audits=[]
    for path in reference_stability_audits:
        stability_audits.extend(json.loads(Path(path).read_text())['points_audit'])
    overrides = () if override_results is None else ((override_results,) if isinstance(override_results,Path) else tuple(override_results))
    for job in jobs:
        path = result_roots[job['id']]/job['id']/'result.json'
        for directory in overrides:
            override = directory/job['id']/'result.json'
            if override.exists():
                path = override
        if not path.exists():
            raise RuntimeError('acquisition incomplete: '+job['id'])
        record = json.loads(path.read_text())
        actual = record['input']
        expected = hashlib.sha256(json.dumps(actual, sort_keys=True).encode()).hexdigest()
        # A separately authorized subgroup run may replace the same physical
        # electronic point. Geometry, method, basis, state and role must agree.
        physical = lambda value: {k:v for k,v in value.items() if k not in (
            'symmetry_subgroup', 'electronic_reference_checkpoint', 'electronic_reference_sha256')}
        if record['input_sha256'] != expected or physical(actual) != physical(job):
            raise ValueError('electronic result does not match immutable acquisition: '+job['id'])
        if job['operation']=='mcpdft-endpoints':
            if job['role'] in ('training','excluded','training_completion'):
                stability_qualification[job['id']]=_qualify_internal_reference(record,path,stability_audits)
            flag=record['result'].get('gradient_response_converged')
            if flag is None:
                log=path.with_name('electronic.log')
                text=log.read_text()if log.exists()else''
                matches=re.findall(r'Lagrange multiplier determination (not converged|converged) after (\d+) iterations',text)
                if not matches or matches[-1][0]!='converged':
                    raise ValueError('unqualified MC-PDFT gradient response: '+job['id'])
                response_qualification[job['id']]=dict(converged=True,source='native response log',
                    log_sha256=hashlib.sha256(log.read_bytes()).hexdigest(),iterations=int(matches[-1][1]))
            elif flag is not True:
                raise ValueError('failed MC-PDFT gradient response: '+job['id'])
            else:response_qualification[job['id']]=record['result']['gradient_response']
        records[job['id']] = record
        record_paths[job['id']] = path
    public = json.loads((root/'public_command/request.json').read_text())
    coordinate_file = Path(public['coordinate_file'])
    if hashlib.sha256(coordinate_file.read_bytes()).hexdigest() != request['coordinate_file_sha256']:
        raise ValueError('frozen coordinate description changed after acquisition')
    binding = compile_oracle_smith_surfaces(read_oracle_sonic_contract(coordinate_file),
        read_gic_definition_from_xyzin(coordinate_file), public['masses_amu'], [3., 6.])
    if binding.coordinate_id != request['coordinate_id']:
        raise ValueError('ORACLE/SMITH binding changed after acquisition')
    fragments = [np.array(group)-1 for group in binding.fragment_atoms]
    dimer_jobs=[j for j in jobs if j['operation']=='mcpdft-endpoints'
                and j['role']in ('training','excluded','training_completion')]
    from matrix_pyscf.electronic_sector import checkpoint_electronic_sector, require_common_electronic_sector
    state_sectors = {}
    for i, job in enumerate(dimer_jobs[:len(request['radial_nodes_angstrom'])]):
        reference_id = f'cc_radial_{i:02d}'
        state_sectors[job['id']] = require_common_electronic_sector(
            checkpoint_electronic_sector(record_paths[job['id']].with_name('reference.chk')),
            checkpoint_electronic_sector(record_paths[reference_id].with_name('reference.chk')))
    endpoint = {}
    for name in ('pdft', 'casscf'):
        references = []
        for i, indices in enumerate(fragments):
            record = records[f'mc_fragment_{i}']
            references.append(dict(atom_indices_zero_based=indices,
                coordinates_angstrom=record['input']['coordinates_angstrom'],
                energy_hartree=record['result'][f'energy_{name}_hartree'],
                gradient_hartree_per_bohr=record['result'][f'gradient_{name}_hartree_per_bohr']))
        endpoint[name] = [rigid_fragment_interaction(
            records[job['id']]['result'][f'energy_{name}_hartree'],
            records[job['id']]['result'][f'gradient_{name}_hartree_per_bohr'],
            records[job['id']]['input']['coordinates_angstrom'], references) for job in dimer_jobs]
    separated_cc = sum(records[f'cc_fragment_{i}']['result']['energy_hartree'] for i in range(len(fragments)))
    reference_cc = np.array([records[f'cc_radial_{i:02d}']['result']['energy_hartree']-separated_cc for i in range(5)])
    source_inputs = {key: value['input_sha256'] for key,value in records.items()}
    source_results = {key: hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
                      for key,value in records.items()}
    source_id = hashlib.sha256(json.dumps(source_results,sort_keys=True).encode()).hexdigest()
    hybrid, calibration = fit_bounded_radial_hybrid(request['radial_nodes_angstrom'],
        [v[0] for v in endpoint['pdft'][:5]], [v[0] for v in endpoint['casscf'][:5]],
        reference_cc, provenance=source_id)
    geometries = np.array([records[j['id']]['input']['coordinates_angstrom'] for j in dimer_jobs])
    a, b = request['reference_contact_atoms_zero_based']
    energies, gradients = [], []
    for xyz, p0, p1 in zip(geometries, endpoint['pdft'], endpoint['casscf']):
        delta = xyz[a]-xyz[b]; radius = np.linalg.norm(delta)
        value, first, _ = hybrid.jets(radius)
        parameter_gradient = np.zeros_like(xyz)
        parameter_gradient[a] = first*delta/radius*.529177210903
        parameter_gradient[b] = -parameter_gradient[a]
        e, g = linear_parameter_energy_gradient(*p0, *p1, value, parameter_gradient.ravel())
        energies.append(e); gradients.append(g)
    excluded = [i for i,j in enumerate(dimer_jobs)if j['role']=='excluded']
    if excluded != list(range(12, 16)):
        raise ValueError('acquisition roles differ from declared twelve-plus-four design')
    output.mkdir(parents=True, exist_ok=True)
    np.savez(output/'interaction_targets.npz', xyz_angstrom=geometries,
        energy_hartree=energies, gradient_hartree_per_bohr=gradients,
        validation_indices=excluded, radial_reference_hartree=reference_cc)
    atomic_json_write(output/'calibration.json', dict(source_sha256=source_id,
        source_input_sha256=source_inputs,
        source_result_sha256=source_results,additional_authorized_requests=additional_provenance,
        dimer_job_ids=[j['id']for j in dimer_jobs],dimer_roles=[j['role']for j in dimer_jobs],
        gradient_response_qualification=response_qualification,
        internal_reference_stability=stability_qualification,
        radial_electronic_sectors=state_sectors,
        coefficients=list(hybrid.coefficients), scale_angstrom=hybrid.scale_angstrom,
        calibration=calibration, excluded_indices=excluded, electronic_points=len(records),
        hybrid_convention=request['jobs'][0]['ontop_functional']+' average with CASSCF',
        gradient_convention='complete chain rule including the geometry-dependent mixing fraction',
        active_space_scope=request['active_space_scope'],
        reference_basis='aug-cc-pVTZ; frozen core; no counterpoise',
        qualified_interaction_fit=False), allow_nan=False)
    return calibration


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--override-results', type=Path, action='append',
                        help='separately authorized results at identical electronic points')
    parser.add_argument('--additional-request',type=Path,action='append',default=[],
                        help='separately authorized finite training completion; controls remain excluded')
    parser.add_argument('--reference-stability-audit',type=Path,action='append',default=[],
                        help='immutable checkpoint stability audit for legacy dimer results')
    args = parser.parse_args()
    print(json.dumps(reduce(args.root,args.output,args.override_results,args.additional_request,
                           args.reference_stability_audit),indent=2))
