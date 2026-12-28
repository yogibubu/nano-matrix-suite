"""Finite molecular-generality benchmark using the existing ORACLE/SMITH owners.

Preparation is geometric: no candidate fitted potential selects QM points.
Run only on MAC-STUDIO. Electronic acquisition uses the existing exact-list
PySCF driver and its KeyMaker authorization/checkpoint mechanism.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import socket
import subprocess


def host_identity():
    name = socket.getfqdn()
    computer = subprocess.check_output(['scutil', '--get', 'ComputerName'], text=True).strip()
    if name.lower() != 'mac-2.homenet.telecomitalia.it' or computer != 'Mac Studio di Vincenzo':
        raise RuntimeError('this benchmark is restricted to the verified MAC-STUDIO')
    return dict(fqdn=name, computer_name=computer)


def prepare_case(case_path, root):
    import numpy as np
    from scipy.spatial.transform import Rotation
    from matrix_chem import preprocess_to_enriched_xyz, write_validation_section, read_molecular_symmetry
    from matrix_fragments import write_fragment_build_section, read_fragment_records, write_fragment_electronic_states
    from matrix_oracle import write_oracle_sonic_contract_from_xyzin, reaction_contacts_from_request
    from matrix_smith import write_gic_definition_from_oracle_contract
    from matrix_kinetics import compile_oracle_smith_surfaces
    from matrix_core import atomic_json_write, sha256_file

    host = host_identity()
    case = json.loads(case_path.read_text())
    root.mkdir(parents=True, exist_ok=True)
    target = root/'complex.xyzin'
    if (root/'construction.json').exists():
        saved = json.loads((root/'construction.json').read_text())
        if saved['case_sha256'] != sha256_file(case_path):
            raise ValueError('existing construction belongs to a different case')
        print(json.dumps(dict(case=case['id'], reused=True)), flush=True)
        return
    fragments = case['fragments']
    a, b = [np.array(f['coordinates_angstrom']) for f in fragments]
    # One nonsingular geometric arrangement for every input pair. Reaction
    # sites are enumerated from frozen monomer bonds, never from proximity in
    # this arrangement. The published radial coordinate is separate input.
    a -= a.mean(axis=0)
    b = Rotation.from_euler('xyz', [.23, .41, .17]).apply(b-b.mean(axis=0))
    direction = np.array([.33, .47, .826])
    b += 6.*direction/np.linalg.norm(direction)
    xyz = np.concatenate((a, b)); atoms = sum((f['atoms'] for f in fragments), [])
    source = root/'complex.xyz'
    source.write_text(str(len(atoms))+'\nRigid monomers; declared radial calibration approach\n'+
        '\n'.join(s+' '+' '.join(f'{v:.16g}' for v in x) for s, x in zip(atoms, xyz))+'\n')
    preprocess_to_enriched_xyz(source, target)
    write_fragment_build_section(target)
    records = read_fragment_records(target)
    if len(records) != 2 or [len(f.atoms) for f in records] != [len(a), len(b)]:
        raise ValueError('monomer connectivity does not reproduce the declared fragments')
    write_fragment_electronic_states(target, {r.identifier: (f['charge'], f['multiplicity'])
        for r, f in zip(records, fragments)})
    write_validation_section(target)
    oracle = write_oracle_sonic_contract_from_xyzin(target)
    smith = write_gic_definition_from_oracle_contract(target)
    intent = {}
    for key, value in case['reaction_intent'].items():
        if key.endswith('_fragment_index'):
            key = key.removesuffix('_fragment_index')+'_fragment_id'
            value = records[value].identifier
        intent[key] = value
    contacts = reaction_contacts_from_request(oracle, intent)
    masses = {'H': 1.00782503223, 'C': 12., 'N': 14.00307400443,
              'O': 15.99491461957, 'S': 31.9720711744}
    mass = [masses[s] for s in atoms]
    binding = compile_oracle_smith_surfaces(oracle, smith, mass, [4., 5., 6., 8.],
        reaction_contacts=contacts, coordinate_source=target,
        symmetry_operations=read_molecular_symmetry(target).operations)
    payload = dict(binding.provenance)
    payload.update(schema='matrix.vrc.molecular-generality-construction.v1', host=host,
        case_sha256=sha256_file(case_path), coordinate_file_sha256=sha256_file(target),
        atoms=atoms, masses_amu=mass, fragment_atoms=[list(f.atoms) for f in records],
        coordinate_id=binding.coordinate_id, reaction_intent=intent,
        radial_reference_atoms_zero_based=case['reference_atoms_zero_based'],
        radial_pose_policy='fixed rigid-monomer calibration pose; not the relaxed geometries of the published radial scan',
        kinetic_scope=case['scope'], refinable_sites=[asdict(x) for x in binding.refinable_sites])
    payload = json.loads(json.dumps(payload, default=lambda x: x.tolist(), allow_nan=False))
    atomic_json_write(root/'construction.json', payload, allow_nan=False)
    print(json.dumps(dict(case=case['id'], atoms=len(atoms), contacts=len(contacts.contacts),
        facets=len(binding.surfaces[0]), pivot_seeds=len(binding.refinable_sites),
        electronic_sites=payload['electronic_pivot_seeds'])), flush=True)


def prepare_electronic_plan(case_path, root, *, training_multiplier=1):
    """Freeze one finite, potential-independent design for any supported pair."""
    import numpy as np
    from scipy.stats import qmc
    from matrix_chem import read_oracle_sonic_contract, read_molecular_symmetry
    from matrix_oracle import reaction_contacts_from_request
    from matrix_smith import read_gic_definition_from_xyzin
    from matrix_kinetics import compile_oracle_smith_surfaces
    from matrix_kinetics.vrc_tst import PivotFacet, CanonicalVRC
    from matrix_architect.capture_refit import fixed_inverse_power_radii
    from matrix_core import atomic_json_write, sha256_file, CalculationResources
    from matrix_gui.calculation_gateway import prepare_gateway_command

    host = host_identity()
    if type(training_multiplier) is not int or training_multiplier < 1:
        raise ValueError('positive integer finite geometric-design multiplier required')
    case = json.loads(case_path.read_text())
    construction = json.loads((root/'construction.json').read_text())
    target = root/'electronic/request.json'
    if target.exists():
        request = json.loads(target.read_text())
        if (request['case_sha256'] != sha256_file(case_path)
                or request['training_count'] != 128*training_multiplier):
            raise ValueError('existing electronic plan has a different case')
        print(json.dumps(dict(case=case['id'], electronic_jobs=len(request['jobs']), reused=True)), flush=True)
        return
    coordinate = root/'complex.xyzin'
    if sha256_file(coordinate) != construction['coordinate_file_sha256']:
        raise ValueError('the frozen coordinate construction changed')
    oracle = read_oracle_sonic_contract(coordinate)
    smith = read_gic_definition_from_xyzin(coordinate)
    contacts = reaction_contacts_from_request(oracle, construction['reaction_intent'])
    radii = fixed_inverse_power_radii(*case['published_radial_limits_angstrom'], power=4)
    outer = np.geomspace(float(radii[0]), max(10., 1.5*float(radii[-1])), 4)
    binding = compile_oracle_smith_surfaces(oracle, smith, construction['masses_amu'], outer,
        reaction_contacts=contacts, coordinate_source=coordinate,
        symmetry_operations=read_molecular_symmetry(coordinate).operations)
    reference = np.array(smith.reference_coordinates_angstrom)
    groups = [np.array(x)-1 for x in binding.fragment_atoms]
    ia, ib = case['reference_atoms_zero_based']
    if ia not in groups[0] or ib not in groups[1]:
        raise ValueError('published radial coordinate must join fragments in their declared order')
    centers = [np.average(reference[ix], axis=0,
                         weights=np.array(construction['masses_amu'])[ix]) for ix in groups]

    def no_energy(_):
        raise RuntimeError('QM design must never evaluate a fitted or artificial potential')

    engine = CanonicalVRC(*binding.fragments, no_energy,
        potential_id='GEOMETRY-ONLY-NO-FLUX', rotationally_invariant=True)
    settings = case.get('electronic_settings', {})
    basis = settings.get('basis', 'cc-pVDZ')
    functional = settings.get('ontop_functional', 'tBP86')
    grids_level = settings.get('grids_level', 4)
    open_multiplicities = [f['multiplicity'] for f in case['fragments'] if f['multiplicity'] > 1]
    total_multiplicity = settings.get('multiplicity')
    if total_multiplicity is None:
        if len(open_multiplicities) > 1:
            raise ValueError('multiple open-shell fragments require a declared total multiplicity')
        total_multiplicity = open_multiplicities[0] if open_multiplicities else 1
    total_charge = sum(f['charge'] for f in case['fragments'])
    jobs = []
    for i, ix in enumerate(groups):
        f = case['fragments'][i]
        jobs.append(dict(id=f'fragment_{i}', role='separated_fragment', operation='mcpdft-endpoints',
            atoms=f['atoms'], coordinates_angstrom=reference[ix].tolist(),
            basis=basis, charge=f['charge'], multiplicity=f['multiplicity'],
            active_orbitals=max(1, f['multiplicity']-1), active_electrons=f['multiplicity']-1 or 2,
            ontop_functional=functional, grids_level=grids_level))

    def append_design(facets, count, role, block, radial_index, seed):
        # Candidate order, geometric exclusions and seed are fixed before QM.
        unit = qmc.Sobol(5, scramble=True, seed=seed).random_base2(10)
        pools = []
        for i in range(len(facets)):
            center, rotation, _, exposed = engine.surface_geometry(facets, i, unit)[:4]
            a = np.broadcast_to(binding.fragments[0].coordinates_angstrom,
                                (len(unit), len(groups[0]), 3))
            b = np.einsum('nij,aj->nai', rotation, binding.fragments[1].coordinates_angstrom)+center[:, None]
            xyz = binding.original_atom_order(np.concatenate((a, b), axis=1))
            distances = np.linalg.norm(xyz[:, groups[0], None]-xyz[:, None, groups[1]], axis=3)
            # A geometric hard-overlap exclusion, independent of all energies.
            admissible = exposed & (distances.min(axis=(1, 2)) >= 1.3)
            pools.append(list(np.flatnonzero(admissible)))
        for j in range(count):
            facet = j % len(facets)
            if not pools[facet]:
                raise ValueError('finite geometric proposal pool exhausted')
            selected = pools[facet].pop(0)
            center, rotation, _, _ = engine.surface_geometry(facets, facet, unit[selected:selected+1])[:4]
            a = binding.fragments[0].coordinates_angstrom
            b = binding.fragments[1].coordinates_angstrom@rotation[0].T+center[0]
            xyz = binding.original_atom_order(np.concatenate((a, b))[None])[0]
            owner = int(binding.domain_partition.minimum_scores(binding.domain_scores_cartesian(xyz[None]))[0])
            jobs.append(dict(id=f'{role}_{block}_{radial_index:02d}_{j:02d}', role=role,
                design_block=block, radial_index=radial_index, source_facet=facet,
                contact_owner=owner, operation='mcpdft-endpoints', atoms=construction['atoms'],
                coordinates_angstrom=xyz.tolist(), basis=basis, charge=total_charge,
                multiplicity=total_multiplicity, active_orbitals=max(1, total_multiplicity-1),
                active_electrons=total_multiplicity-1 or 2, ontop_functional=functional,
                grids_level=grids_level))

    for i, radius in enumerate(radii):
        # This coordinate is supplied by the published radial dataset. It is
        # used only for QM calibration designs, never as the VRC attachment set.
        facets = (PivotFacet(tuple(reference[ia]-centers[0]),
                             tuple(reference[ib]-centers[1]), float(radius)),)
        append_design(facets, 16*training_multiplier, 'training', 'radial', i, 53100+i)
        append_design(facets, 4, 'excluded', 'radial', i, 73100+i)
    for i, facets in enumerate(binding.surfaces):
        append_design(facets, 12*training_multiplier, 'training', 'contact', i, 54100+i)
        append_design(facets, 3, 'excluded', 'contact', i, 74100+i)
    for role in ('training', 'excluded'):
        owners = {j['contact_owner'] for j in jobs if j['role'] == role}
        if owners != set(range(len(binding.surfaces[0]))):
            raise ValueError('fixed design does not cover every automatic contact region')
    driver = Path(__file__).with_name('acquire_electronic_points.py').resolve()
    import matrix_pyscf.mcpdft_points, matrix_pyscf.reference_precision, matrix_pyscf.lagrange_response
    implementation = [driver, Path(matrix_pyscf.mcpdft_points.__file__),
                      Path(matrix_pyscf.reference_precision.__file__),
                      Path(matrix_pyscf.lagrange_response.__file__)]
    request = dict(schema='matrix.vrc.electronic-acquisition.v1', host=host['fqdn'],
        case_sha256=sha256_file(case_path), coordinate_id=binding.coordinate_id,
        coordinate_file_sha256=sha256_file(coordinate),
        implementation_sha256={str(p): sha256_file(p) for p in implementation},
        geometric_selector='fixed Sobol orientation designs; published five R^-4 radii; automatic contact facets; no fitted-PES selection',
        radial_nodes_angstrom=radii.tolist(), contact_design_radii_angstrom=outer.tolist(),
        training_count=128*training_multiplier, excluded_count=32, electronic_job_count=len(jobs),
        active_space_scope='minimal single-determinant limit for the entrance interaction, not bond-breaking dynamics',
        radial_reference_scope='published relaxed radial curve; rigid angular acquisition; relaxation correspondence requires explicit assessment during calibration',
        independent_validation_policy='excluded geometries never enter fitting or hyperparameter selection',
        new_optimization_jobs=0, new_displaced_hessians=0, jobs=jobs)
    target.parent.mkdir(exist_ok=True)
    atomic_json_write(target, request, allow_nan=False)
    prepared = prepare_gateway_command(protocol='surface.scan.v1',
        command=(__import__('sys').executable, str(driver), str(target)), backend='PySCF MC-PDFT E/G',
        input_path=target, resources=CalculationResources(1, 2, 8., concurrent_jobs=4),
        host=host['fqdn'], workdir=target.parent)
    atomic_json_write(target.parent/'launch_plan.json', prepared.launch_plan.to_dict(), allow_nan=False)
    print(json.dumps(dict(case=case['id'], electronic_jobs=len(jobs), training=128*training_multiplier, excluded=32,
        radial_nodes_angstrom=radii.tolist(), resources=prepared.launch_plan.resources.to_dict())), flush=True)


def launch_electronic_plan(root):
    """Launch/resume an existing exact list under the user's compute instruction."""
    import os
    from matrix_core import (CalculationLaunchPlan, authorize_calculation_launch,
        write_calculation_authorization_bundle, CALCULATION_AUTHORIZATION_BUNDLE_ENV,
        atomic_json_write, sha256_file)

    host_identity()
    work = root/'electronic'
    plan = CalculationLaunchPlan.from_dict(json.loads((work/'launch_plan.json').read_text()))
    if plan.host.lower() != socket.getfqdn().lower() or plan.input_sha256 != sha256_file(work/'request.json'):
        raise ValueError('host or immutable electronic list changed')
    record = work/'launch.json'
    if record.exists():
        old = json.loads(record.read_text())
        if old['request_sha256'] != plan.input_sha256:
            raise ValueError('previous launch had a different electronic list')
        command = subprocess.run(['ps', '-p', str(old['pid']), '-o', 'command='],
                                 text=True, capture_output=True).stdout
        if str(work/'request.json') in command:
            print(json.dumps(dict(running=True, **old)), flush=True)
            return
    authorization = authorize_calculation_launch(plan, approved_plan_sha256=plan.sha256,
        authorized_by='user: continue the two molecular reactions on MAC-STUDIO, 2026-12-10')
    bundle = write_calculation_authorization_bundle(work/'authorization.json', plan, authorization)
    env = dict(os.environ)
    env[CALCULATION_AUTHORIZATION_BUNDLE_ENV] = str(bundle)
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        env[key] = str(plan.resources.threads_per_job)
    with (work/'acquisition.log').open('a') as log:
        process = subprocess.Popen(plan.command, cwd=work, env=env,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    result = dict(pid=process.pid, request_sha256=plan.input_sha256, plan_sha256=plan.sha256)
    atomic_json_write(record, result, allow_nan=False)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--electronic-plan', action='store_true')
    parser.add_argument('--launch', action='store_true')
    args = parser.parse_args()
    prepare_case(args.case.resolve(), args.output.resolve())
    if args.electronic_plan or args.launch:
        prepare_electronic_plan(args.case.resolve(), args.output.resolve())
    if args.launch:
        launch_electronic_plan(args.output.resolve())
