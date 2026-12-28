"""Prepare a finite molecular electronic check from retained ORACLE/SMITH data.

No electronic calculation is launched. Five radial geometries follow the
existing qualified contact and published radius rule. Additional geometries
are selected by block information gain, never by target QM frequencies/rates.
"""
import argparse
import json
from pathlib import Path
import sys


def prepare(root, output):
    from qualify_rigid_water import verify_host, save
    import numpy as np
    from matrix_chem import read_oracle_sonic_contract
    from matrix_chem.topology.covalent_radii import covalent_radius
    from matrix_chem.topology.elements import atomic_symbol
    from matrix_oracle.auxiliary_contacts import qualified_vdw_radius
    from matrix_smith import read_gic_definition_from_xyzin
    from matrix_kinetics import compile_oracle_smith_surfaces
    from matrix_architect.capture_refit import crisci_reference_radii
    from matrix_zaff.interfragment_inverse_power import InterfragmentInversePower
    from matrix_core import CalculationResources, sha256_file
    from matrix_gui.calculation_gateway import prepare_gateway_command

    host = verify_host()
    if host['computer_name'] != 'Mac Studio di Vincenzo':
        raise RuntimeError('this finite plan targets the verified Mac Studio')
    q = json.loads((root/'public_command/request.json').read_text())
    contract = read_oracle_sonic_contract(q['coordinate_file'])
    definition = read_gic_definition_from_xyzin(q['coordinate_file'])
    binding = compile_oracle_smith_surfaces(contract, definition, q['masses_amu'], [3., 6.])
    reference = np.array(definition.reference_coordinates_angstrom)
    numbers = list(contract.primary_topology.atomic_numbers)
    atoms = [atomic_symbol(n) for n in numbers]
    endpoints = binding.provenance['attachment_records'][0]['endpoints']
    if any(e['kind'] != 'ATOM' for e in endpoints):
        raise ValueError('the molecular radial test requires an existing atomic contact')
    ia, ib = [int(e['identifier'])-1 for e in endpoints]
    if ia+1 in binding.fragment_atoms[1]:
        ia, ib = ib, ia
    radii = crisci_reference_radii([covalent_radius(numbers[i]) for i in [ia, ib]],
        [qualified_vdw_radius(numbers[i])[0] for i in [ia, ib]])
    vector = reference[ib]-reference[ia]
    mobile = np.array(binding.fragment_atoms[1])-1
    radial = []
    for radius in radii:
        xyz = reference.copy()
        xyz[mobile] += (radius/np.linalg.norm(vector)-1)*vector
        radial.append(xyz)

    f = json.loads((root/'signed_inverse_power_fit/fit.json').read_text())
    prior = InterfragmentInversePower(tuple(map(tuple, f['pairs'])), tuple(f['pair_groups']),
        f['coefficients_hartree'], powers=tuple(f['powers']), provenance=f['source_id'])
    basis = InterfragmentInversePower(prior.pairs, prior.pair_groups,
        np.zeros((max(prior.pair_groups)+1, 4)), powers=(4, 6, 10, 12), provenance='finite acquisition design')
    observations = np.load(root/'inverse_power_fit/observations.npz')
    pool = observations['xyz_A']
    allowed = prior(pool)*219474.6313705 < 1000.
    held = np.zeros(len(pool), bool); held[observations['validation_indices']] = True
    candidates = np.flatnonzero(allowed & ~held)[::8]

    def design(xyz):
        gradient = np.zeros((len(xyz), len(atoms), 3, *basis.coefficients_hartree.shape))
        for (a, b), group in zip(basis.pairs, basis.pair_groups):
            delta = xyz[:, a]-xyz[:, b]; r2 = np.sum(delta*delta, axis=1)
            value = (basis.reference_distance_angstrom/np.sqrt(r2)[:, None])**np.array(basis.powers)
            g = -delta[:, :, None]*np.array(basis.powers)[None, None, :]*value[:, None, :]/r2[:, None, None]
            gradient[:, a, :, group] += g; gradient[:, b, :, group] -= g
        return np.concatenate([basis.design(xyz)[:, None],
            .2*gradient.reshape(len(xyz), -1, basis.coefficients_hartree.size)], axis=1)

    raw = design(np.array(radial)); blocks = design(pool[candidates])
    scale = np.sqrt(np.sum(raw*raw, axis=(0, 1))+np.sum(blocks*blocks, axis=(0, 1)))
    scale = np.maximum(scale, 1e-20)
    rows = raw/scale; blocks /= scale
    gram = np.einsum('nik,nil->kl', rows, rows)+np.eye(len(scale))*1e-10
    chosen = []
    for _ in range(7):
        inverse = np.linalg.inv(gram)
        scores = np.array([np.linalg.slogdet(np.eye(len(block))+block@inverse@block.T)[1] for block in blocks])
        if chosen:
            scores[chosen] = -np.inf
        index = int(np.argmax(scores)); chosen.append(index)
        gram += blocks[index].T@blocks[index]
    training = np.concatenate([np.array(radial), pool[candidates[chosen]]])
    # Excluded source indices are never promoted into the fitting set.
    held_indices = np.flatnonzero(allowed & held)
    excluded_indices = held_indices[np.linspace(0, len(held_indices)-1, 4).round().astype(int)]
    geometries = np.concatenate([training, pool[excluded_indices]])
    jobs = []
    for i, xyz in enumerate(geometries):
        jobs.append(dict(id=f'mc_dimer_{i:02d}', operation='mcpdft-endpoints',
            atoms=atoms, coordinates_angstrom=xyz.tolist(), basis='cc-pVDZ', charge=0,
            multiplicity=2, active_orbitals=1, active_electrons=1,
            ontop_functional='tBP86', grids_level=4,
            role='training' if i < 12 else 'excluded'))
    for i, xyz in enumerate(radial):
        jobs.append(dict(id=f'cc_radial_{i:02d}', operation='uccsd-t',
            atoms=atoms, coordinates_angstrom=xyz.tolist(), basis='aug-cc-pVTZ',
            charge=0, multiplicity=2, frozen_core_orbitals=sum(n>2 for n in numbers), role='radial_reference'))
    for index, group in enumerate(binding.fragment_atoms):
        ix = np.array(group)-1; symbols = [atoms[i] for i in ix]
        multiplicity = 1 if sum(numbers[i] for i in ix)%2 == 0 else 2
        common = dict(atoms=symbols, coordinates_angstrom=reference[ix].tolist(),
                      charge=0, multiplicity=multiplicity)
        jobs.append(dict(common, id=f'mc_fragment_{index}', operation='mcpdft-endpoints',
            basis='cc-pVDZ', active_orbitals=1, active_electrons=3-multiplicity,
            ontop_functional='tBP86', grids_level=4, role='separated_fragment'))
        jobs.append(dict(common, id=f'cc_fragment_{index}', operation='uccsd-t',
            basis='aug-cc-pVTZ', frozen_core_orbitals=sum(numbers[i]>2 for i in ix), role='separated_fragment'))
        jobs.append(dict(common, id=f'dft_fragment_{index}', operation='dft-hessian',
            basis='6-31G*', method='B3LYP', grids_level=4, role='intramolecular_reference_jet'))
    output.mkdir(parents=True, exist_ok=True)
    driver = Path(__file__).with_name('acquire_electronic_points.py').resolve()
    from matrix_pyscf import mcpdft_points, lagrange_response
    implementation = [driver, Path(mcpdft_points.__file__).resolve(),
                      Path(lagrange_response.__file__).resolve()]
    request = dict(schema='matrix.vrc.electronic-acquisition.v1', host=host['fqdn'],
        implementation_sha256={str(p):sha256_file(p) for p in implementation},
        coordinate_id=binding.coordinate_id, coordinate_file_sha256=sha256_file(q['coordinate_file']),
        reference_contact_atoms_zero_based=[ia, ib], radial_nodes_angstrom=radii.tolist(),
        geometric_selector='ORACLE contact and published five-radius rule; seven block-information poses',
        angular_training_source_indices=candidates[chosen].tolist(), excluded_source_indices=excluded_indices.tolist(),
        training_count=12, excluded_count=4, electronic_job_count=len(jobs),
        reference_state='closed-shell methanol plus ground-doublet OH; minimal single-determinant CASSCF limit in entrance region',
        active_space_scope='not a multireference description of abstraction bond breaking',
        parameter_policy='bounded hybrid calibration plus explicit radial residual if not bracketed',
        new_optimization_jobs=0, new_displaced_hessians=0, jobs=jobs)
    input_path = output/'request.json'; save(input_path, request)
    prepared = prepare_gateway_command(protocol='surface.scan.v1',
        command=(sys.executable, str(driver), str(input_path.resolve())), backend='PySCF: MC-PDFT/CCSD(T)/DFT',
        input_path=input_path, resources=CalculationResources(1, 4, 16., concurrent_jobs=2),
        host=host['fqdn'], workdir=output)
    save(output/'launch_plan.json', prepared.launch_plan.to_dict())
    print(json.dumps(dict(job_count=len(jobs), radial_nodes=radii.tolist(),
        plan_sha256=prepared.launch_plan.sha256, resources=prepared.launch_plan.resources.to_dict()), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path); parser.add_argument('output', type=Path)
    args = parser.parse_args(); prepare(args.root, args.output)
