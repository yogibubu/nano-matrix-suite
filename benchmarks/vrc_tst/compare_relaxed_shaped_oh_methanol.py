#!/usr/bin/env python3
"""Resolved relaxed-fragment capture on the archived full-dimensional OH/methanol PES."""
import argparse
import ctypes
from dataclasses import replace
from hashlib import sha256
import json
import logging
from pathlib import Path

import numpy as np

from compare_relaxed_shaped_nh3_br import _process_map
from matrix_chem import read_molecular_symmetry, read_oracle_sonic_contract
from matrix_kinetics.vrc_cli import _jsonable
from matrix_kinetics.vrc_coordinates import compile_oracle_smith_surfaces
from matrix_kinetics.vrc_relaxed import _BOHR_ANGSTROM
from matrix_kinetics.vrc_resolved import thermal_resolved_statistics, variational_resolved_flux
from matrix_kinetics.vrc_shapes import angular_shape_candidates, angular_shape_directions
from matrix_kinetics.vrc_tst import RigidFragment
from matrix_oracle import reaction_contacts_from_request
from matrix_smith import read_gic_definition_from_xyzin
from matrix_smith.curvilinear_tunneling import mass_eckart_align


class PublishedInteraction:
    def __init__(self, library, step=2.e-4):
        self.native = ctypes.CDLL(str(library.resolve()))
        self.fn = self.native.matrix_ch5o2_energy_batch
        contiguous = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
        self.fn.argtypes = [ctypes.c_int, contiguous, contiguous]
        self.fn.restype = None
        self.potential_id = sha256(library.read_bytes() + repr(step).encode()).hexdigest()
        self.zero = 0.
        self.step = step
        self.gradient_step = 2.e-5
        self.axes = np.eye(24)
        i, j = np.triu_indices(24, 1)
        self.i, self.j = i, j
        self.pair_plus = self.axes[i] + self.axes[j]
        self.pair_minus = self.axes[i] - self.axes[j]
        self.hessian_offsets = step * np.concatenate((self.axes, -self.axes,
            self.pair_plus, -self.pair_plus, self.pair_minus, -self.pair_minus))

    def __call__(self, geometries):
        xyz = np.ascontiguousarray(geometries, dtype=float).reshape(-1, 8, 3)
        energy = np.empty(len(xyz))
        self.fn(len(xyz), xyz, energy)
        return energy-self.zero

    def cartesian_energy_gradient(self, xyz):
        step = self.gradient_step
        values = self(np.vstack((xyz.ravel(), xyz.ravel()+step*self.axes, xyz.ravel()-step*self.axes)))
        return values[0], (values[1:25]-values[25:]) * _BOHR_ANGSTROM/(2*step)

    def cartesian_jet(self, xyz):
        energy, gradient = self.cartesian_energy_gradient(xyz)
        values = self(xyz.ravel()+self.hessian_offsets)
        n = len(self.i)
        pairs = values[48:].reshape(4, n)
        hessian = np.diag(values[:24]+values[24:48]-2*energy)
        hessian[self.i, self.j] = hessian[self.j, self.i] = (pairs[0]+pairs[1]-pairs[2]-pairs[3])/4
        return energy, gradient, hessian * (_BOHR_ANGSTROM/self.step)**2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('request', type=Path)
    parser.add_argument('archive', type=Path)
    parser.add_argument('library', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--power', type=int, default=7)
    parser.add_argument('--max-energy', type=int, default=5000)
    parser.add_argument('--energy-step', type=int, default=50)
    parser.add_argument('--max-j', type=int, default=125)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    request = json.loads(args.request.read_text())
    coordinate = Path(request['coordinate_file'])
    assert sha256(coordinate.read_bytes()).hexdigest() == request['input_sha256']['coordinate_file']
    contract = read_oracle_sonic_contract(coordinate)
    intent = Path(request['reaction_contacts'])
    assert sha256(intent.read_bytes()).hexdigest() == request['input_sha256']['reaction_contacts']
    contacts = reaction_contacts_from_request(contract, json.loads(intent.read_text()))
    radii = (4.5, 5., 5.375, 5.75, 6.5, 8., 12.)
    binding = compile_oracle_smith_surfaces(contract, read_gic_definition_from_xyzin(coordinate),
        request['masses_amu'], radii, reaction_contacts=contacts,
        symmetry_operations=read_molecular_symmetry(coordinate).operations)

    isolated = json.loads((args.archive/'input/reactant_asymptote.json').read_text())
    reference = np.vstack((isolated['methanol_xyz_A'], [[0., 0., 0.], [0., 0., isolated['OH_bond_A']]]))
    fragments = tuple(RigidFragment(mass_eckart_align(reference[np.asarray(atoms)-1],
        fragment.coordinates_angstrom, fragment.masses_amu), fragment.masses_amu)
        for atoms, fragment in zip(binding.fragment_atoms, binding.fragments, strict=True))
    lookup = {atom: (owner, index) for owner, atoms in enumerate(binding.fragment_atoms)
              for index, atom in enumerate(atoms)}
    endpoints = {}
    for contact in binding.provenance['attachment_records']:
        indices = []
        for endpoint in contact['endpoints']:
            assert endpoint['kind'] == 'ATOM'
            indices.append(lookup[int(endpoint['identifier'])])
        endpoints[contact['facet_index']] = tuple(fragments[owner].coordinates_angstrom[index]
            for owner, index in sorted(indices))
    spheres = tuple(tuple(replace(facet, pivot_a_angstrom=endpoints[i][0],
        pivot_b_angstrom=endpoints[i][1]) for i, facet in enumerate(row)) for row in binding.surfaces)
    binding = replace(binding, fragments=fragments, surfaces=spheres)
    potential = PublishedInteraction(args.library)
    # Same scalar PES and common isolated-fragment energy in all variants.
    far = reference.copy()
    far[6:, 0] += 150.
    potential.zero = float(potential(far[None])[0])
    potential.potential_id += f':{potential.zero:.16g}'
    geometry = np.asarray(binding.smith_definition.reference_coordinates_angstrom)
    scalar = ctypes.CDLL(str((args.archive/'runtime/energy.dylib').resolve())).matrix_ch5o2_energy
    energy = ctypes.c_double()
    scalar(np.asfortranarray(geometry).ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ctypes.byref(energy))
    np.testing.assert_allclose(potential(geometry[None])[0]+potential.zero, energy.value, rtol=0, atol=2.e-13)
    _, g, h = potential.cartesian_jet(geometry)
    check = PublishedInteraction(args.library, step=1.e-4)
    check.zero = potential.zero
    _, _, h2 = check.cartesian_jet(geometry)
    np.testing.assert_allclose(h, h2, atol=4.e-6, rtol=0)
    directions = angular_shape_directions(fragments, binding.fragment_atoms, binding.symmetry_operations)
    min_radii = np.array([f.radius_angstrom for f in spheres[0]])
    shaped, metadata, shapes = angular_shape_candidates(spheres, None, directions, [.04],
        support=lambda fs: all(f.minimum_radius_angstrom >= r for f, r in zip(fs, min_radii, strict=True)))
    temperatures = [200., 298., 500.]
    energies = np.arange(0., args.max_energy+1, args.energy_step)
    shells = np.arange(args.max_j+1)
    options = dict(reference='published OH + methanol surface, isolated reactants', seed=7420,
        power=args.power, replicates=6, pilot_min_power=args.power-2, pilot_relative_tolerance=.01,
        shell_integration='analytic', angular_sampling='balanced-inertia', retain_contact_contributions=True,
        include_separated_asymptote=True, baseline_surface_count=len(spheres), surface_map=_process_map,
        checkpoint_directory=args.output.parent/'oh_resolved_checkpoints')
    result = dict(status='running', cases={}, shapes=shapes, spherical_radii_A=radii, potential_id=potential.potential_id,
        energy_zero_hartree=potential.zero, temperatures_K=temperatures, energies_cm=energies, shells=shells,
        quadrature_power=args.power, replicates=6, domains=binding.domain_partition.to_dict(),
        hessian_max_step_difference=float(np.max(abs(h-h2))))
    if args.output.exists():
        previous = json.loads(args.output.read_text())
        for key in ('potential_id', 'quadrature_power', 'energies_cm', 'shells'):
            if previous[key] != _jsonable(result[key]):
                raise ValueError(f'changed comparison setting {key}')
        result['cases'] = previous['cases']

    def save():
        tmp = args.output.with_suffix('.tmp')
        tmp.write_text(json.dumps(_jsonable(result), indent=2)+'\n')
        tmp.replace(args.output)

    for name, model, surfaces, owners in (
            ('rigid_spherical', 'rigid', spheres, None),
            ('rigid_shaped', 'rigid', shaped, metadata),
            ('energy_only_spherical', 'energy-only', spheres, None),
            ('induced_spherical', 'induced', spheres, None),
            ('induced_shaped', 'induced', shaped, metadata)):
        if name in result['cases']:
            continue
        relaxation = None if model == 'rigid' else binding.fragment_relaxation(potential, model)
        engine = binding.engine(potential, potential_id=potential.potential_id, rotationally_invariant=True,
                                relaxation=relaxation)
        flux = variational_resolved_flux(engine, surfaces, energies, shells, surface_metadata=owners, **options)
        grouped = binding.domain_partition.aggregate(flux.replicate_contact_crp, axis=1)
        np.testing.assert_allclose(sum(grouped.values()), flux.replicate_crp, rtol=2.e-12)

        def thermal(replicate):
            return thermal_resolved_statistics(replace(flux, replicate_crp=replicate), *fragments, temperatures)

        total = thermal(flux.replicate_crp)
        channel = {key: thermal(rep) for key, rep in grouped.items()}
        ch_fraction = channel['CH']['replicate_rates']/total['replicate_rates']
        tail_j = flux.replicate_crp.copy()
        tail_j[:, :-10, :] = 0.
        tail_energy = flux.replicate_crp.copy()
        tail_energy[:, :, energies < energies[-1]-500.] = 0.
        result['cases'][name] = dict(total=total, channel=channel, CH_fraction=ch_fraction,
            top_10_J_fraction=thermal(tail_j)['mean']/total['mean'],
            last_500_cm_fraction=thermal(tail_energy)['mean']/total['mean'],
            counts=np.bincount(np.asarray(flux.provenance['selected_surface_indices'])[flux.crp>0.],
                               minlength=len(surfaces)+1))
        print(name, total['mean'], ch_fraction.mean(0), flush=True)
        save()
    result['contrasts'] = {}
    for left, right in (('rigid_spherical', 'energy_only_spherical'),
            ('energy_only_spherical', 'induced_spherical'), ('rigid_spherical', 'rigid_shaped'),
            ('induced_spherical', 'induced_shaped'), ('rigid_spherical', 'induced_shaped')):
        first, second = result['cases'][left], result['cases'][right]
        a, b = first['total'], second['total']
        paired = (np.asarray(b['replicate_rates'])-np.asarray(a['replicate_rates']))/np.asarray(a['mean'])
        fraction = np.asarray(second['CH_fraction'])-np.asarray(first['CH_fraction'])
        result['contrasts'][f'{left}_to_{right}'] = dict(
            relative_rate_change=paired.mean(0), relative_rate_twice_se=2*paired.std(0, ddof=1)/np.sqrt(len(paired)),
            CH_fraction_change=fraction.mean(0), CH_fraction_twice_se=2*fraction.std(0, ddof=1)/np.sqrt(len(fraction)))
    result['status'] = 'complete'
    save()


if __name__ == '__main__':
    main()
