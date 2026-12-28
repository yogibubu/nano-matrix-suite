#!/usr/bin/env python3
"""Compare kinetic measures and symmetry-allowed surfaces on the published Rangel PES."""

import argparse
import ctypes
import json
import os
import multiprocessing as mp
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from matrix_kinetics.vrc_cli import _jsonable
from matrix_kinetics.vrc_domains import ContactDomainPartition
from matrix_kinetics.vrc_relaxed import RelaxedFragments, _BOHR_ANGSTROM, fragment_internal_basis
from matrix_kinetics.vrc_resolved import thermal_resolved_statistics, variational_resolved_flux
from matrix_kinetics.vrc_shapes import angular_shape_candidates, angular_shape_directions
from matrix_kinetics.vrc_tst import CanonicalVRC, PivotFacet, RigidFragment


# The published Fortran potential has mutable common blocks. Each forked
# worker owns its copy. A new pool inherits the current pilot/production mask.
_task = None


def _run_surface(index):
    return _task(index)


def _process_map(function, values):
    global _task
    items = tuple(values)
    if not items:
        return []
    _task = function
    try:
        with mp.get_context('fork').Pool(min(12, len(items))) as pool:
            return pool.map(_run_surface, items, chunksize=1)
    finally:
        _task = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--power', type=int, default=9)
    parser.add_argument('--canonical-record', type=Path)
    parser.add_argument('--max-energy', type=int, default=4400)
    parser.add_argument('--max-j', type=int, default=140)
    parser.add_argument('--resolved-reference', type=Path,
                        help='reuse matched rigid cases and add the three relaxed resolved cases')
    parser.add_argument('--refine-grid', action='store_true')
    parser.add_argument('--independent-reference', type=Path,
                        help='reselect the archived local candidates on independent scrambles')
    parser.add_argument('--refinement-levels', type=int, choices=(2, 3, 4), default=2)
    args = parser.parse_args()
    root = args.archive.resolve()
    data = json.loads((root/'si_abinitio.json').read_text())
    reference = json.loads((root/'si_pes.json').read_text())
    xyz = np.array([r[1:] for r in data['nh3']['geom']])
    a = RigidFragment(xyz, [14.003074, 1.007825, 1.007825, 1.007825])
    b = RigidFragment([[0., 0., 0.]], [78.918338])
    axis = xyz[0]-xyz[1:].mean(0)
    axis /= np.linalg.norm(axis)
    native = ctypes.CDLL(str(root/'nh3br.dylib'))
    size = ctypes.c_int(15)
    previous = Path.cwd()
    try:
        os.chdir(root)
        native.setup_(ctypes.byref(size))
    finally:
        os.chdir(previous)
    pointer = ctypes.POINTER(ctypes.c_double)

    def raw(x):
        points = np.ascontiguousarray(x[[1, 0, 2, 3, 4]].ravel()/_BOHR_ANGSTROM)
        energy, gradient = ctypes.c_double(), np.empty(15)
        native.surf_(ctypes.byref(energy), points.ctypes.data_as(pointer),
                     gradient.ctypes.data_as(pointer), ctypes.byref(size))
        return energy.value, gradient.reshape(5, 3)[[1, 0, 2, 3, 4]]

    cr = np.array(reference['CR']['geom']).reshape(5, 3)[[1, 0, 2, 3, 4]]*_BOHR_ANGSTROM
    np.testing.assert_allclose(raw(cr)[0], reference['CR']['V'], atol=1.e-11)
    boundary = np.linalg.norm(cr[4]-cr[0])
    center = np.vstack((a.coordinates_angstrom, 3.05*axis))
    direction = np.random.default_rng(13).normal(size=center.shape)
    _, gradient = raw(center)
    step = 1.e-5
    difference = (raw(center+step*direction)[0]-raw(center-step*direction)[0])/(2*step)
    np.testing.assert_allclose(difference, np.sum(gradient*direction)/_BOHR_ANGSTROM, atol=1.e-8, rtol=1.e-5)
    basis = fragment_internal_basis(a)
    far = 150*axis

    def separated(s):
        geometry = a.coordinates_angstrom + np.einsum('nik,k->ni', basis, s)
        energy, gradient = raw(np.vstack((geometry, far)))
        return energy, np.einsum('ni,nik->k', gradient[:4], basis)/_BOHR_ANGSTROM

    isolated = minimize(separated, np.zeros(basis.shape[-1]), jac=True, method='BFGS',
                        options={'gtol': 1.e-10})
    if np.max(abs(isolated.jac)) > 1.e-8:
        raise RuntimeError('isolated NH3 optimization did not converge')
    a = RigidFragment(a.coordinates_angstrom + np.einsum('nik,k->ni', basis, isolated.x), a.masses_amu)
    zero = isolated.fun

    def eg(x):
        energy, gradient = raw(x)
        return energy-zero, gradient

    def hessian(x, step):
        offsets = step*np.eye(x.size).reshape(-1, *x.shape)
        return np.array([(eg(x+d)[1]-eg(x-d)[1]).ravel() for d in offsets]).T*_BOHR_ANGSTROM/(2*step)

    np.testing.assert_allclose(hessian(center, 2.e-4), hessian(center, 1.e-4), atol=1.e-6)

    def jet(x):
        energy, gradient = eg(x)
        return energy, gradient, hessian(x, 1.e-4)

    def energies(geometries):
        return np.array([eg(x)[0] for x in geometries])

    def engine(mode):
        relax = None if mode == 'rigid' else RelaxedFragments(
            a, b, eg, jet, potential_id='Rangel-NH3-Br-10.5281/zenodo.23302402',
            basis_a=fragment_internal_basis(a), basis_b=fragment_internal_basis(b), mode=mode)
        return CanonicalVRC(a, b, energies, potential_id='Rangel-NH3-Br-10.5281/zenodo.23302402',
                            rotationally_invariant=True, relaxation=relax,
                            domain_partition=ContactDomainPartition(('N-Br',), ('N-Br',)))

    def write(record):
        temporary = args.output.with_suffix('.tmp')
        temporary.write_text(json.dumps(_jsonable(record), indent=2)+'\n')
        temporary.replace(args.output)

    temperatures = [200., 298., 500., 1000.]
    radius = 3.05
    surface = (PivotFacet(a.coordinates_angstrom[0], (0., 0., 0.), radius),)
    modes = ('rigid', 'energy-only', 'induced')
    record = dict(pes='10.5281/zenodo.23302402', isolated_reference_Eh=zero,
                  seed=2189, temperatures_K=temperatures, fixed_radius_A=radius,
                  hessian_from_analytic_gradient_step_A=1.e-4, capture_complex_radius_A=boundary,
                  canonical={}, status='canonical_running')
    if args.canonical_record is None:
        for mode in modes:
            evaluator = engine(mode)
            estimate = evaluator.estimate(surface, temperatures, seed=2189, min_power=args.power,
                                          max_power=args.power, replicates=6)
            record['canonical'][mode] = _jsonable(estimate)
            write(record)
            print(mode, estimate.rates_cm3_molecule_s, estimate.converged, flush=True)
        samples = {mode: np.asarray(record['canonical'][mode]['contact_replicate_rates_cm3_molecule_s'])[:, 0, :]
                   for mode in modes}
        record['paired_relative_changes'] = {}
        for left, right in zip(modes[:-1], modes[1:]):
            shift = (samples[right]-samples[left])/samples[left].mean(0)
            record['paired_relative_changes'][right] = dict(mean=shift.mean(0),
                                                           twice_se=2*shift.std(0, ddof=1)/np.sqrt(len(shift)))
    else:
        previous_record = json.loads(args.canonical_record.read_text())
        for key in ('pes', 'isolated_reference_Eh', 'seed', 'temperatures_K', 'fixed_radius_A'):
            if record[key] != previous_record[key]:
                raise ValueError('canonical reference does not match the comparison')
        for key in ('canonical', 'paired_relative_changes'):
            record[key] = previous_record[key]

    ops = [SimpleNamespace(rotation=Rotation.from_rotvec(axis*(2*i*np.pi/3)).as_matrix().T,
                           permutation=(1, *np.roll([2, 3, 4], -i), 5)) for i in range(3)]
    directions = angular_shape_directions((a, b), ((1, 2, 3, 4), (5,)), ops)
    assert len(directions) == 1
    pivot = a.coordinates_angstrom[0] + .066*axis
    spherical = tuple((PivotFacet(p, (0., 0., 0.), r),)
                      for r in (2.65, 2.8, 3., 3.3, 3.7, 4.2, 5., 6.5, 9., 13.)
                      for p in (a.coordinates_angstrom[0], pivot))

    def support(facets):
        return all(f.minimum_radius_angstrom
                   - np.linalg.norm(np.asarray(f.pivot_a_angstrom)-a.coordinates_angstrom[0]) > boundary
                   for f in facets)

    surfaces, metadata, proposed = angular_shape_candidates(
        spherical, None, directions, [.025, .05, .10, .15], support=support)
    energies_cm, shells = np.arange(0., args.max_energy+1, 40.), np.arange(0., args.max_j+1)
    controls = dict(reference='separated Rangel NH3 + Br', seed=7001, power=args.power,
                    replicates=6, shell_integration='analytic', angular_sampling='balanced-inertia',
                    pilot_min_power=max(4, args.power-2), pilot_relative_tolerance=.01,
                    include_separated_asymptote=True, baseline_surface_count=len(spherical),
                    retain_contact_contributions=True)
    if args.refine_grid or args.independent_reference is not None:
        from scipy.optimize import minimize_scalar

        steps = (
            ('radial_half', (2.725, 2.9, 3.15), (.025, .05, .10, .15)),
            ('radial_quarter', (2.6875, 2.7625, 2.85, 2.95, 3.075, 3.225), (.0125, .025, .0375, .05, .075, .10, .15)),
            ('radial_eighth', (2.875, 2.925, 2.975, 3.0375, 3.1125, 3.1875), (.00625, .0125, .025, .0375, .05)),
            ('radial_local', (2.8875, 2.9125, 2.9375, 2.9625, 2.9875, 3.01875), (.0125, .025, .0375)),
        )
        if args.independent_reference is not None:
            reference = json.loads(args.independent_reference.read_text())
            for key in ('pes', 'isolated_reference_Eh', 'temperatures_K'):
                if reference[key] != record[key]:
                    raise ValueError(f'independent comparison changed {key}')
            record['refinement'] = reference['refinement']
            record['pivot_control'] = reference['pivot_control']
        if args.output.exists():
            record.update(json.loads(args.output.read_text()))
        results = record.setdefault('refinement', {})
        if 'pivot_control' not in record:
            pivot_results = []
            evaluator = engine('rigid')
            for name, point in [('N', a.coordinates_angstrom[0]), ('COM', np.zeros(3)), ('axial', pivot)]:
                def surface_at(r):
                    return (PivotFacet(point, (0., 0., 0.), r),)

                lower = boundary + np.linalg.norm(point-a.coordinates_angstrom[0]) + 1.e-5
                optimum = minimize_scalar(lambda r: evaluator.estimate(surface_at(r), [298.],
                    seed=36172, min_power=12, max_power=12, replicates=4).rates_cm3_molecule_s[0],
                    bounds=(lower, 3.6), method='bounded', options={'xatol': 2.e-4})
                estimate = evaluator.estimate(surface_at(optimum.x), [298.], seed=83911,
                    min_power=16, max_power=16, replicates=8)
                pivot_results.append(dict(pivot=name, point_A=point, radius_A=optimum.x,
                    signed_from_N_A=float((point-a.coordinates_angstrom[0]) @ axis),
                    rate=estimate.rates_cm3_molecule_s[0], standard_error=estimate.standard_errors_cm3_molecule_s[0]))
            record['pivot_control'] = pivot_results
            write(record)
        spheres, shapes = list(spherical), list(surfaces)
        levels = 4 if args.independent_reference is not None else args.refinement_levels
        for level, new_radii, amplitudes in steps[:levels]:
            new_spheres = tuple((PivotFacet(p, (0., 0., 0.), r),)
                for r in new_radii for p in (a.coordinates_angstrom[0], pivot))
            spheres.extend(new_spheres)
            # Both surface families use the same refined radial mesh. Include
            # intermediate quadrupole strengths around the occupied bottleneck.
            inner = (new_spheres if level == 'radial_local' else
                     tuple(family for family in spheres if family[0].radius_angstrom <= 3.3))
            inner_family, _, _ = angular_shape_candidates(inner, None, directions, amplitudes, support=support)
            shapes = list(dict.fromkeys((*spheres, *shapes, *inner_family)))
            if level in results:
                continue
            modes = {}
            for name, family in (('spherical', spheres), ('shaped', shapes)):
                # Asymptotic orientation owner stays the original outer sphere.
                order = list(dict.fromkeys((*spherical, *family)))
                flux = variational_resolved_flux(engine('induced'), order, energies_cm, shells,
                    surface_map=_process_map, checkpoint_directory=args.output.parent/'resolved_checkpoints',
                    **controls)
                modes[name] = _jsonable(thermal_resolved_statistics(flux, a, b, temperatures))
                idx = np.asarray(flux.provenance['selected_surface_indices'])
                modes[name].update(candidates=len(order), selected=np.bincount(
                    idx[flux.crp > 0.], minlength=len(order)+1).tolist())
                print(level, name, modes[name]['mean'], flush=True)
            results[level] = modes
            write(record)
        if args.independent_reference is not None:
            seed = 981377
            selection = results['radial_local']['shaped']['selected']
            if len(selection) != len(shapes)+1:
                raise ValueError('archived candidates do not match the local trial family')
            occupied = [family for family, count in zip(shapes, selection[:-1], strict=True)
                        if count and any(f.shape_a or f.shape_b for f in family)]
            added_radii = (2.91875, 2.93125, 2.94375, 2.95625, 2.96875)
            refined_spheres = tuple((PivotFacet(p, (0., 0., 0.), r),)
                for r in added_radii for p in (a.coordinates_angstrom[0], pivot))
            near = tuple(row for row in spheres if row[0].radius_angstrom in (2.925, 2.95, 2.975))
            refined_shapes, _, _ = angular_shape_candidates(
                (*refined_spheres, *near), None, directions, [.0125, .01875, .025], support=support)
            comparison = record.setdefault('independent', dict(selection_seed=seed,
                production_seed=seed+1, added_radii_A=added_radii, cases={},
                energy_step_cm=40., energy_max_cm=energies_cm[-1], J_max=shells[-1],
                power=args.power, replicates=6, occupied_shapes=len(occupied)))
            for name, family in (
                    ('spherical', spheres), ('shaped', (*spheres, *occupied)),
                    ('enriched_spherical', (*spheres, *refined_spheres)),
                    ('enriched_shaped', (*spheres, *refined_spheres, *occupied, *refined_shapes))):
                if name in comparison['cases']:
                    continue
                order = tuple(dict.fromkeys((*spherical, *family)))
                kwargs = dict(controls, seed=seed)
                flux = variational_resolved_flux(engine('induced'), order, energies_cm, shells,
                    surface_map=_process_map, checkpoint_directory=args.output.parent/'independent_checkpoints',
                    **kwargs)
                case = _jsonable(thermal_resolved_statistics(flux, a, b, temperatures))
                case['candidates'] = len(order)
                comparison['cases'][name] = case
                print('independent', name, case['mean'], flush=True)
                write(record)
        record['status'] = 'complete'
        write(record)
        return

    if args.resolved_reference is not None:
        import logging

        logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
        previous = json.loads(args.resolved_reference.read_text())
        rigid = previous['shape_comparison']
        comparison_settings = dict(spherical_count=len(spherical), family_count=len(surfaces),
            energy_max_cm=energies_cm[-1], total_J_max=shells[-1], energy_step_cm=40.,
            power=args.power, replicates=6)
        if (any(rigid[key] != value for key, value in comparison_settings.items())
                or rigid['candidate_shapes'] != proposed or previous['pes'] != record['pes']
                or previous['isolated_reference_Eh'] != zero
                or previous['temperatures_K'] != temperatures):
            raise ValueError('rigid resolved comparison has different settings')
        cases = dict(zip(('rigid_spherical', 'rigid_shaped'), rigid['results'], strict=True))
        record['resolved_comparison'] = dict(**comparison_settings, selection_seed=controls['seed'],
            cases=cases, candidate_shapes=proposed, selected_surface_counts={})
        comparison = record['resolved_comparison']
        record['status'] = 'resolved_running'
        if args.output.exists():
            saved = json.loads(args.output.read_text())
            if any(saved['resolved_comparison'][key] != value for key, value in comparison_settings.items()):
                raise ValueError('changed resolved comparison')
            for key in ('cases', 'selected_surface_counts'):
                comparison[key].update(saved['resolved_comparison'][key])
        write(record)
        for name, mode, family, owners in (
                ('energy_only_spherical', 'energy-only', spherical, None),
                ('induced_spherical', 'induced', spherical, None),
                ('induced_shaped', 'induced', surfaces, metadata),
                ('energy_only_shaped', 'energy-only', surfaces, metadata)):
            if name in cases:
                continue
            print('running', name, flush=True)
            result = variational_resolved_flux(engine(mode), family, energies_cm, shells,
                surface_metadata=owners, surface_map=_process_map,
                checkpoint_directory=args.output.parent/'resolved_checkpoints', **controls)
            np.testing.assert_allclose(result.replicate_contact_crp.sum(1), result.replicate_crp, rtol=1.e-12)
            cases[name] = _jsonable(thermal_resolved_statistics(result, a, b, temperatures))
            selected = np.asarray(result.provenance['selected_surface_indices'])
            comparison['selected_surface_counts'][name] = np.bincount(
                selected[result.crp > 0.].ravel(), minlength=len(family)+1)
            write(record)
            print(name, cases[name]['mean'], flush=True)

        contrasts = (('rigid_spherical', 'energy_only_spherical'), ('energy_only_spherical', 'induced_spherical'),
                     ('rigid_spherical', 'rigid_shaped'), ('induced_spherical', 'induced_shaped'),
                     ('rigid_spherical', 'induced_shaped'), ('rigid_shaped', 'induced_shaped'),
                     ('energy_only_spherical', 'energy_only_shaped'),
                     ('energy_only_shaped', 'induced_shaped'))
        comparison['paired_relative_changes'] = {}
        for left, right in contrasts:
            delta = (np.asarray(cases[right]['replicate_rates']) -
                     cases[left]['replicate_rates'])/np.asarray(cases[left]['mean'])
            comparison['paired_relative_changes'][f'{left}_to_{right}'] = dict(
                mean=delta.mean(0), twice_se=2*delta.std(0, ddof=1)/np.sqrt(len(delta)))
        record['status'] = 'complete'
        write(record)
        return

    evaluator = engine('rigid')
    out = []
    for family, owners in ((spherical, None), (surfaces, metadata)):
        result = variational_resolved_flux(evaluator, family, energies_cm, shells,
                                           surface_metadata=owners, **controls)
        np.testing.assert_allclose(result.replicate_contact_crp.sum(1), result.replicate_crp, rtol=1.e-12)
        thermal = thermal_resolved_statistics(result, a, b, temperatures)
        out.append(thermal)
        print('family', len(family), thermal['mean'], flush=True)
        record['shape_comparison'] = dict(spherical_count=len(spherical), family_count=len(surfaces),
            results=out, energy_max_cm=energies_cm[-1], total_J_max=shells[-1],
            energy_step_cm=40., power=args.power, replicates=6, selected_surface_counts=np.bincount(np.asarray(
                result.provenance['selected_surface_indices']).ravel(), minlength=len(family)+1))
        record['status'] = 'shape_running'
        write(record)
    delta = (out[1]['replicate_rates']-out[0]['replicate_rates'])/out[0]['mean']
    record['shape_comparison']['paired_relative_change'] = dict(mean=delta.mean(0),
                                                               twice_se=2*delta.std(0, ddof=1)/np.sqrt(len(delta)))
    record['shape_comparison']['candidate_shapes'] = proposed
    record['status'] = 'complete'
    write(record)


if __name__ == '__main__':
    main()
