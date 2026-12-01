"""Numerical qualification of the common SATI/LOCK surface contract."""
from dataclasses import replace
import json
from math import tau
from pathlib import Path

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_core.molecular_surface import (
    SurfaceCoordinate, SurfaceTensor, create_molecular_surface,
    read_molecular_surface, write_molecular_surface,
)
from matrix_dvr.lam_metric import HARTREE_TO_MHZ, lam_rotation_surface_from_cartesian_grid
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_rovib import read_lam_rotation_surface, solve_lam_rotation
from matrix_rovib.shared_surface import lock_surface_from_molecular_surface
from matrix_rovib.unified_lock import AU_DIPOLE_TO_DEBYE
from matrix_trinity.lock_handoff import build_lock_surface_from_shared_surface
from matrix_trinity.native_pes_variational import native_modal_displacements_angstrom
from matrix_trinity.shared_surface import open_trinity_surface, solve_shared_surface_ground_state


@pytest.fixture(autouse=True)
def bounded_blas():
    with threadpool_limits(limits=1):
        yield


def torsional_surface(dimension=1, charge=0, dipole_unit='e*bohr'):
    q = np.arange(9)*tau/9
    shape = (len(q),)*dimension
    mesh = np.meshgrid(*([q]*dimension), indexing='ij')
    geometry = np.broadcast_to(
        [[0., 0., 0.], [1.4, 0., 0.], [0., 1.3, 0.],
         [0., 0., 1.2], [1., 1., 1.]], shape+(5, 3),
    ).copy()
    geometry[..., 3, 0] = .6*np.cos(mesh[0])
    geometry[..., 3, 1] = .6*np.sin(mesh[0])
    if dimension == 2:
        geometry[..., 4, 0] = 1.+.5*np.cos(mesh[1])
        geometry[..., 4, 2] = 1.+.5*np.sin(mesh[1])
    # Nonzero, varying centre exercises the charged-dipole origin correction.
    geometry += np.array([.7, -.2, .4])
    energy = -40.+sum(.0002*(1-np.cos(axis)) for axis in mesh)
    masses = np.array([12., 12., 16., 1., 2.])
    dipole = np.broadcast_to([.2, -.3, .7], shape+(3,)).copy()
    dipole[..., 0] += .1*np.cos(mesh[0])
    encoded = dipole*(AU_DIPOLE_TO_DEBYE if dipole_unit == 'debye' else 1.)
    gradient = np.arange(np.prod(shape)*15).reshape(shape+(5, 3))*1e-7
    hessian = np.broadcast_to(np.eye(15)*.01, shape+(15, 15)).copy()
    polarizability = np.broadcast_to(np.diag([4., 5., 6.]), shape+(3, 3))
    frame = 'fixture:continuous:origin-input'
    surface = create_molecular_surface(
        identifier='torsion-fixture', atom_ids=tuple(f'A{i}' for i in range(5)),
        atomic_numbers=[6, 6, 8, 1, 1], masses_amu=masses, charge=charge,
        coordinates=tuple(SurfaceCoordinate(f'q{i}', tuple(q), 'radian', period=tau)
                          for i in range(dimension)),
        geometries_angstrom=geometry, electronic_states={
            'S0': dict(energies_hartree=energy, gradients_hartree_per_bohr=gradient,
                       hessians_hartree_per_bohr2=hessian, properties={
                           'dipole': SurfaceTensor.from_nested(encoded, unit=dipole_unit, frame=frame),
                           'polarizability': SurfaceTensor.from_nested(polarizability, unit='bohr^3', frame=frame),
                       }),
            'S1': dict(energies_hartree=energy+.1),
        }, cartesian_frame=frame, energy_reference='fixture:absolute',
        provenance={'producer': 'numerical-qualification', 'source_identifier': 'analytic-grid'},
    )
    return surface, geometry, energy, masses, dipole, gradient, hessian


@pytest.mark.parametrize('dimension', [1, 2])
def test_exact_roundtrip_and_original_derivatives(tmp_path, dimension):
    surface, geometry, energy, _, _, gradient, hessian = torsional_surface(dimension)
    path = write_molecular_surface(tmp_path/'surface.json', surface)
    restored = read_molecular_surface(path)
    assert restored == surface
    assert restored.sha256 == surface.sha256
    view = open_trinity_surface(path, electronic_state='S0', reference_energy_hartree=-40.)
    for channel, expected in [('geometries', geometry), ('energies', energy),
                              ('gradients', gradient), ('hessians', hessian)]:
        np.testing.assert_array_equal(view.samples(channel), expected)
        assert not view.samples(channel).flags.writeable
    q = np.array(np.meshgrid(*[axis.values for axis in surface.coordinates], indexing='ij')).reshape(dimension, -1).T
    np.testing.assert_array_equal(view.energies_hartree(q).reshape(surface.grid_shape), energy)
    excited = open_trinity_surface(path, electronic_state='S1', reference_energy_hartree=-40.)
    np.testing.assert_allclose(excited.potential_cm(q)-view.potential_cm(q), .1*CM_PER_HARTREE, atol=2e-9, rtol=0)
    with pytest.raises(KeyError):
        excited.samples('gradients')


def test_periodic_seam_and_property_interpolation():
    surface, _, energy, _, dipole, _, _ = torsional_surface()
    view = open_trinity_surface(surface, electronic_state='S0', reference_energy_hartree=-40.)
    step = tau/9
    q = np.array([[tau-step/2], [-step/2], [2*tau-step/2]])
    np.testing.assert_allclose(view.energies_hartree(q), (energy[-1]+energy[0])/2, atol=1e-14, rtol=0)
    np.testing.assert_allclose(view.property_values('dipole', q),
                               np.tile((dipole[-1]+dipole[0])/2, (3, 1)), atol=1e-15)


@pytest.mark.parametrize('dimension', [1, 2])
@pytest.mark.parametrize('charge,dipole_unit', [(0, 'e*bohr'), (1, 'debye'), (-1, 'e*bohr')])
def test_lock_metric_energy_dipole_and_spectrum_parity(tmp_path, dimension, charge, dipole_unit):
    surface, geometry, energy, masses, dipole, _, _ = torsional_surface(dimension, charge, dipole_unit)
    center = np.einsum('...ac,a->...c', geometry, masses)/masses.sum()
    expected_dipole = dipole-charge*center/BOHR_TO_ANGSTROM
    expected = lam_rotation_surface_from_cartesian_grid(
        tuple(np.array(c.values) for c in surface.coordinates),
        (energy+40.)*HARTREE_TO_MHZ, masses, geometry,
        periodic=(True,)*dimension, dipole_au=expected_dipole, align=False,
        include_geometric_potential=True,
    )
    path = write_molecular_surface(tmp_path/'shared.json', surface)
    model = lock_surface_from_molecular_surface(path, electronic_state='S0', reference_energy_hartree=-40.)
    for name in ('potential_MHz', 'F_MHz', 'rho', 'R_MHz', 'dipole_au'):
        np.testing.assert_allclose(getattr(model, name), getattr(expected, name), rtol=2e-14, atol=2e-13)
    assert model.metadata['shared_surface_sha256'] == surface.sha256
    handed = build_lock_surface_from_shared_surface(
        path, electronic_state='S0', reference_energy_hartree=-40., out=tmp_path/'lock.npz',
    )
    restored = read_lam_rotation_surface(handed)
    actual_spectrum = solve_lam_rotation(restored, j_values=(0, 1), lam_state_count=6)
    expected_spectrum = solve_lam_rotation(expected, j_values=(0, 1), lam_state_count=6)
    for j in (0, 1):
        np.testing.assert_allclose(actual_spectrum.blocks[j].energies_MHz,
                                   expected_spectrum.blocks[j].energies_MHz, atol=2e-7, rtol=1e-12)


def modal_surface(nodes):
    q = np.linspace(-6., 6., nodes)
    masses = np.array([12., 1.])
    modes = np.zeros((1, 2, 3))
    modes[0, :, 0] = [np.sqrt(1/13), -np.sqrt(12/13)]
    displacement = native_modal_displacements_angstrom([1000.], modes, masses)
    reference = np.array([[0., 0., 0.], [1.1, 0., 0.]])
    geometry = reference+q[:, None, None]*displacement[0]
    return create_molecular_surface(
        identifier=f'harmonic-{nodes}', atom_ids=['C', 'H'], atomic_numbers=[6, 1],
        masses_amu=masses,
        coordinates=(SurfaceCoordinate('Q', tuple(q), 'dimensionless', frequency_cm=1000.),),
        geometries_angstrom=geometry, electronic_states={'S0': {'energies_hartree': .5*1000*q*q/CM_PER_HARTREE}},
        cartesian_frame='harmonic:fixed-origin', energy_reference='minimum-zero',
        provenance={'producer': 'analytic-harmonic', 'source_identifier': '1000-cm'},
        representation='LINEAR_CARTESIAN_MODAL', reference_geometry_angstrom=reference,
        modal_displacements_angstrom=displacement,
    )


def test_sati_harmonic_convergence_and_native_solver_parity():
    from matrix_trinity.vibronic_local_states import solve_local_potential_ground_state

    # 81 nodes include the 39-point solver's nodes for half_width=6 exactly.
    settings = dict(half_width=6., grid_points=39, maximum_total_quanta=16)
    native = solve_local_potential_ground_state([1000.], lambda q: 500*q[:, 0]**2, **settings)
    errors = []
    for nodes in (31, 81):
        view = open_trinity_surface(modal_surface(nodes), electronic_state='S0', reference_energy_hartree=0.)
        state = solve_shared_surface_ground_state(view, **settings)
        errors.append(abs(state.energies_cm[0]-500.))
        assert state.diagnostics['direct_native_evaluations'] is False
        assert state.diagnostics['shared_surface']['surface_sha256'] == view.surface.sha256
    assert errors[1] < 1e-7
    assert errors[1] < errors[0]/1000
    np.testing.assert_allclose(state.energies_cm, native.energies_cm, atol=1e-8, rtol=0)
    np.testing.assert_allclose(state.eigenvectors, native.eigenvectors, atol=1e-10, rtol=0)
    assert state.diagnostics['grid_residual_norm_cm'] < 1e-6


def test_sati_convergence_with_unaligned_sampling_nodes():
    # None of these sampling grids contains the solver grid: this checks the
    # interpolation error independently of the exact-node parity case above.
    errors = []
    for nodes in (102, 202, 402):
        view = open_trinity_surface(modal_surface(nodes), electronic_state='S0', reference_energy_hartree=0.)
        state = solve_shared_surface_ground_state(view, half_width=6., grid_points=39,
                                                  maximum_total_quanta=16)
        errors.append(abs(state.energies_cm[0]-500.))
    assert errors[0] > 2*errors[1] > 4*errors[2]
    assert errors[-1] < .12


def test_reject_extrapolation_and_inappropriate_kinetics():
    view = open_trinity_surface(modal_surface(81), electronic_state='S0', reference_energy_hartree=0.)
    with pytest.raises(ValueError):
        view.energies_hartree([[6.01]])
    surface, *_ = torsional_surface()
    internal = open_trinity_surface(surface, electronic_state='S0', reference_energy_hartree=-40.)
    with pytest.raises(ValueError, match='internal paths'):
        solve_shared_surface_ground_state(internal)
    bad = replace(view.surface, geometries=SurfaceTensor.from_nested(
        np.zeros(view.surface.geometries.shape), unit='angstrom', frame=view.surface.cartesian_frame,
    ))
    with pytest.raises(ValueError, match='sampled geometries'):
        solve_shared_surface_ground_state(open_trinity_surface(bad, electronic_state='S0', reference_energy_hartree=0.))


@pytest.mark.parametrize('failure', ['digest', 'duplicate', 'nonfinite', 'oversize', 'unknown', 'unit', 'shape'])
def test_reject_invalid_artifacts(tmp_path, failure):
    surface, *_ = torsional_surface()
    path = write_molecular_surface(tmp_path/'bad.json', surface)
    envelope = json.loads(path.read_text())
    if failure == 'oversize':
        with pytest.raises(ValueError, match='budget'):
            read_molecular_surface(path, maximum_bytes=20)
        return
    if failure == 'digest':
        envelope['surface']['states'][0]['energies']['values'][0] += .01
    elif failure == 'unknown':
        envelope['surface']['extra'] = True
    elif failure == 'unit':
        envelope['surface']['states'][0]['energies']['unit'] = 'cm-1'
    elif failure == 'shape':
        envelope['surface']['geometries']['shape'][-1] = 4
    content = json.dumps(envelope)
    if failure == 'duplicate':
        content = content.replace('"surface": {', '"surface": {"charge": 0,', 1)
    elif failure == 'nonfinite':
        content = content.replace('"charge": 0', '"charge": NaN', 1)
    path.write_text(content)
    with pytest.raises(ValueError):
        read_molecular_surface(path)


def test_formal_schema_matches_written_artifact(tmp_path):
    from jsonschema import Draft202012Validator
    import matrix_core

    schema = json.loads((Path(matrix_core.__file__).parent/'schemas/molecular-surface-v1.schema.json').read_text())
    Draft202012Validator.check_schema(schema)
    surface, *_ = torsional_surface(2)
    path = write_molecular_surface(tmp_path/'surface.json', surface)
    Draft202012Validator(schema).validate(json.loads(path.read_text()))
