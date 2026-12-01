"""Projection/dispatch checks; numerical runs belong on a compute host."""
from types import SimpleNamespace
import numpy as np
import pytest
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_kinetics.vrc_quantum import (
    VRCChannelSurface, VRCQuantumSector, run_vrc_quantum_channels,
)


def model(*, barrier=100., rotation=None, closed=False):
    n = 2 if closed else 1
    # A complete discrete angular basis; rows describe two different
    # orientations, not degeneracy factors or incoherent channel weights.
    b = np.eye(n)*np.sqrt(n)
    if rotation is not None:
        b = b @ rotation
    thresholds = np.diag([0., 3000.][:n])
    if rotation is not None:
        thresholds = rotation.conj().T @ thresholds @ rotation
    binding = SimpleNamespace(coordinate_id='frozen-test-coordinates',
        original_atom_order=lambda xyz: xyz[:, ::-1])
    def geometry(x):
        xyz = np.zeros((len(x), n, 2, 3))
        xyz[:, :, 1, 0] = x[:, None]
        xyz[:, :, 1, 1] = np.arange(n)
        return xyz
    def energy(xyz):
        # Input already restored to original atom order by the binding.
        v = barrier / np.cosh(xyz[:, 0, 0])**2
        v *= 1. + .2*xyz[:, 0, 1]
        return v / CM_PER_HARTREE
    return VRCChannelSurface(binding, energy, geometry, b, np.ones(n)/n,
        lambda x: np.broadcast_to(thresholds, (len(x), n, n)),
        thresholds, thresholds, 'analytic-eckart', 'separated-zero',
        'finite-angular-basis', 'flat_measure_complete', maximum_geometry_batch=32)


def controls():
    return dict(energies_cm=np.linspace(0, 1800, 361), temperatures_K=[30., 100.],
        log_reactant_partition=[0., 0.], reactant_reference_volume_cm3=1.e-20,
        energy_zero_id='separated-zero', qualification=dict(domain=[-9., 9.],
            spatial_steps=[.12, .06], domain_expansion=2., relative_tolerance=.02))


def test_projection_matches_scalar_energy_and_restores_atom_order():
    surface = model(closed=True)
    x = np.linspace(-3, 3, 17)
    values = surface.evaluate(x)
    expected = np.zeros((len(x), 2, 2))
    expected[:, 0, 0] = 100/np.cosh(x)**2
    expected[:, 1, 1] = 3000 + 120/np.cosh(x)**2
    np.testing.assert_allclose(values, expected, atol=1.e-11)


def test_complete_basis_rotation_keeps_channel_operator():
    u = np.array([[1., 1j], [1j, 1.]])/np.sqrt(2)
    plain, rotated = model(closed=True), model(closed=True, rotation=u)
    x = np.linspace(-3, 3, 11)
    np.testing.assert_allclose(rotated.evaluate(x),
        u.conj().T @ plain.evaluate(x) @ u, atol=1.e-10)


def test_quantum_dispatch_volume_and_multiplicity():
    surface = model()
    sector = VRCQuantumSector('J0', 0., 1., surface, 40.)
    request = controls()
    first = run_vrc_quantum_channels([sector], **request)
    assert first['numerical_operator_qualified']
    assert not first['wigner_factor_applied']
    assert not first['molecular_rate_qualified']
    assert first['sectors'][0]['qualification']['extended_domain_run']['maximum_flux_error'] < 1.e-9
    request['reactant_reference_volume_cm3'] *= 7
    request['log_reactant_partition'] = [np.log(7.)]*2
    changed = run_vrc_quantum_channels([sector], **request)
    np.testing.assert_allclose(first['thermal']['rates_cm3_molecule_s'],
                               changed['thermal']['rates_cm3_molecule_s'], rtol=1.e-12)
    weighted = run_vrc_quantum_channels([
        VRCQuantumSector('J1', 1., 3., surface, 40.)], **controls())
    np.testing.assert_allclose(weighted['thermal']['rates_cm3_molecule_s'],
        3*first['thermal']['rates_cm3_molecule_s'], rtol=1.e-12)


def test_closed_channel_gauge_invariant_transmission():
    u = np.array([[1., 1j], [1j, 1.]])/np.sqrt(2)
    a = run_vrc_quantum_channels([VRCQuantumSector('plain', 0., 1.,
        model(closed=True), 40.)], **controls())
    b = run_vrc_quantum_channels([VRCQuantumSector('rotated', 0., 1.,
        model(closed=True, rotation=u), 40.)], **controls())
    np.testing.assert_allclose(a['cumulative_reaction_probability'],
        b['cumulative_reaction_probability'], atol=1.e-10)


def test_existing_covariant_surface_is_used_without_second_kinetic_term():
    from matrix_kinetics.covariant_channels import CovariantChannelSurface
    source = model()
    native = CovariantChannelSurface(source,
        lambda x: np.full((len(x), 1, 1), 40.),
        lambda x: np.zeros((len(x), 1, 1)), 40., 40., 'flat_measure_complete')
    request = controls()
    direct = run_vrc_quantum_channels([
        VRCQuantumSector('J0', 0., 1., source, 40.)], **request)
    covariant = run_vrc_quantum_channels([
        VRCQuantumSector('J0', 0., 1., native)], **request)
    np.testing.assert_array_equal(direct['cumulative_reaction_probability'],
                                  covariant['cumulative_reaction_probability'])
    with pytest.raises(ValueError, match='already owns'):
        run_vrc_quantum_channels([VRCQuantumSector('J0', 0., 1., native, 40.)], **request)


def test_rejects_ambiguous_measure_origin_and_kinetics():
    surface = model()
    with pytest.raises(ValueError, match='orthonormal'):
        surface.basis_values = np.ones((1, 1))*2
        surface.__post_init__()
    surface = model()
    with pytest.raises(ValueError, match='origin'):
        run_vrc_quantum_channels([VRCQuantumSector('J0', 0., 1., surface, 40.)],
            **(controls() | {'energy_zero_id': 'different'}))
    with pytest.raises(ValueError, match='radial kinetic'):
        run_vrc_quantum_channels([VRCQuantumSector('J0', 0., 1., surface)], **controls())
    sector = VRCQuantumSector('J0', 0., 1., surface, 40.)
    with pytest.raises(ValueError, match='distinct sector'):
        run_vrc_quantum_channels([sector, sector], **controls())
