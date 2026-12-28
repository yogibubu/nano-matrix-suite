import numpy as np

from matrix_trinity.dielectric_core import sphere_core_projections
from matrix_trinity.omega_fqfmu import _gaussian_pairs
from matrix_trinity.sers import sers_stokes_lines


def test_dielectric_harmonics_recover_analytical_sphere_in_uniform_field():
    radius = 3.
    probe = np.array([[0., 0., 8.]])
    eps = -3.2 + .4j
    incident = np.array([1., 0., 1j])
    _, field, potential, degrees = sphere_core_projections(
        np.zeros(3), radius, 6, 20, np.empty((0, 3)), probe, 1., 1., _gaussian_pairs,
    )
    factors = radius * (2 * degrees + 1) / (4 * np.pi)
    factors = factors * degrees * (eps - 1) / (degrees * eps + degrees + 1)
    induced = field[0] @ (factors * (potential @ incident))
    exact = (radius / 8)**3 * (eps - 1) / (eps + 2) * np.array([-1., 0., 2j])
    np.testing.assert_allclose(induced, exact, rtol=2e-13, atol=1e-14)


def test_distributed_tensors_recover_uniform_field_and_interfere_coherently():
    sites = np.array([[np.eye(3) * (2 + 1j), np.eye(3) * (-1 - 1j)]])
    excitation = np.array([1., 0., 0.])
    controls = dict(laser_nm=355., temperature_k=0.)
    point = sers_stokes_lines([1000.], sites.sum(axis=1), excitation=excitation,
                             reciprocal=excitation[None, :], **controls)
    distributed = sers_stokes_lines([1000.], sites, excitation=np.tile(excitation, (2, 1)),
                                   reciprocal=np.tile(excitation, (1, 2, 1)), **controls)
    np.testing.assert_allclose(distributed.complex_tensor, point.complex_tensor, atol=1e-15)
    np.testing.assert_allclose(distributed.real_only, point.real_only, atol=1e-15)


def test_epoc_transmission_reduces_to_spherical_harmonics():
    from matrix_trinity.dielectric_core import ellipsoid_core_projections

    radius = 3.
    atoms = np.array([[4.8, 0.3, 0.2]])
    probes = np.array([[6., 1., 1.]])
    arguments = (4, 24, atoms, probes, 1., 1., _gaussian_pairs)
    spherical = sphere_core_projections(np.zeros(3), radius, *arguments)
    ellipsoidal = ellipsoid_core_projections(np.zeros(3), np.full(3, radius), np.eye(3), *arguments)
    for check, reference in zip(ellipsoidal[:3], spherical[:3]):
        np.testing.assert_allclose(check, reference, rtol=2e-10, atol=1e-12)
    degrees = spherical[3]
    epsilon = -2.2 + 0.4j
    single, transmission = ellipsoidal[3:]
    transfer = np.linalg.solve((epsilon - 1) * single + 4*np.pi*transmission, np.eye(len(degrees)))
    factors = radius * (2 * degrees + 1) / (4 * np.pi) * degrees / (degrees * epsilon + degrees + 1)
    np.testing.assert_allclose(transfer, np.diag(factors), rtol=1e-13, atol=1e-14)
