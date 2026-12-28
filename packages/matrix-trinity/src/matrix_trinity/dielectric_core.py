"""Spherical and EPOC affine ellipsoidal optical boundaries."""

import math

import numpy as np

from matrix_numerics.affine_surface import affine_surface_geometry

from .omega_fqfmu import _sers_native


def _sphere_quadrature(lmax, order, phi_shift=0):
    """Spherical Gauss-Legendre × periodic quadrature, without a monopole."""
    z, weights = np.polynomial.legendre.leggauss(order)
    phi = (np.arange(2 * order) + phi_shift) * np.pi / order
    x = np.sqrt(1 - z**2)[:, None] * np.cos(phi)
    y = np.sqrt(1 - z**2)[:, None] * np.sin(phi)
    points = np.stack((x, y, np.broadcast_to(z[:, None], x.shape)), axis=-1).reshape(-1, 3)
    weighted = np.repeat(weights, 2 * order) * np.pi / order
    z = points[:, 2]
    phi = np.tile(phi, order)
    degrees = np.repeat(np.arange(1, lmax + 1), np.arange(1, lmax + 1) * 2 + 1)
    basis = np.empty((len(points), len(degrees)))
    pmm = np.ones_like(z)
    for m in range(lmax + 1):
        if m:
            pmm = -(2 * m - 1) * np.sqrt(1 - z**2) * pmm
        previous = np.zeros_like(z)
        p = pmm
        for ell in range(m, lmax + 1):
            if ell:
                scale = math.sqrt((2 * ell + 1) / (4 * np.pi)
                                  * math.factorial(ell - m) / math.factorial(ell + m))
                idx = ell**2 - 1
                if m:
                    value = math.sqrt(2) * scale * p
                    basis[:, idx + 2*m - 1] = value * np.cos(m * phi)
                    basis[:, idx + 2*m] = value * np.sin(m * phi)
                else:
                    basis[:, idx] = scale * p
            previous, p = p, ((2 * ell + 1) * z * p - (ell + m) * previous) / (ell - m + 1)
    return points, weighted, basis, degrees


def sphere_core_projections(center_bohr, radius_bohr, lmax, order, atoms, probes,
                            charge_width, dipole_width, gaussian_kernel):
    """Project atomically sourced potentials and surface-sourced probe fields."""
    center = np.asarray(center_bohr, dtype=float)
    if (center.shape != (3,) or not np.isfinite(center).all() or not np.isfinite(radius_bohr)
            or radius_bohr <= 0 or type(lmax) is not int or not 1 <= lmax <= 16
            or type(order) is not int or not lmax < order <= 48):
        raise ValueError("Invalid dielectric sphere geometry or quadrature")
    if any(np.any(np.linalg.norm(points - center, axis=-1) <= radius_bohr)
           for points in (atoms, probes)):
        raise ValueError("All metal sites and molecular probes must be outside the dielectric core")
    unit, weights, basis, degrees = _sphere_quadrature(lmax, order)
    relative = radius_bohr * unit
    coupling, field, direct = _project_surface(center + relative, relative, weights[:, None] * basis,
                                              atoms, probes, charge_width, dipole_width, gaussian_kernel)
    return coupling, field, direct, degrees


def _project_surface(surface, relative, weighted_basis, atoms, probes, charge_width,
                     dipole_width, gaussian_kernel):
    charge = gaussian_kernel(surface, atoms, charge_width, 1)[0]
    dipole = -gaussian_kernel(surface, atoms, dipole_width, 2)[1]
    coupling = weighted_basis.T @ np.hstack((charge, dipole.reshape(len(surface), -1)))
    field_vec = probes[:, None, :] - surface
    field_vec /= np.linalg.norm(field_vec, axis=-1)[..., None]**3
    field = np.einsum("pqk,qm->pkm", field_vec, weighted_basis)
    return coupling, field, weighted_basis.T @ relative


def ellipsoid_core_projections(center, axes, rotation, lmax, order, atoms, probes,
                               charge_width, dipole_width, gaussian_kernel):
    """Project EPOC's affine surface and form the optical transmission matrices."""
    center, axes, rotation = map(lambda value: np.asarray(value, dtype=float), (center, axes, rotation))
    if (center.shape != (3,) or axes.shape != (3,) or rotation.shape != (3, 3)
            or not np.isfinite(center).all() or not np.isfinite(axes).all() or np.any(axes <= 0)
            or not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=1e-10)
            or np.linalg.det(rotation) < 0 or type(lmax) is not int or not 1 <= lmax <= 16
            or type(order) is not int or not lmax < order <= 24):
        raise ValueError("Invalid EPOC optical ellipsoid geometry or quadrature")
    if any(np.any(np.linalg.norm((points - center) @ rotation / axes, axis=-1) <= 1)
           for points in (atoms, probes)):
        raise ValueError("All metal sites and molecular probes must be outside the dielectric core")
    affine = rotation * axes
    radius = np.cbrt(np.prod(axes))
    t, wt, yt, degrees = _sphere_quadrature(lmax, order)
    s, ws, ys, _ = _sphere_quadrature(lmax, order, phi_shift=0.5)
    xt, _ = affine_surface_geometry(t, center, affine)
    xs, _ = affine_surface_geometry(s, center, affine)
    tw = wt[:, None] * yt
    sw = ws[:, None] * ys
    first = _project_surface(xt, xt - center, tw, atoms, probes, charge_width, dipole_width, gaussian_kernel)
    second = _project_surface(xs, xs - center, sw, atoms, probes, charge_width, dipole_width, gaussian_kernel)
    coupling, field, direct = (0.5 * (a + b) for a, b in zip(first, second))
    if _sers_native is None:
        d_ref = np.linalg.norm(t[:, None] - s, axis=-1)
        d_actual = np.linalg.norm((t[:, None] - s) @ affine.T, axis=-1)
        sk = 1 / d_actual - 1 / (radius * d_ref)
        dk = 0.5 * (d_ref**2 * radius**3 / d_actual**3 - 1 / d_ref)
    else:
        sk, dk = _sers_native.surface_deformation(t, s, *axes)
    deform_s = tw.T @ (sk @ sw)
    deform_d = tw.T @ (dk @ sw) - ys.T @ ((ws * (wt @ dk))[:, None] * ys)
    single = np.diag(4 * np.pi / ((2 * degrees + 1) * radius)) + (deform_s + deform_s.T) / 2
    normal = np.diag(2 * np.pi / (2 * degrees + 1)) + (deform_d + deform_d.T) / 2
    transmission = np.linalg.solve(2 * np.pi * np.eye(len(degrees)) - normal, single)
    return coupling, field, direct, single, (transmission + transmission.T) / 2
