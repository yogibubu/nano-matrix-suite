"""Same-field centrifugal-distortion comparison in rectilinear and distance coordinates."""

import argparse
from itertools import product
import json
from math import factorial, prod
from pathlib import Path
import socket

import numpy as np
from numpy.polynomial.chebyshev import cheb2poly
from scipy.fft import dctn

from compare_h2s_sextic_field import h2s_metric_symmetry

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_dvr.eckart_jet import PROTOCOL_ID, audit_coordinate_jet, local_eckart_rotation_torch
from matrix_gaussian.fchk import read_gaussian_fchk
from matrix_rovib.conversions import conversion_factor
from matrix_smith.curvilinear_tunneling import mass_eckart_align
from matrix_trinity.rectilinear_rovibrational import (
    _rectilinear_velocity_jets, rectilinear_kinetic_taylor,
)
from matrix_trinity.reference_consistent_composite import pullback_potential_jet, tensor_fingerprint
from matrix_trinity.sonic_rovibrational import _ROTATIONAL_METRIC_CM

BONDS = np.array([[-1., 1., 0.], [-1., 0., 1.], [0., -1., 1.]])


def monomial(powers):
    return tuple(i for i, count in enumerate(powers) for _ in range(count))


def factorials(powers):
    return prod(factorial(count) for count in powers)


def tensor(get_coefficient, order):
    def component(*choices):
        x = np.array(choices, dtype=int)
        powers = tuple(np.bincount(x, minlength=3))
        return get_coefficient(powers) * factorials(powers)

    rows = [component(*choices) for choices in product(range(3), repeat=order)]
    return np.asarray(rows).reshape((3,) * order)


class H2SCoordinateMap:
    def __init__(self, rectilinear, masses):
        self.masses = masses
        self.reference = rectilinear.kinematics.coordinates_principal_A / BOHR_TO_ANGSTROM
        _, self.velocity_zero, self.rotational_derivatives = _rectilinear_velocity_jets(
            rectilinear.kinematics, masses, rectilinear.frequencies_cm,
        )
        self.displacements = self.velocity_zero[:3]
        self.velocity_derivatives = np.zeros((3, *self.velocity_zero.shape))
        self.velocity_derivatives[:, 3:] = self.rotational_derivatives
        self.projection = np.linalg.pinv(self.displacements.reshape(3, 9).T)
        origin = BONDS @ self.reference
        displaced = np.einsum("ba,iaq->biq", BONDS, self.displacements)
        self.squared_origin = np.einsum("bi,bi->b", origin, origin)
        self.linear = 2 * np.einsum("bi,bki->bk", origin, displaced)
        second = 2 * np.einsum("bik,bjk->bij", displaced, displaced)
        self.curvature = np.einsum("ab,bij->aij", np.linalg.inv(self.linear), second)
        _, self.reference_rotation = mass_eckart_align(
            self.triangle(np.zeros(3)), self.reference, masses, return_rotation=True,
        )

    def triangle(self, normal):
        s1, s2, shh = self.squared_origin + self.linear @ normal
        side = np.sqrt(s1)
        x = (s1+s2-shh) / (2*side)
        return np.array([[0., 0., 0.], [side, 0., 0.], [x, np.sqrt(s2-x*x), 0.]])

    def rectilinear(self, normal):
        aligned = mass_eckart_align(self.triangle(normal), self.reference, self.masses)
        return self.projection @ (aligned - self.reference).ravel()

    def metric_and_scalar(self, q):
        velocity = self.velocity_zero + np.einsum("i,iakc->akc", q, self.velocity_derivatives)
        covariant = np.einsum("aiq,i,biq->ab", velocity, self.masses, velocity)
        inverse = np.linalg.inv(covariant)
        rect = _ROTATIONAL_METRIC_CM * inverse
        derivatives = np.einsum("kaiq,i,biq->kab", self.velocity_derivatives, self.masses, velocity)
        derivative_metric = -_ROTATIONAL_METRIC_CM * (inverse @ (derivatives + derivatives.swapaxes(1, 2)) @ inverse)
        divergence = np.einsum("iij->j", derivative_metric[:3, :3, :3])

        jac = np.eye(3) + np.einsum("aij,j->ai", self.curvature, q)
        left = np.linalg.solve(jac, self.curvature.transpose(2, 0, 1))
        jacobian_log_gradient = -np.trace(left, axis1=1, axis2=2)
        jacobian_log_hessian = np.einsum("iab,jba->ij", left, left)
        g = rect[:3, :3]
        scalar = (-np.trace(rect[3:, 3:])/8
                  + (divergence @ jacobian_log_gradient + np.sum(g*jacobian_log_hessian))/4
                  - jacobian_log_gradient @ g @ jacobian_log_gradient/8)
        transform = np.eye(6)
        transform[:3, :3] = jac
        metric = transform @ rect @ transform.T
        return (metric + metric.T)/2, float(scalar)

    def differential_checks(self):
        import torch
        torch.set_default_dtype(torch.float64)
        masses = torch.tensor(self.masses)
        reference = torch.tensor(self.reference)
        reference_rotation = torch.tensor(self.reference_rotation)
        linear = torch.tensor(self.linear)
        squared_origin = torch.tensor(self.squared_origin)
        projection = torch.tensor(self.projection)
        zero = torch.tensor(0.)
        axes = torch.eye(3)

        def embedding(normal):
            s1, s2, shh = squared_origin+linear@normal
            side = torch.sqrt(s1)
            x = (s1+s2-shh)/(2*side)
            origin = torch.zeros(3)
            xyz = torch.stack((origin, torch.stack((side, zero, zero)),
                               torch.stack((x, torch.sqrt(s2-x*x), zero)))) @ reference_rotation
            centered = xyz - (masses[:, None]*xyz).sum(0)/masses.sum()
            return centered @ local_eckart_rotation_torch(centered, reference, masses)

        def coordinates(normal):
            return projection @ (embedding(normal)-reference).flatten()

        def independent_inverse(normal):
            geometry = embedding(normal)
            tangent = torch.func.jacfwd(embedding)(normal).permute(2, 0, 1)
            rot = torch.linalg.cross(axes[:, None, :].expand(-1, 3, -1),
                                    geometry[None, :, :].expand(3, -1, -1), dim=2)
            velocities = torch.cat((tangent, rot))
            gram = torch.einsum("aiq,i,biq->ab", velocities, masses, velocities)
            return _ROTATIONAL_METRIC_CM * torch.linalg.inv(gram), torch.linalg.slogdet(gram)[1]/2

        origin = torch.zeros(3)
        coordinate_jets = []
        derivative = coordinates
        for _ in range(4):
            derivative = torch.func.jacfwd(derivative)
            coordinate_jets.append(derivative(origin).numpy())
        audit = audit_coordinate_jet(self.rectilinear, *coordinate_jets[:2])
        metric_error, scalar_error, log_density_spread = 0., 0., 0.
        log_density0 = float(independent_inverse(origin)[1])
        for q in (np.zeros(3), np.array([.17, -.11, .12]), np.array([-.21, .09, -.16]),
                  np.array([.35, .25, -.31]), np.array([-.43, .32, .29])):
            metric, scalar = self.metric_and_scalar(self.rectilinear(q))
            gm, density = independent_inverse(torch.tensor(q))
            metric_error = max(metric_error, float(np.max(abs(metric-gm.numpy()))))
            log_density_spread = max(log_density_spread, abs(float(density)-log_density0))
            # The triatomic volume is proportional to r1*r2*r12 times
            # dr1 dr2 dr12, hence a constant in the three squared distances.
            scalar_error = max(scalar_error, abs(scalar))
        if (not audit["passed"] or metric_error > 2e-8 or scalar_error > 2e-8
                or log_density_spread > 2e-10):
            raise ValueError(f"coordinate or metric covariance failed: {audit}, "
                             f"{metric_error}, {scalar_error}, {log_density_spread}")
        return coordinate_jets, audit, metric_error, scalar_error, log_density_spread


def coefficients(values, nodes, radius):
    """Chebyshev interpolation on a tensor product, converted to monomials."""
    expansion = dctn(values, axes=(0, 1, 2), type=2) / nodes**3
    expansion[0] /= 2
    expansion[:, 0] /= 2
    expansion[:, :, 0] /= 2
    transform = np.zeros((nodes, nodes))
    for i in range(nodes):
        column = cheb2poly(np.eye(nodes)[i])
        transform[:len(column), i] = column / radius**np.arange(len(column))
    return np.einsum("ia,jb,kc,abc...->ijk...", transform[:9], transform[:9], transform[:9], expansion,
                     optimize=True)


def prepare(field, gradient, output):
    omega = field["frequencies_cm"]
    masses = field["masses_amu"]
    rect = rectilinear_kinetic_taylor(field["geometry_bohr"] * BOHR_TO_ANGSTROM,
                                    masses, field["modes_mw"], omega)
    chart = H2SCoordinateMap(rect, masses)
    maps, audit, metric_error, scalar_error, volume_spread = chart.differential_checks()
    source_powers = field["powers"]
    source_tensors = dict(zip(map(tuple, source_powers), field["derivatives_cm"][0], strict=True))
    source = (np.array(0.), gradient, np.diag(omega),
              tensor(lambda p: source_tensors.get(p, 0.)/factorials(p), 3),
              tensor(lambda p: source_tensors.get(p, 0.)/factorials(p), 4))
    exact_lower = pullback_potential_jet(source, maps)
    force_free_lower = pullback_potential_jet((source[0], np.zeros(3), *source[2:]), maps)
    source_coefficients = np.array([source_tensors[tuple(p)]/factorials(p) for p in source_powers])

    mode_exchange, exchange_mask, plane_mask = h2s_metric_symmetry(rect.kinematics)

    powers = [p for p in product(range(9), repeat=3) if sum(p)<=8]
    metric_powers = [p for p in powers if sum(p)<=6]
    potential_powers = [p for p in powers if sum(p)>=3 and np.prod(mode_exchange**p)==1]
    archive = []
    checks = []
    for radius, count in ((.8, 13), (1.0, 15)):
        nodes = radius*np.cos(np.pi*(np.arange(count)+.5)/count)
        sampled = []
        closure = 0.
        for v in product(nodes, repeat=3):
            q = chart.rectilinear(v)
            reconstructed = q + np.einsum("aij,i,j->a", chart.curvature, q, q)/2
            closure = max(closure, np.max(abs(reconstructed-v)))
            gm, u = chart.metric_and_scalar(q)
            potential = .5 * (omega*q) @ q + source_coefficients @ np.prod(q**source_powers, axis=1)
            sampled.append(np.r_[gm.flatten(), u, potential, potential + gradient@q])
        poly = coefficients(np.array(sampled).reshape(count, count, count, 39), count, radius)

        lower_error = max(np.max(abs(tensor(lambda p: poly[p][38], n)-exact_lower[n]))
                          for n in range(1,5))
        if closure > 2e-10 or lower_error > 1e-6:
            raise ValueError(f"coordinate round trip or force transport failed: {closure:g}, {lower_error:g}")
        metric = []
        for p in metric_powers:
            mask = ((exchange_mask*np.prod(mode_exchange**p)==1)
                    & (plane_mask))
            value = poly[p][:36].reshape(6, 6)*mask
            metric.append(rect.metric_cm[()] if sum(p)==0 else value)
        scalar = [poly[p][36] if np.prod(mode_exchange**p)==1 else 0. for p in metric_powers]
        potential = [poly[p][37]*factorials(p) for p in potential_powers]
        archive.append((np.asarray(metric), np.array(scalar), np.array(potential)))
        checks.append({"radius": radius, "nodes_per_axis": count,
                       "coordinate_roundtrip_max": float(closure),
                       "force_inclusive_pullback_max_error_cm": float(lower_error)})

    indices = np.full((len(metric_powers), 6), -1, dtype=int)
    for i, p in enumerate(metric_powers):
        indices[i, :sum(p)] = monomial(p)
    for i, (metric, scalar, potential) in enumerate(archive):
        np.savez_compressed(output / f"curvilinear_{i+1}.npz", frequencies_cm=omega,
                            powers=potential_powers, derivatives_cm=potential[None, :],
                            metric_indices=indices, metric_coefficients_cm=metric,
                            scalar_coefficients_cm=scalar)
    np.savez_compressed(output / "rectilinear_fine.npz", geometry_bohr=field["geometry_bohr"],
                        frequencies_cm=omega, masses_amu=masses, modes_mw=field["modes_mw"],
                        powers=source_powers, derivatives_cm=field["derivatives_cm"][:1])
    result = {"coordinate_jet": audit, "protocol": PROTOCOL_ID,
              "direct_metric_max_difference_cm": metric_error,
              "direct_scalar_max_difference_cm": scalar_error,
              "direct_log_volume_max_variation": volume_spread, "interpolation_checks": checks,
              "measured_force_max_cm": float(np.max(abs(gradient))),
              "fourth_derivative_source_force_contribution_max_cm": float(
                  np.max(abs(exact_lower[4]-force_free_lower[4]))),
              "coordinate_map_sha256": tensor_fingerprint(maps),
              "between_grids_max_differences_cm": {
                  name: float(np.max(abs(a-b))) for name,a,b in
                  zip(("metric_coefficients","scalar_coefficients","raw_potential_derivatives"),
                      archive[0], archive[1], strict=True)},
              "model": "stationary sextic revDSD polynomial and complete curvilinear pullback"}
    (output/"coordinate_field_checks.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


def main():
    from matrix_core.protocol_library import load_keymaker_protocol_library
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("field", type=Path)
    parser.add_argument("reference_fchk", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if socket.getfqdn() != "oracle.sns.it":
        raise SystemExit("Oracle is required")
    load_keymaker_protocol_library().resolve(PROTOCOL_ID)
    args.output.mkdir(parents=True, exist_ok=True)
    ref = read_gaussian_fchk(args.reference_fchk)
    with np.load(args.field) as field:
        if not np.allclose(field["geometry_bohr"], ref.cartesian_coordinates_bohr, atol=1e-10):
            raise ValueError("force evidence must be in the frozen reference frame")
        gradient = conversion_factor("FAC0AU")*(field["tangent_bohr"].T @ ref.cartesian_gradient_hartree_per_bohr)
        prepare(field, gradient, args.output)


if __name__ == "__main__":
    main()
