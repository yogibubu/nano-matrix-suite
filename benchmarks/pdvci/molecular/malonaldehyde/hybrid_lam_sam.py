"""Primitive proton-transfer SALC-I and normal-coordinate SAM complement."""

from __future__ import annotations

from itertools import combinations_with_replacement, permutations

import numpy as np
from scipy.linalg import null_space

from decompose_high_level_bath_zpe import BOHR_ANGSTROM, MASSES
from fit_minimum_path_field import b_matrix
from matrix_smith.evaluation import evaluate_gic_values
from matrix_smith.coordinate_kernel.symmetry_detector import symmetry_elements_from_geometry
from symmetric_qim_dvr import HARTREE_TO_CM


class HybridChart:
    def __init__(self, definition, selected, minimum, mode_map, f2_normal):
        self.definition = definition
        self.selected = selected
        self.minimum = np.asarray(minimum)
        self.mode_map = np.asarray(mode_map)
        self.reference = evaluate_gic_values(
            definition, coordinates_angstrom=minimum)[selected]
        self.q_reference = self.transfer_value(minimum)
        b = b_matrix(definition, selected, minimum)
        inverse_mass = 1 / np.repeat(MASSES, 3)
        tangent = ((inverse_mass[:, None] * b.T)
                   @ np.linalg.inv((b * inverse_mass) @ b.T) @ mode_map)
        transfer_gradient = self.transfer_b(minimum) @ tangent
        self.transfer_gradient_normal = transfer_gradient
        norm = np.linalg.norm(transfer_gradient)
        if norm < 1e-8:
            raise ValueError("transfer coordinate has no in-plane tangent")
        inverse_map = np.linalg.inv(mode_map)
        metric_internal = (b * inverse_mass) @ b.T
        metric_normal = inverse_map @ metric_internal @ inverse_map.T
        bath = null_space((transfer_gradient @ metric_normal)[None, :])
        bath_metric = bath.T @ metric_normal @ bath
        eigenvalues, vectors = np.linalg.eigh(bath_metric)
        if np.min(eigenvalues) <= 0:
            raise ValueError("the SAM kinetic metric is not positive")
        bath = bath @ (vectors / np.sqrt(eigenvalues)) @ vectors.T
        coordinates = np.vstack((transfer_gradient, bath.T))
        inverse_coordinates = np.linalg.inv(coordinates)
        local_force = inverse_coordinates.T @ f2_normal @ inverse_coordinates
        _, rotation = np.linalg.eigh(local_force[1:, 1:])
        self.bath = bath @ rotation

    @staticmethod
    def transfer_value(xyz):
        # The two O--H distances exchange under the double-well symmetry.
        return float(np.linalg.norm(xyz[6] - xyz[7])
                     - np.linalg.norm(xyz[6] - xyz[8]))

    @staticmethod
    def transfer_b(xyz):
        first = (xyz[6] - xyz[7]) / np.linalg.norm(xyz[6] - xyz[7])
        second = (xyz[6] - xyz[8]) / np.linalg.norm(xyz[6] - xyz[8])
        row = np.zeros((9, 3))
        row[6], row[7], row[8] = first - second, -first, second
        return row.reshape(-1)

    def values(self, xyz):
        internals = evaluate_gic_values(
            self.definition, coordinates_angstrom=xyz)[self.selected]
        normal = np.linalg.solve(self.mode_map, internals - self.reference)
        return np.r_[self.transfer_value(xyz) - self.q_reference,
                     self.bath.T @ normal]

    def b(self, xyz):
        internal_b = b_matrix(self.definition, self.selected, xyz)
        return np.vstack((self.transfer_b(xyz),
                          self.bath.T @ np.linalg.solve(self.mode_map, internal_b)))

    def tangent(self, xyz):
        b = self.b(xyz)
        inverse_mass = 1 / np.repeat(MASSES, 3)
        return ((inverse_mass[:, None] * b.T)
                @ np.linalg.inv((b * inverse_mass) @ b.T))

    def jet(self, pes, xyz, e0):
        energy, gradient_bohr, hessian_bohr = pes.evaluate(
            xyz, hessian=True, with_gradient=True)
        tangent = self.tangent(xyz)
        gradient_angstrom = gradient_bohr / BOHR_ANGSTROM
        gradient = tangent.T @ gradient_angstrom
        hessian = tangent.T @ hessian_bohr @ tangent / BOHR_ANGSTROM**2
        for i in range(15):
            step = 1e-4 * tangent[:, i].reshape(9, 3)
            b_prime = (self.b(xyz + step) - self.b(xyz - step)) / 2e-4
            hessian[i] -= (gradient_angstrom @ tangent) @ b_prime @ tangent
        return ((energy - e0) * HARTREE_TO_CM,
                self.values(xyz), gradient * HARTREE_TO_CM,
                (hessian + hessian.T) * (HARTREE_TO_CM / 2))

    def _external_frame(self, frame_geometry):
        mass = MASSES
        centered = frame_geometry[:, :2] - np.average(
            frame_geometry[:, :2], axis=0, weights=mass)
        external = np.zeros((3, 18))
        external[0, 0::2] = mass
        external[1, 1::2] = mass
        external[2, 0::2] = -mass * centered[:, 1]
        external[2, 1::2] = mass * centered[:, 0]
        return external

    def realize(self, target, *, start_geometry=None):
        frame_geometry = (self.minimum if start_geometry is None
                          else np.asarray(start_geometry))
        xyz = frame_geometry.copy()
        external = self._external_frame(frame_geometry)
        in_plane = np.arange(27).reshape(9, 3)[:, :2].ravel()
        frame = frame_geometry[:, :2].ravel()
        for _ in range(15):
            residual = np.r_[self.values(xyz) - target,
                             external @ (xyz[:, :2].ravel() - frame)]
            if np.max(abs(residual)) < 2e-10:
                return xyz
            jacobian = np.vstack((self.b(xyz)[:, in_plane], external))
            xyz[:, :2] += np.linalg.solve(jacobian, -residual).reshape(9, 2)
        raise RuntimeError("hybrid-coordinate back transformation did not converge")

    def local_field(self, pes, e0, step_angstrom=0.012, *, center_geometry=None):
        center_geometry = (self.minimum if center_geometry is None
                           else np.asarray(center_geometry))
        center_coordinate = self.values(center_geometry)
        tangent = self.tangent(center_geometry)
        steps = step_angstrom / np.linalg.norm(tangent, axis=0)
        center = self.jet(pes, center_geometry, e0)[3]
        cubic = np.zeros((15,) * 3)
        sampled = np.zeros((15,) * 4)
        for i in range(15):
            delta = np.zeros(15)
            delta[i] = steps[i]
            plus = self.jet(pes, self.realize(
                center_coordinate + delta, start_geometry=center_geometry), e0)[3]
            minus = self.jet(pes, self.realize(
                center_coordinate - delta, start_geometry=center_geometry), e0)[3]
            cubic[:, :, i] = (plus - minus) / (2 * steps[i])
            sampled[:, :, i, i] = (plus + minus - 2 * center) / steps[i]**2
        quartic = np.zeros_like(sampled)
        for indices in combinations_with_replacement(range(15), 4):
            repeated = {i for i in indices if indices.count(i) >= 2}
            if not repeated:
                continue
            estimates = []
            for i in repeated:
                rest = list(indices)
                rest.remove(i)
                rest.remove(i)
                estimates.append(sampled[rest[0], rest[1], i, i])
            for ordered in set(permutations(indices)):
                quartic[ordered] = np.mean(estimates)
        cubic = sum(np.transpose(cubic, order)
                    for order in permutations(range(3))) / 6
        return (center, cubic, quartic), steps, 31


class SymmetryPairedHybridChart(HybridChart):
    """TS-centred chart with exact well-exchange parity for every coordinate."""

    def __init__(self, definition, selected, saddle, mode_map, f2_normal,
                 symbols):
        super().__init__(definition, selected, saddle, mode_map, f2_normal)
        operations, _classes, permutations = symmetry_elements_from_geometry(
            symbols, saddle, tol=1e-3, max_n=2)
        for (_name, rotation, _error), permutation in zip(
            operations, permutations, strict=True
        ):
            if np.linalg.det(rotation) < 0 or tuple(permutation) == tuple(
                range(len(symbols))
            ):
                continue
            symmetry = np.zeros((saddle.size, saddle.size))
            for source, destination in enumerate(permutation):
                symmetry[3 * destination:3 * destination + 3,
                         3 * source:3 * source + 3] = rotation
            if not np.allclose(symmetry @ saddle.ravel(), saddle.ravel(), atol=1e-7):
                continue
            raw_b = super().b(saddle)
            transformed = raw_b @ symmetry
            parity = np.sign(np.einsum("ij,ij->i", raw_b, transformed))
            residual = np.linalg.norm(transformed - parity[:, None] * raw_b,
                                      axis=1) / np.linalg.norm(raw_b, axis=1)
            if parity[0] == -1 and np.max(residual) < 1e-6:
                self.symmetry = symmetry
                self.parity = parity
                return
        raise ValueError("no exact well-exchange parity for the hybrid chart")

    def partner(self, xyz):
        return (self.symmetry @ np.asarray(xyz).reshape(-1)).reshape(
            np.asarray(xyz).shape)

    def values(self, xyz):
        raw = super().values(xyz)
        partner = super().values(self.partner(xyz))
        return (raw + self.parity * partner) / 2

    def b(self, xyz):
        raw = super().b(xyz)
        partner = super().b(self.partner(xyz)) @ self.symmetry
        return (raw + self.parity[:, None] * partner) / 2
