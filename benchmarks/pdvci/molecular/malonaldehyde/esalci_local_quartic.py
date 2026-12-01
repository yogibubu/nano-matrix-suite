"""Semidiagonal minimum quartic field in frozen ESALC-I modes."""

from __future__ import annotations

from itertools import combinations_with_replacement, permutations
from math import factorial

import numpy as np

from fit_minimum_path_field import b_matrix, internal_jet
from matrix_smith.evaluation import evaluate_gic_values


def _realizer(definition, selected, minimum, mode_map, basis, reference,
              step_angstrom):
    masses = np.repeat(
        np.array([12, 1.007825, 12, 1.007825, 12, 1.007825,
                  1.007825, 15.9949, 15.9949]), 2)
    centered = minimum[:, :2] - np.average(
        minimum[:, :2], axis=0, weights=masses[::2])
    external = np.zeros((3, 18))
    external[0, 0::2] = masses[::2]
    external[1, 1::2] = masses[::2]
    external[2, 0::2] = -masses[::2] * centered[:, 1]
    external[2, 1::2] = masses[::2] * centered[:, 0]
    frame = minimum[:, :2].reshape(-1)

    def realize(coordinate):
        target = reference + mode_map @ basis @ coordinate
        x = minimum.copy()
        for _ in range(12):
            residual = np.r_[
                evaluate_gic_values(
                    definition, coordinates_angstrom=x)[selected] - target,
                external @ (x[:, :2].reshape(-1) - frame),
            ]
            if np.linalg.norm(residual, ord=np.inf) < 2e-11:
                return x
            jacobian = np.vstack(
                (b_matrix(definition, selected, x)[:, np.arange(27).reshape(9, 3)[:, :2].ravel()],
                 external))
            x[:, :2] += np.linalg.solve(jacobian, -residual).reshape(9, 2)
        raise RuntimeError("ESALC-I back transformation did not converge")

    tangent = np.linalg.solve(
        np.vstack((b_matrix(definition, selected, minimum)[
            :, np.arange(27).reshape(9, 3)[:, :2].ravel()], external)),
        np.vstack((mode_map @ basis, np.zeros((3, 15)))))
    step = step_angstrom / np.linalg.norm(tangent, axis=0)
    return realize, step


def local_force_field(pes, definition, selected, minimum, mode_map,
                      basis, reference, e0, step_angstrom=0.012):
    realize, step = _realizer(
        definition, selected, minimum, mode_map, basis, reference, step_angstrom)
    count = len(step)
    zero = np.zeros(count)
    cache = {}

    def hessian(displacement):
        key = tuple(displacement)
        if key not in cache:
            geometry = realize(displacement)
            cache[key] = internal_jet(
                pes, definition, selected, geometry, mode_map,
                basis, reference, e0)[3]
        return cache[key]

    f2 = hessian(zero)
    f3 = np.empty((count,) * 3)
    f4_sampled = np.zeros((count,) * 4)
    plus, minus = [], []
    for i in range(count):
        delta = np.zeros(count)
        delta[i] = step[i]
        plus.append(hessian(delta))
        minus.append(hessian(-delta))
        f3[:, :, i] = (plus[-1] - minus[-1]) / (2 * step[i])
        f4_sampled[:, :, i, i] = (plus[-1] + minus[-1] - 2 * f2) / step[i]**2

    # Every semidiagonal entry has at least one repeated index. Average the
    # equivalent single-mode estimates and then populate its full permutation
    # orbit. Four-distinct entries are not acquired by this stencil.
    f4 = np.zeros_like(f4_sampled)
    for indices in combinations_with_replacement(range(count), 4):
        repeated = {index for index in indices if indices.count(index) >= 2}
        if not repeated:
            continue
        estimates = []
        for index in repeated:
            remainder = list(indices)
            remainder.remove(index)
            remainder.remove(index)
            estimates.append(f4_sampled[remainder[0], remainder[1], index, index])
        value = float(np.mean(estimates))
        for order in set(permutations(indices)):
            f4[order] = value

    def symmetrize(tensor):
        return sum(np.transpose(tensor, order)
                   for order in permutations(range(tensor.ndim))) / factorial(tensor.ndim)

    return (symmetrize(f2), symmetrize(f3), f4), step, len(cache)
