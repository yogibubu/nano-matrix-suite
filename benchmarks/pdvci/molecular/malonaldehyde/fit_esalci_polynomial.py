"""Fit a transfer valley from a semidiagonal ESALC-I quartic field.

The quadratic and cubic jets and transverse pure quartics remain anchored at
the minimum. Mixed quartics involving the transfer mode are adjustable, as are
higher-order transfer couplings. Independent path midpoints and displaced
geometries validate the resulting polynomial.
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations, combinations_with_replacement, product
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.linalg import null_space

from decompose_high_level_bath_zpe import MASSES
from esalci_local_quartic import local_force_field
from fit_minimum_path_field import DEFINITION, b_matrix, internal_jet
from minimum_quartic_dvr import DATA, PublishedPES, saddle_modes
from symmetric_qim_dvr import HARTREE_TO_CM
from matrix_gf import gf_from_cartesian_hessian_and_gic_b_matrix
from matrix_smith import read_gic_definition_from_xyzin
from matrix_smith.evaluation import evaluate_gic_values


def semidiagonal_quartic(tensor):
    indices = np.indices(tensor.shape).reshape(4, -1).T
    mask = np.fromiter((len(set(row)) <= 3 for row in indices), bool,
                       count=len(indices)).reshape(tensor.shape)
    return np.where(mask, tensor, 0.0)


def powers_for_degree(maximum, active_transverse=()):
    terms = []
    # The acquired semidiagonal quartic supplies the starting coefficients.
    # Its mixed transfer entries may be refined by the valley observations.
    for rest in combinations_with_replacement(range(15), 3):
        if not any(index != 0 for index in rest):
            continue
        transverse = [index for index in rest if index != 0]
        if len(transverse) == 3 and not set(transverse) <= set(active_transverse):
            continue
        exponent = np.zeros(15, dtype=int)
        exponent[0] = 1
        for index in rest:
            exponent[index] += 1
        terms.append(exponent)
    for n in range(5, maximum + 1):
        exponent = np.zeros(15, dtype=int)
        exponent[0] = n
        terms.append(exponent.copy())
    for mode in range(1, 15):
        for n in range(4, maximum):
            exponent = np.zeros(15, dtype=int)
            exponent[0], exponent[mode] = n, 1
            terms.append(exponent.copy())
    for left in range(1, 15):
        for right in range(left, 15):
            for n in range(3, maximum - 1):
                exponent = np.zeros(15, dtype=int)
                exponent[0] = n
                exponent[left] += 1
                exponent[right] += 1
                terms.append(exponent.copy())
    return np.asarray(terms)


def monomial_row(coordinate, powers, scales, derivative=()):
    remaining = powers.copy()
    prefactor = np.ones(len(powers))
    for index in derivative:
        prefactor *= remaining[:, index] / scales[index]
        remaining[:, index] -= 1
    valid = np.all(remaining >= 0, axis=1)
    remaining = np.maximum(remaining, 0)
    return prefactor * valid * np.prod(
        np.power(coordinate[None, :] / scales[None, :], remaining), axis=1)


def quartic_jet(coordinate, gradient0, f2, f3, f4):
    x = np.asarray(coordinate)
    energy = (gradient0 @ x
              + np.einsum("ij,i,j", f2, x, x) / 2
              + np.einsum("ijk,i,j,k", f3, x, x, x) / 6
              + np.einsum("ijkl,i,j,k,l", f4, x, x, x, x) / 24)
    gradient = (gradient0 + f2 @ x
                + np.einsum("ijk,j,k->i", f3, x, x) / 2
                + np.einsum("ijkl,j,k,l->i", f4, x, x, x) / 6)
    hessian = (f2 + np.einsum("ijk,k->ij", f3, x)
               + np.einsum("ijkl,k,l->ij", f4, x, x) / 2)
    return float(energy), gradient, hessian


def polynomial_jet(coordinate, powers, coefficients, scales):
    energy = monomial_row(coordinate, powers, scales) @ coefficients
    gradient = np.array([
        monomial_row(coordinate, powers, scales, (i,)) @ coefficients
        for i in range(15)])
    hessian = np.array([
        [monomial_row(coordinate, powers, scales, (i, j)) @ coefficients
         for j in range(15)] for i in range(15)])
    return float(energy), gradient, hessian


def fit_coefficients(training, offpath_training, local, gradient0, powers,
                     scales, physical_steps, ridge=1e-7,
                     path_energy_weight=1.0):
    f2, f3, f4 = local
    rows, targets = [], []
    upper = np.triu_indices(15)
    for actual in training:
        energy, coordinate, gradient, hessian = actual
        base_e, base_g, base_h = quartic_jet(
            coordinate, gradient0, f2, f3, f4)
        rows.append(monomial_row(coordinate, powers, scales)
                    * path_energy_weight)
        targets.append((energy - base_e) * path_energy_weight)
        for i in range(15):
            rows.append(monomial_row(coordinate, powers, scales, (i,))
                        * physical_steps[i] * 0.3)
            targets.append((gradient[i] - base_g[i]) * physical_steps[i] * 0.3)
        for i, j in zip(*upper, strict=True):
            rows.append(monomial_row(coordinate, powers, scales, (i, j))
                        * physical_steps[i] * physical_steps[j] * 0.08)
            targets.append((hessian[i, j] - base_h[i, j])
                           * physical_steps[i] * physical_steps[j] * 0.08)
    for anchor, shifted, actual_difference in offpath_training:
        base_difference = (quartic_jet(shifted, gradient0, f2, f3, f4)[0]
                           - quartic_jet(anchor, gradient0, f2, f3, f4)[0])
        rows.append(monomial_row(shifted, powers, scales)
                    - monomial_row(anchor, powers, scales))
        targets.append(actual_difference - base_difference)
    design = np.asarray(rows)
    target = np.asarray(targets)
    norms = np.maximum(np.linalg.norm(design, axis=0), 1e-15)
    normalized = design / norms
    normal = normalized.T @ normalized
    coefficients = np.linalg.solve(
        normal + ridge * np.eye(len(powers)), normalized.T @ target) / norms
    return coefficients, float(np.linalg.norm(design @ coefficients - target))


def evaluate_field(coordinate, local, gradient0, powers, coefficients, scales):
    baseline = quartic_jet(coordinate, gradient0, *local)
    correction = polynomial_jet(coordinate, powers, coefficients, scales)
    return tuple(a + b for a, b in zip(baseline, correction, strict=True))


def evaluate_energy(coordinate, local, gradient0, powers, coefficients, scales):
    x = np.asarray(coordinate)
    f2, f3, f4 = local
    return float(
        gradient0 @ x + np.einsum("ij,i,j", f2, x, x) / 2
        + np.einsum("ijk,i,j,k", f3, x, x, x) / 6
        + np.einsum("ijkl,i,j,k,l", f4, x, x, x, x) / 24
        + monomial_row(x, powers, scales) @ coefficients)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pes = PublishedPES(args.library)
    _, minimum, _, _ = saddle_modes(pes)
    definition = read_gic_definition_from_xyzin(DEFINITION)
    selected = [i for i, gic in enumerate(definition.gics)
                if "Str" in gic.name or "Bend" in gic.name]
    _, h0 = pes.evaluate(minimum, hessian=True)
    b0 = b_matrix(definition, selected, minimum)
    mode_map = gf_from_cartesian_hessian_and_gic_b_matrix(
        h0, b0, MASSES,
        gic_labels=tuple(definition.gics[i].name for i in selected)).modes_internal
    reference = evaluate_gic_values(definition, coordinates_angstrom=minimum)[selected]
    records = json.loads((DATA / "relaxed_qim_1d.json").read_text())["records"]
    records = [r for r in records if r["q"] <= 0.9000001]
    q_saved = np.asarray([r["q"] for r in records])
    xyz_saved = np.asarray([r["xyz_angstrom"] for r in records])
    geometry = PchipInterpolator(q_saved, xyz_saved, axis=0)
    path_coordinates = [np.linalg.solve(
        mode_map, evaluate_gic_values(
            definition, coordinates_angstrom=np.asarray(xyz))[selected] - reference)
        for xyz in xyz_saved]
    direction = path_coordinates[9] - path_coordinates[7]
    direction /= np.linalg.norm(direction)
    basis = np.column_stack((direction, null_space(direction[None, :])))
    e0 = pes.evaluate(minimum)
    dense_q = np.linspace(0, 0.9, 37)
    training = [internal_jet(
        pes, definition, selected, np.asarray(geometry(q)),
        mode_map, basis, reference, e0)
        for index, q in enumerate(dense_q) if index != 16]
    minimum_jet = internal_jet(
        pes, definition, selected, minimum, mode_map, basis, reference, e0)
    training.append(minimum_jet)
    midpoints = (dense_q[:-1] + dense_q[1:]) / 2
    holdout = [(float(q), internal_jet(
        pes, definition, selected, np.asarray(geometry(q)),
        mode_map, basis, reference, e0)) for q in midpoints]
    holdout.append((0.4, internal_jet(
        pes, definition, selected, np.asarray(geometry(0.4)),
        mode_map, basis, reference, e0)))
    full, step, samples = local_force_field(
        pes, definition, selected, minimum, mode_map, basis, reference, e0)
    local = (full[0], full[1], semidiagonal_quartic(full[2]))
    gradient0 = minimum_jet[2]
    minv = 1 / np.repeat(MASSES, 3)
    tangent = ((minv[:, None] * b0.T)
               @ np.linalg.inv((b0 * minv) @ b0.T) @ mode_map @ basis)
    physical_steps = 0.02 / np.linalg.norm(tangent, axis=0)
    coordinates = np.asarray([jet[1] for jet in training])
    scales = np.maximum(np.max(abs(coordinates), axis=0), physical_steps)
    active_transverse = tuple(int(1 + i) for i in np.argsort(scales[1:])[-6:])
    powers = powers_for_degree(10, active_transverse)
    offpath_training = []
    for q in dense_q[::2]:
        if abs(q - 0.4) < 1e-12:
            continue
        xyz = np.asarray(geometry(q))
        anchor_energy = (pes.evaluate(xyz) - e0) * HARTREE_TO_CM
        anchor_values = evaluate_gic_values(
            definition, coordinates_angstrom=xyz)[selected]
        anchor = basis.T @ np.linalg.solve(mode_map, anchor_values - reference)
        b = b_matrix(definition, selected, xyz)
        tangent_q = ((minv[:, None] * b.T)
                     @ np.linalg.inv((b * minv) @ b.T) @ mode_map @ basis)
        displacement_sets = [(mode,) for mode in range(1, 15)]
        displacement_sets += list(combinations(active_transverse, 2))
        displacement_sets += list(combinations(active_transverse[:4], 3))
        for modes in displacement_sets:
            for signs in product((-1, 1), repeat=len(modes)):
                vector = sum((sign * 0.015 / np.linalg.norm(tangent_q[:, mode]))
                             * tangent_q[:, mode]
                             for mode, sign in zip(modes, signs, strict=True))
                shifted_xyz = xyz + vector.reshape(9, 3)
                shifted_values = evaluate_gic_values(
                    definition, coordinates_angstrom=shifted_xyz)[selected]
                shifted = basis.T @ np.linalg.solve(
                    mode_map, shifted_values - reference)
                difference = ((pes.evaluate(shifted_xyz) - e0)
                              * HARTREE_TO_CM - anchor_energy)
                offpath_training.append((anchor, shifted, difference))
    coefficients, fit_norm = fit_coefficients(
        training, offpath_training, local, gradient0, powers, scales,
        physical_steps)
    errors = []
    offpath = []
    for q, (energy, coordinate, gradient, hessian) in holdout:
        predicted = evaluate_field(
            coordinate, local, gradient0, powers, coefficients, scales)
        errors.append({
            "q_ts": q, "energy_cm": predicted[0] - energy,
            "gradient_physical_cm": float(np.max(abs(
                (predicted[1] - gradient) * physical_steps))),
            "hessian_physical_cm": float(np.max(abs(
                (predicted[2] - hessian)
                * physical_steps[:, None] * physical_steps[None, :]))),
        })
        xyz = np.asarray(geometry(q))
        b = b_matrix(definition, selected, xyz)
        tangent_q = ((minv[:, None] * b.T)
                     @ np.linalg.inv((b * minv) @ b.T) @ mode_map @ basis)
        for mode in range(1, 15):
            unit = 0.01 / np.linalg.norm(tangent_q[:, mode])
            for displacement in (-2 * unit, -unit, unit, 2 * unit):
                shifted = xyz + (displacement * tangent_q[:, mode]).reshape(9, 3)
                values = evaluate_gic_values(
                    definition, coordinates_angstrom=shifted)[selected]
                coordinate_shifted = basis.T @ np.linalg.solve(
                    mode_map, values - reference)
                actual = (pes.evaluate(shifted) - e0) * HARTREE_TO_CM - energy
                predicted_shift = evaluate_energy(
                    coordinate_shifted, local, gradient0,
                    powers, coefficients, scales) - predicted[0]
                offpath.append(float(predicted_shift - actual))
    np.savez_compressed(args.output.with_suffix(".npz"),
                        f2=local[0], f3=local[1], f4=local[2],
                        gradient0=gradient0, powers=powers,
                        coefficients_cm=coefficients, scales=scales,
                        mode_map=mode_map, basis=basis, reference=reference,
                        minimum_geometry_angstrom=minimum,
                        local_difference_steps=step)
    result = {
        "schema": "matrix.pdvci.malonaldehyde.esalci_polynomial.v1",
        "form": "semidiagonal quartic + fitted mixed transfer quartics + higher transfer couplings",
        "maximum_total_order": 10,
        "quadratic_and_cubic_fixed": True,
        "pure_transverse_quartic_fixed": True,
        "mixed_transfer_quartic_adjustable": True,
        "active_transverse_for_cubic_products": active_transverse,
        "offpath_training_points": len(offpath_training),
        "mixed_transfer_quartic_terms": int(np.count_nonzero(
            np.sum(powers, axis=1) == 4)),
        "four_distinct_transfer_quartic_terms": int(sum(
            np.count_nonzero(exponent) == 4
            for exponent in powers if np.sum(exponent) == 4)),
        "path_training_points": len(training),
        "path_holdout_points": len(holdout),
        "offpath_holdout_points": len(offpath),
        "fit_weighted_residual_norm_cm": fit_norm,
        "max_path_energy_error_cm": max(abs(e["energy_cm"]) for e in errors),
        "max_path_gradient_error_at_002_angstrom_cm": max(
            e["gradient_physical_cm"] for e in errors),
        "max_path_hessian_error_at_002_angstrom_cm": max(
            e["hessian_physical_cm"] for e in errors),
        "max_offpath_energy_difference_error_cm": max(abs(v) for v in offpath),
        "rms_offpath_energy_difference_error_cm": float(np.sqrt(
            np.mean(np.square(offpath)))),
        "local_hessian_sample_count": samples,
        "kinetic_model_fitted": False,
        "splitting_computed": False,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
