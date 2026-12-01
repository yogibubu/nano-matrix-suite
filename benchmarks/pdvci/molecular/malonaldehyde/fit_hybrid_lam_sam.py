"""Minimum quartic plus sparse transfer-valley fit in primitive LAM/SAM coordinates."""

from __future__ import annotations

import argparse
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from decompose_high_level_bath_zpe import MASSES
from fit_esalci_polynomial import (
    evaluate_energy, evaluate_field, fit_coefficients, powers_for_degree,
)
from fit_minimum_path_field import DEFINITION, b_matrix, internal_jet
from hybrid_lam_sam import SymmetryPairedHybridChart
from minimum_quartic_dvr import DATA, PublishedPES, saddle_modes
from paired_hybrid_field import joined_field
from matrix_gf import gf_from_cartesian_hessian_and_gic_b_matrix
from matrix_smith import read_gic_definition_from_xyzin
from symmetric_qim_dvr import HARTREE_TO_CM


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    pes = PublishedPES(args.library)
    saddle, minimum, _, _ = saddle_modes(pes)
    definition = read_gic_definition_from_xyzin(DEFINITION)
    selected = [i for i, gic in enumerate(definition.gics)
                if "Str" in gic.name or "Bend" in gic.name]
    e0 = pes.evaluate(minimum)
    saddle_energy, h0 = pes.evaluate(saddle, hessian=True)
    b0 = b_matrix(definition, selected, saddle)
    mode_map = gf_from_cartesian_hessian_and_gic_b_matrix(
        h0, b0, MASSES,
        gic_labels=tuple(definition.gics[i].name for i in selected)).modes_internal
    # The TS is the shared symmetry reference for both wells. The stable SAM
    # modes and their parity are fixed there before acquiring the minimum jet.
    from matrix_smith.evaluation import evaluate_gic_values
    reference = evaluate_gic_values(
        definition, coordinates_angstrom=saddle)[selected]
    f2_normal = internal_jet(
        pes, definition, selected, saddle, mode_map, np.eye(15),
        reference, saddle_energy)[3]
    chart = SymmetryPairedHybridChart(
        definition, selected, saddle, mode_map, f2_normal,
        ("C", "H", "C", "H", "C", "H", "H", "O", "O"))
    partner = chart.partner(minimum)
    if abs(pes.evaluate(partner) - e0) * HARTREE_TO_CM > 1e-8:
        raise ValueError("the two minima are not exactly symmetry paired")
    if np.max(abs(chart.values(partner)
                  - chart.parity * chart.values(minimum))) > 1e-10:
        raise ValueError("the nonlinear LAM/SAM coordinates lost parity")
    minimum_coordinate = chart.values(minimum)
    metric = (chart.b(saddle) / np.repeat(MASSES, 3)) @ chart.b(saddle).T
    relative_cross_metric = metric[0, 1:] / np.sqrt(
        metric[0, 0] * np.diag(metric)[1:])
    if np.max(abs(relative_cross_metric)) > 1e-8:
        raise ValueError("LAM and SAM are not kinetically orthogonal at the TS")
    local, steps, samples = chart.local_field(
        pes, e0, center_geometry=minimum)

    def centered_jet(xyz):
        energy, coordinate, gradient, hessian = chart.jet(pes, xyz, e0)
        return energy, coordinate - minimum_coordinate, gradient, hessian

    def centered_values(xyz):
        return chart.values(xyz) - minimum_coordinate

    minimum_jet = centered_jet(minimum)
    records = json.loads((DATA / "relaxed_qim_1d.json").read_text())["records"]
    records = [record for record in records if record["q"] <= 0.9000001]
    saved_q = np.asarray([record["q"] for record in records])
    saved_xyz = np.asarray([record["xyz_angstrom"] for record in records])
    path = CubicSpline(saved_q, saved_xyz, axis=0)
    dense_q = np.linspace(0, 0.9, 37)
    training = [centered_jet(np.asarray(path(q)))
                for index, q in enumerate(dense_q) if index != 16]
    training.append(minimum_jet)
    holdout_q = (dense_q[:-1] + dense_q[1:]) / 2
    holdout = [(float(q), centered_jet(np.asarray(path(q))))
               for q in holdout_q]
    holdout.append((0.4, centered_jet(np.asarray(path(0.4)))))
    coordinates = np.asarray([jet[1] for jet in training])
    physical_steps = 0.02 / np.linalg.norm(chart.tangent(minimum), axis=0)
    scales = np.maximum(np.max(abs(coordinates), axis=0), physical_steps)
    active_transverse = tuple(int(1 + i) for i in np.argsort(scales[1:])[-6:])
    powers = powers_for_degree(10, active_transverse)
    for degree in range(11, 17):
        exponent = np.zeros(15, dtype=int)
        exponent[0] = degree
        powers = np.vstack((powers, exponent))
    offpath_training = []
    for q in dense_q[::2]:
        if abs(q - 0.4) < 1e-12:
            continue
        xyz = np.asarray(path(q))
        anchor = centered_values(xyz)
        anchor_energy = (pes.evaluate(xyz) - e0) * HARTREE_TO_CM
        tangent = chart.tangent(xyz)
        displacement_sets = [(mode,) for mode in range(1, 15)]
        displacement_sets += list(combinations(active_transverse, 2))
        displacement_sets += list(combinations(active_transverse[:4], 3))
        for modes in displacement_sets:
            for signs in product((-1, 1), repeat=len(modes)):
                delta = sum(sign * 0.015 * tangent[:, mode]
                            / np.linalg.norm(tangent[:, mode])
                            for mode, sign in zip(modes, signs, strict=True))
                shifted_xyz = xyz + delta.reshape(9, 3)
                shifted = centered_values(shifted_xyz)
                difference = ((pes.evaluate(shifted_xyz) - e0)
                              * HARTREE_TO_CM - anchor_energy)
                offpath_training.append((anchor, shifted, difference))
    coefficients, fit_norm = fit_coefficients(
        training, offpath_training, local, minimum_jet[2], powers,
        scales, physical_steps, ridge=1e-9, path_energy_weight=1.5)
    path_errors, offpath_errors = [], []
    for q, (energy, coordinate, gradient, hessian) in holdout:
        predicted = evaluate_field(coordinate, local, minimum_jet[2],
                                   powers, coefficients, scales)
        path_errors.append((float(predicted[0] - energy),
                            float(np.max(abs((predicted[1] - gradient)
                                             * physical_steps))),
                            float(np.max(abs((predicted[2] - hessian)
                                * physical_steps[:, None]
                                * physical_steps[None, :])))))
        xyz = np.asarray(path(q))
        tangent = chart.tangent(xyz)
        for mode in range(1, 15):
            unit = 0.01 / np.linalg.norm(tangent[:, mode])
            for displacement in (-2 * unit, -unit, unit, 2 * unit):
                shifted_xyz = xyz + (displacement * tangent[:, mode]).reshape(9, 3)
                shifted = centered_values(shifted_xyz)
                actual = ((pes.evaluate(shifted_xyz) - e0)
                          * HARTREE_TO_CM - energy)
                predicted_difference = (
                    evaluate_energy(shifted, local, minimum_jet[2],
                                    powers, coefficients, scales) - predicted[0])
                offpath_errors.append(float(predicted_difference - actual))
    f2 = local[0]
    def paired(coordinate):
        return joined_field(coordinate, minimum_coordinate, chart.parity,
                            local, minimum_jet[2], powers, coefficients, scales)

    # Validate the connected field independently at the TS and on mirrored
    # path midpoints. No SAM is removed in this validation or in the field.
    paired_path_errors = []
    parity_errors = []
    for _, (energy, coordinate, _, _) in holdout:
        y = coordinate + minimum_coordinate
        paired_path_errors.append(abs(paired(y)[0] - energy))
        reflected = chart.parity * y
        parity_errors.append(abs(paired(reflected)[0] - paired(y)[0]))
    seam_errors = []
    seam = chart.values(saddle)
    seam_targets = [seam]
    saddle_tangent = chart.tangent(saddle)
    for mode in range(1, 15):
        step = 0.01 / np.linalg.norm(saddle_tangent[:, mode])
        for sign in (-1, 1):
            shifted = seam.copy()
            shifted[mode] += sign * step
            seam_targets.append(shifted)
    for target in seam_targets:
        xyz = chart.realize(target, start_geometry=saddle)
        actual = (pes.evaluate(xyz) - e0) * HARTREE_TO_CM
        seam_errors.append(abs(paired(target)[0] - actual))
    # The reflected minimum is constructed from the same well fit.
    paired_minima_difference = abs(
        paired(chart.parity * minimum_coordinate)[0]
        - paired(minimum_coordinate)[0])
    normalized_couplings = (f2[0, 1:] * physical_steps[0]
                            * physical_steps[1:])
    np.savez_compressed(
        args.output.with_suffix(".npz"), f2=local[0], f3=local[1],
        f4=local[2], gradient0=minimum_jet[2], powers=powers,
        coefficients_cm=coefficients, scales=scales, bath=chart.bath,
        mode_map=mode_map, minimum_geometry_angstrom=minimum,
        saddle_geometry_angstrom=saddle,
        symmetry_matrix=chart.symmetry, parity=chart.parity,
        minimum_hybrid_coordinates=minimum_coordinate,
        seam_width_angstrom=0.05,
        minimum_transfer_distance_difference_angstrom=minimum_coordinate[0],
        lam_sam_quadratic_coefficients_cm=f2[0, 1:],
        local_difference_steps=steps)
    result = {
        "schema": "matrix.pdvci.malonaldehyde.hybrid_lam_sam.v1",
        "lam": "r(H7,O8)-r(H7,O9), exact primitive difference",
        "sam": "normal modes in the metric-orthogonal transfer complement at the TS",
        "wells_symmetry_paired": True,
        "well_connection": "C2 smooth compact blend of the right-well field and its exact symmetry image",
        "seam_half_width_angstrom": 0.05,
        "sam_modes_in_connected_field": 14,
        "coordinate_parities": chart.parity.astype(int).tolist(),
        "quadratic_lam_sam_terms_retained": int(np.count_nonzero(f2[0, 1:])),
        "maximum_relative_lam_sam_metric_at_ts": float(
            np.max(abs(relative_cross_metric))),
        "maximum_axial_degree": 16,
        "maximum_mixed_degree": 10,
        "largest_quadratic_coupling_at_002_angstrom_cm": float(
            np.max(abs(normalized_couplings))),
        "local_hessian_sample_count": samples,
        "path_training_points": len(training),
        "path_holdout_points": len(holdout),
        "offpath_training_points": len(offpath_training),
        "offpath_holdout_points": len(offpath_errors),
        "fit_weighted_residual_norm_cm": fit_norm,
        "max_path_energy_error_cm": max(abs(v[0]) for v in path_errors),
        "max_path_gradient_error_at_002_angstrom_cm": max(v[1] for v in path_errors),
        "max_path_hessian_error_at_002_angstrom_cm": max(v[2] for v in path_errors),
        "max_offpath_energy_difference_error_cm": max(abs(v) for v in offpath_errors),
        "rms_offpath_energy_difference_error_cm": float(np.sqrt(
            np.mean(np.square(offpath_errors)))),
        "maximum_connected_positive_path_error_cm": max(paired_path_errors),
        "maximum_connected_seam_energy_error_cm": max(seam_errors),
        "paired_minima_energy_difference_cm": paired_minima_difference,
        "maximum_connected_parity_error_cm": max(parity_errors),
        "splitting_computed": False,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
