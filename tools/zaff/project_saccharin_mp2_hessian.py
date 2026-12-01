#!/usr/bin/env python3
"""Project the saccharin MP2 Hessian onto the frozen ZAFF primitive pool."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from matrix_gaussian.parsers import read_gaussian_log_cartesian_hessian, read_gaussian_log_geometry
from matrix_zaff.nonbonded import electrostatic_hessian_vector_product
from matrix_zaff.radial import exppe_from_minimum, mie_minimum_derivatives
from matrix_zaff.seed_runtime import BOHR_TO_ANGSTROM, _seed_nonbonded_pairs
from matrix_chem import read_xyzin_geometry
from matrix_chem.topology.elements import atomic_number


def bond_row(xyz, left, right):
    row = np.zeros_like(xyz)
    delta = xyz[left - 1] - xyz[right - 1]
    unit = delta / np.linalg.norm(delta)
    row[left - 1] = unit
    row[right - 1] = -unit
    return row.reshape(-1)


def angle_value(xyz, left, center, right):
    u = xyz[left - 1] - xyz[center - 1]
    v = xyz[right - 1] - xyz[center - 1]
    return float(np.arccos(np.clip(np.dot(u, v) / np.linalg.norm(u) / np.linalg.norm(v), -1.0, 1.0)))


def angle_row(xyz, left, center, right):
    step = 1.0e-6
    row = np.zeros(xyz.size)
    flat = xyz.reshape(-1)
    for column in range(flat.size):
        plus = flat.copy(); minus = flat.copy()
        plus[column] += step; minus[column] -= step
        row[column] = (
            angle_value(plus.reshape(xyz.shape), left, center, right)
            - angle_value(minus.reshape(xyz.shape), left, center, right)
        ) / (2.0 * step)
    return row


def soop_row(xyz, center, moving, plane):
    """Derivative of the signed distance of ``moving`` from the reference plane.

    The plane normal depends on all three plane atoms.  Retaining only the
    moving-atom component breaks translational and rotational invariance and
    artificially raises the primitive Jacobian rank.
    """
    def value(coordinates):
        center_xyz = coordinates[center - 1]
        first = coordinates[plane[0] - 1] - center_xyz
        second = coordinates[plane[1] - 1] - center_xyz
        normal = np.cross(first, second)
        normal /= np.linalg.norm(normal)
        return float(np.dot(coordinates[moving - 1] - center_xyz, normal))

    step = 1.0e-6
    flat = np.asarray(xyz, dtype=float).reshape(-1)
    row = np.zeros_like(flat)
    for column in range(flat.size):
        plus = flat.copy(); minus = flat.copy()
        plus[column] += step; minus[column] -= step
        row[column] = (value(plus.reshape(xyz.shape)) - value(minus.reshape(xyz.shape))) / (2.0 * step)
    return row


def radial_hessian_angstrom(xyz, model, topology_bonds):
    parameters = model["nonbonded_atoms"]
    pairs = _seed_nonbonded_pairs(
        xyz,
        xyz / BOHR_TO_ANGSTROM,
        "direct_pair_list",
        float(model["nonbonded"]["short_range_cutoff_angstrom"]),
        None,
        native=False,
    )
    matrix = np.zeros((xyz.size, xyz.size))
    bonded = {tuple(sorted(pair)) for pair in topology_bonds}
    for left, right in pairs:
        if tuple(sorted((int(left), int(right)))) in bonded:
            continue
        pleft, pright = parameters[left], parameters[right]
        epsilon = np.sqrt(float(pleft["epsilon_hartree"]) * float(pright["epsilon_hartree"]))
        rmin = float(pleft["rmin_half_angstrom"]) + float(pright["rmin_half_angstrom"])
        radial = exppe_from_minimum(mie_minimum_derivatives(epsilon, rmin, 12.0, 6.0)).derivatives(
            float(np.linalg.norm(xyz[left] - xyz[right]))
        )
        delta = xyz[left] - xyz[right]
        distance = float(np.linalg.norm(delta))
        unit = delta / distance
        first = radial.first
        second = radial.second
        block = (second - first / distance) * np.outer(unit, unit) + (first / distance) * np.eye(3)
        sl = slice(3 * left, 3 * left + 3); sr = slice(3 * right, 3 * right + 3)
        matrix[sl, sl] += block; matrix[sr, sr] += block
        matrix[sl, sr] -= block; matrix[sr, sl] -= block
    # The radial derivatives above are in hartree/angstrom^2 because the
    # Exp-PE distance is evaluated in angstrom.  Keep the baseline in the
    # same unit as the converted MP2 Cartesian Hessian.
    return matrix


def full_electrostatic_hessian(xyz, charges, atoms):
    numbers = tuple(int(atomic_number(atom) or 0) for atom in atoms)
    xyz_bohr = xyz / BOHR_TO_ANGSTROM
    matrix = np.zeros((xyz.size, xyz.size))
    for column in range(xyz.size):
        direction = np.zeros(xyz.size); direction[column] = 1.0
        matrix[:, column] = electrostatic_hessian_vector_product(
            xyz_bohr, charges, direction, (), atomic_numbers=numbers,
            electrostatic_model="gaussian_erf_all_pairs", backend="direct",
        )
    # electrostatic_hessian_vector_product returns hartree/bohr^2; the
    # projected fit below is carried out in hartree/angstrom^2.
    return 0.5 * (matrix + matrix.T) * BOHR_TO_ANGSTROM**2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mp2_log", type=Path)
    parser.add_argument("geometry", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("seed", type=Path)
    parser.add_argument("cm5", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--coupling-threshold",
        type=float,
        default=float("inf"),
        help="retain primitive couplings with |Kij/(Kii-Kjj)| >= threshold; default is diagonal only",
    )
    args = parser.parse_args()

    read_xyzin_geometry(args.geometry)
    mp2_geometry = read_gaussian_log_geometry(args.mp2_log)
    manifest = json.loads(args.manifest.read_text())
    seed = json.loads(args.seed.read_text())["metadata"]["diagonal_seed_model"]
    cm5 = json.loads(args.cm5.read_text())["raw_cm5_charges_e"]
    xyz = np.asarray(mp2_geometry.coordinates_angstrom, dtype=float)
    hessian_bohr = np.asarray(read_gaussian_log_cartesian_hessian(args.mp2_log), dtype=float)
    hessian_angstrom = hessian_bohr * BOHR_TO_ANGSTROM**2
    topology_bonds = tuple(tuple(int(v) - 1 for v in pair) for pair in manifest["coordinates"]["R"])

    rows = []; labels = []
    for pair in manifest["coordinates"]["R"]:
        rows.append(bond_row(xyz, *pair)); labels.append(f"R({pair[0]},{pair[1]})")
    for triple in manifest["coordinates"]["A"]:
        rows.append(angle_row(xyz, *triple)); labels.append(f"A({triple[0]},{triple[1]},{triple[2]})")
    for record in manifest["coordinates"]["SOOP"]:
        rows.append(soop_row(xyz, record["center"], record["moving"], record["plane"][1:])); labels.append(
            f"SOOP({record['center']};{record['moving']}|{record['plane'][1]},{record['plane'][2]})"
        )
    b_matrix = np.asarray(rows)
    electrostatic = full_electrostatic_hessian(xyz, np.asarray(cm5, dtype=float), mp2_geometry.atoms)
    vdw = radial_hessian_angstrom(xyz, seed, topology_bonds)
    residual = hessian_angstrom - electrostatic - vdw

    # Transform the Cartesian residual into the redundant primitive basis.
    # The sparse ZAFF field is obtained by thresholding this matrix; it is
    # not refitted by a frequency-driven greedy procedure.
    # The complete SOOP Jacobian contains very small but physical singular
    # values for the out-of-plane sector; retain them at the 1e-12 level.
    primitive_hessian = np.linalg.pinv(b_matrix.T, rcond=1.0e-12) @ residual @ np.linalg.pinv(b_matrix, rcond=1.0e-12)
    primitive_hessian = 0.5 * (primitive_hessian + primitive_hessian.T)
    coupling_relative_threshold = float(args.coupling_threshold)
    coupling_absolute_threshold = 0.0
    sparse_primitive_hessian = np.diag(np.diag(primitive_hessian))
    selected = []
    for left in range(len(rows)):
        for right in range(left + 1, len(rows)):
            denominator = abs(primitive_hessian[left, left] - primitive_hessian[right, right])
            normalized = (
                float("inf")
                if denominator <= 1.0e-14 and abs(primitive_hessian[left, right]) > 0.0
                else abs(primitive_hessian[left, right]) / max(denominator, 1.0e-30)
            )
            if (
                coupling_relative_threshold != float("inf")
                and abs(primitive_hessian[left, right]) >= coupling_absolute_threshold
                and normalized >= coupling_relative_threshold
            ):
                sparse_primitive_hessian[left, right] = sparse_primitive_hessian[right, left] = primitive_hessian[left, right]
                selected.append({
                    "primitive_pair": [labels[left], labels[right]],
                    "value": float(primitive_hessian[left, right]),
                    "normalized_magnitude": float(normalized),
                })
    full_reconstructed = b_matrix.T @ sparse_primitive_hessian @ b_matrix
    fit_residual = residual - b_matrix.T @ np.diag(np.diag(primitive_hessian)) @ b_matrix
    full_residual = residual - full_reconstructed
    payload = {
        "schema": "matrix.zaff.saccharin_mp2_primitive_fit.v1",
        "geometry": str(args.geometry),
        "hessian": str(args.mp2_log),
        "primitive_manifest": str(args.manifest),
        "baseline": {"electrostatics": "PBE0/def2-TZVP CM5", "van_der_Waals": "resident ZAFF Exp-PE seed"},
        "units": {"cartesian_hessian": "hartree/angstrom^2", "primitive_stretch": "angstrom", "primitive_angle": "radian", "primitive_soop": "angstrom"},
        "primitive_labels": labels,
        "primitive_count": len(labels),
        "b_matrix_shape": list(b_matrix.shape),
        "b_matrix_rank": int(np.linalg.matrix_rank(b_matrix, tol=1.0e-12)),
        "diagonal_force_constants": np.diag(primitive_hessian).tolist(),
        "diagnostics": {
            "qm_hessian_frobenius": float(np.linalg.norm(hessian_angstrom)),
            "electrostatic_hessian_frobenius": float(np.linalg.norm(electrostatic)),
            "vdw_hessian_frobenius": float(np.linalg.norm(vdw)),
            "diagonal_reconstruction_rms": float(np.sqrt(np.mean(fit_residual**2))),
            "diagonal_reconstruction_max": float(np.max(np.abs(fit_residual))),
            "coupling_relative_threshold": coupling_relative_threshold,
            "coupling_absolute_threshold": coupling_absolute_threshold,
            "coupling_count": len(selected),
            "coupled_reconstruction_rms": float(np.sqrt(np.mean(full_residual**2))),
            "coupled_reconstruction_max": float(np.max(np.abs(full_residual))),
        },
        "selected_off_diagonal_terms": selected,
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
