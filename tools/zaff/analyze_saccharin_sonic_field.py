#!/usr/bin/env python3
"""Test a direct ZAFF-like fit in the frozen SONIC coordinate basis.

The SONIC vectors are used as a non-redundant Cartesian tangent basis.  The
QM residual is projected into that basis, optional normalized off-diagonal
terms are removed, and the resulting Cartesian Hessian is assembled together
with the electrostatic and resident vdW Hessians.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from matrix_gaussian.parsers import read_gaussian_log_cartesian_hessian, read_gaussian_log_geometry
from matrix_zaff.nonbonded import electrostatic_hessian_vector_product
from matrix_zaff.radial import exppe_from_minimum, mie_minimum_derivatives
from matrix_zaff.seed_runtime import BOHR_TO_ANGSTROM, _seed_nonbonded_pairs
from matrix_chem import atomic_mass, read_xyzin_geometry
from matrix_chem.topology.elements import atomic_number
from matrix_qm import cartesian_normal_modes_from_hessian


def _radial_hessian(xyz, model, topology_bonds):
    pairs = _seed_nonbonded_pairs(
        xyz, xyz / BOHR_TO_ANGSTROM, "direct_pair_list",
        float(model["nonbonded"]["short_range_cutoff_angstrom"]), None,
        native=False,
    )
    out = np.zeros((xyz.size, xyz.size))
    bonded = {tuple(sorted(pair)) for pair in topology_bonds}
    atoms = model["nonbonded_atoms"]
    for left, right in pairs:
        if tuple(sorted((int(left), int(right)))) in bonded:
            continue
        a, b = atoms[left], atoms[right]
        epsilon = np.sqrt(float(a["epsilon_hartree"]) * float(b["epsilon_hartree"]))
        rmin = float(a["rmin_half_angstrom"]) + float(b["rmin_half_angstrom"])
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
        out[sl, sl] += block; out[sr, sr] += block
        out[sl, sr] -= block; out[sr, sl] -= block
    return out


def _electrostatic_hessian(xyz, charges, atoms):
    numbers = tuple(int(atomic_number(atom) or 0) for atom in atoms)
    xyz_bohr = xyz / BOHR_TO_ANGSTROM
    out = np.zeros((xyz.size, xyz.size))
    for column in range(xyz.size):
        direction = np.zeros(xyz.size); direction[column] = 1.0
        out[:, column] = electrostatic_hessian_vector_product(
            xyz_bohr, charges, direction, (), atomic_numbers=numbers,
            electrostatic_model="gaussian_erf_all_pairs", backend="direct",
        )
    return 0.5 * (out + out.T) * BOHR_TO_ANGSTROM**2


def _sonic_matrix(directory, diagnostics):
    columns = []
    labels = []
    for item in diagnostics["coordinates"]:
        path = directory / item["vector"]
        rows = []
        for line in path.read_text().splitlines()[1:]:
            fields = line.split("\t")
            rows.append([float(fields[index]) for index in (11, 12, 13)])
        # plus-minus is the centered Cartesian tangent, up to a common scale.
        columns.append(np.asarray(rows, dtype=float).reshape(-1))
        labels.append(item["name"])
    return np.column_stack(columns), labels


def _frequency_set(hessian_angstrom, geometry):
    masses = np.asarray([atomic_mass(int(atomic_number(atom) or 0)) for atom in geometry.atoms], dtype=float)
    result = cartesian_normal_modes_from_hessian(
        hessian_angstrom * BOHR_TO_ANGSTROM**2,
        masses,
        np.asarray(geometry.coordinates_angstrom) / BOHR_TO_ANGSTROM,
        source="direct SONIC ZAFF test",
    )
    return (
        np.asarray(result.frequencies_cm, dtype=float),
        np.asarray(result.cartesian_directions, dtype=float),
        np.asarray(result.mass_weighted_modes, dtype=float),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mp2_log", type=Path)
    parser.add_argument("geometry", type=Path)
    parser.add_argument("sonic_directory", type=Path)
    parser.add_argument("seed", type=Path)
    parser.add_argument("cm5", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threshold", type=float, default=0.0)
    args = parser.parse_args()

    sonic_dir = args.sonic_directory
    diagnostics = json.loads((sonic_dir / "sonic_diagnostics.json").read_text())
    sonic_x, labels = _sonic_matrix(sonic_dir, diagnostics)
    read_xyzin_geometry(args.geometry)
    mp2_geometry = read_gaussian_log_geometry(args.mp2_log)
    xyz = np.asarray(mp2_geometry.coordinates_angstrom, dtype=float)
    hessian = np.asarray(read_gaussian_log_cartesian_hessian(args.mp2_log), dtype=float) * BOHR_TO_ANGSTROM**2
    seed = json.loads(args.seed.read_text())["metadata"]["diagonal_seed_model"]
    charges = np.asarray(json.loads(args.cm5.read_text())["raw_cm5_charges_e"], dtype=float)
    seed_payload = json.loads(args.seed.read_text())
    topology_bonds = tuple(tuple(int(v) for v in pair) for pair in seed_payload["coordinate_contract"]["topology_bonds"])
    electrostatic = _electrostatic_hessian(xyz, charges, mp2_geometry.atoms)
    vdw = _radial_hessian(xyz, seed, topology_bonds)
    residual = 0.5 * (hessian - electrostatic - vdw + (hessian - electrostatic - vdw).T)
    reference_frequencies, reference_modes, reference_mass_weighted = _frequency_set(hessian, mp2_geometry)
    q_vib, _ = np.linalg.qr(reference_mass_weighted.reshape(len(reference_mass_weighted), -1).T, mode="reduced")
    masses = np.asarray([atomic_mass(int(atomic_number(atom) or 0)) for atom in mp2_geometry.atoms], dtype=float)
    sqrt_mass = np.sqrt(np.repeat(masses, 3))
    projected_sonic_x = (q_vib @ (q_vib.T @ (sqrt_mass[:, None] * sonic_x))) / sqrt_mass[:, None]
    b_matrix = np.linalg.pinv(projected_sonic_x, rcond=float(diagnostics["b_pseudoinverse_rcond"]))
    sonic_hessian = 0.5 * (projected_sonic_x.T @ residual @ projected_sonic_x + (projected_sonic_x.T @ residual @ projected_sonic_x).T)
    baseline = electrostatic + vdw
    cases = {}
    diagonal = np.diag(np.diag(sonic_hessian))
    for case_name, field in (("diagonal", diagonal), ("full", sonic_hessian)):
        cart = baseline + b_matrix.T @ field @ b_matrix
        frequencies, modes, _ = _frequency_set(cart, mp2_geometry)
        order_ref = np.argsort(reference_frequencies)
        order = np.argsort(frequencies)
        delta = frequencies[order] - reference_frequencies[order_ref]
        mode_a = modes[order].reshape(len(order), -1)
        mode_b = reference_modes[order_ref].reshape(len(order_ref), -1)
        mode_a /= np.linalg.norm(mode_a, axis=1)[:, None]
        mode_b /= np.linalg.norm(mode_b, axis=1)[:, None]
        overlaps = np.abs(mode_a @ mode_b.T)
        cases[case_name] = {
            "frequency_rms_cm-1": float(np.sqrt(np.mean(delta**2))),
            "frequency_mae_cm-1": float(np.mean(np.abs(delta))),
            "frequency_max_abs_cm-1": float(np.max(np.abs(delta))),
            "mean_mode_overlap": float(np.mean(np.max(overlaps, axis=1))),
            "minimum_mode_overlap": float(np.min(np.max(overlaps, axis=1))),
            "frequencies_cm-1": frequencies.tolist(),
        }

    selected = []
    sparse = diagonal.copy()
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            denominator = abs(sonic_hessian[i, i] - sonic_hessian[j, j])
            normalized = (
                float("inf")
                if denominator <= 1.0e-14 and abs(sonic_hessian[i, j]) > 0.0
                else abs(sonic_hessian[i, j]) / max(denominator, 1.0e-30)
            )
            if normalized >= args.threshold:
                sparse[i, j] = sparse[j, i] = sonic_hessian[i, j]
                selected.append({"pair": [labels[i], labels[j]], "normalized_magnitude": float(normalized), "value": float(sonic_hessian[i, j])})

    cart = baseline + b_matrix.T @ sparse @ b_matrix
    frequencies, modes, _ = _frequency_set(cart, mp2_geometry)
    order_ref = np.argsort(reference_frequencies); order = np.argsort(frequencies)
    delta = frequencies[order] - reference_frequencies[order_ref]
    mode_a = modes[order].reshape(len(order), -1)
    mode_b = reference_modes[order_ref].reshape(len(order_ref), -1)
    mode_a /= np.linalg.norm(mode_a, axis=1)[:, None]
    mode_b /= np.linalg.norm(mode_b, axis=1)[:, None]
    overlaps = np.abs(mode_a @ mode_b.T)
    cases["thresholded"] = {
        "threshold": args.threshold,
        "coupling_count": len(selected),
        "frequency_rms_cm-1": float(np.sqrt(np.mean(delta**2))),
        "frequency_mae_cm-1": float(np.mean(np.abs(delta))),
        "frequency_max_abs_cm-1": float(np.max(np.abs(delta))),
        "mean_mode_overlap": float(np.mean(np.max(overlaps, axis=1))),
        "minimum_mode_overlap": float(np.min(np.max(overlaps, axis=1))),
        "frequencies_cm-1": frequencies.tolist(),
    }
    payload = {
        "schema": "matrix.zaff.saccharin_sonic_direct_fit.v1",
        "sonic_contract": str(sonic_dir / "sonic_diagnostics.json"),
        "sonic_coordinate_count": len(labels),
        "sonic_rank": int(np.linalg.matrix_rank(sonic_x, tol=1.0e-10)),
        "baseline": {"electrostatics": "PBE0/def2-TZVP CM5", "van_der_Waals": "resident ZAFF Exp-PE seed"},
        "threshold": args.threshold,
        "cases": cases,
        "selected_offdiagonal_terms": selected,
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "rank": payload["sonic_rank"], "cases": {k: {x: v for x, v in d.items() if x != "frequencies_cm-1"} for k, d in cases.items()}}, indent=2))


if __name__ == "__main__":
    main()
