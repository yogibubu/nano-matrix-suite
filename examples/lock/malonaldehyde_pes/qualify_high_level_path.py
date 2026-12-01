"""Qualify a published-PES confined path for ORACLE/LOCK without fitting.

The source directory is the existing nano-MATRIX malonaldehyde
``results/high_level_reference`` directory. This diagnostic reads its relaxed
one-sided path, derives the saddle symmetry with ORACLE, and checks the full
PI action and Cartesian metric. It does not copy or alter source calculations.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from matrix_chem import infer_confined_path_reflection
from matrix_chem.geometry import MolecularGeometry
from matrix_chem.isotopes_table import get_default_isotope
from matrix_chem.symmetry import analyze_molecular_symmetry
from matrix_chem.topology.elements import atomic_number
from matrix_dvr.lam_metric import (
    HARTREE_TO_MHZ, ROTATIONAL_FACTOR_MHZ_AMU_ANGSTROM2,
    lam_rotation_surface_from_cartesian_grid,
)


MHZ_PER_CM = 29979.2458


def qualify(source_dir: Path, *, pilot_levels: bool = False, subdivisions: int = 1) -> dict:
    source = source_dir / "relaxed_qim_1d.json"
    payload = json.loads(source.read_text())
    records = payload["records"]
    q_positive = np.asarray([row["q"] for row in records], dtype=float)
    energy_positive = np.asarray([row["energy_hartree"] for row in records], dtype=float)
    xyz_positive = np.asarray([row["xyz_angstrom"] for row in records], dtype=float)
    source_positive_points = len(q_positive)
    if (len(q_positive) < 3 or abs(q_positive[0]) > 1e-12
            or not np.allclose(np.diff(q_positive), np.diff(q_positive)[0], rtol=0, atol=1e-10)):
        raise ValueError("high-level path must be uniform and start at the saddle")
    saddle_rows = [line.split() for line in (source_dir / "transfer_ts.xyz").read_text().splitlines()[2:]]
    atoms = tuple(row[0] for row in saddle_rows)
    saddle = np.asarray([[float(value) for value in row[1:4]] for row in saddle_rows])
    if saddle.shape != xyz_positive.shape[1:] or not np.allclose(saddle, xyz_positive[0], atol=1e-9):
        raise ValueError("relaxed path and saddle XYZ have inconsistent atom order or geometry")
    if type(subdivisions) is not int or subdivisions < 1:
        raise ValueError("subdivisions must be a positive integer")
    if subdivisions > 1:
        from scipy.interpolate import CubicSpline, PchipInterpolator

        finer = np.linspace(q_positive[0], q_positive[-1],
                            (len(q_positive) - 1) * subdivisions + 1)
        xyz_positive = CubicSpline(q_positive, xyz_positive, axis=0)(finer)
        energy_positive = PchipInterpolator(q_positive, energy_positive)(finer)
        q_positive = finer
    isotopes = [get_default_isotope(atomic_number(atom)) for atom in atoms]
    masses = np.asarray([isotope.mass for isotope in isotopes])
    labels = tuple(f"{atom}:{isotope.A}" for atom, isotope in zip(atoms, isotopes, strict=True))
    symmetry = analyze_molecular_symmetry(
        MolecularGeometry(atoms, saddle), distance_tolerance=1e-5,
        inertia_tolerance=1e-5, max_rotation_order=6,
    )
    tangent = xyz_positive[1] - saddle
    norm = float(np.sum(masses[:, None] * tangent**2))
    partners = []
    for operation in symmetry.operations:
        permutation = np.asarray(operation.permutation) - 1
        rotation = np.asarray(operation.rotation)
        transformed = xyz_positive[:, permutation] @ rotation.T
        projected_parity = float(np.sum(masses[:, None] * tangent * (transformed[1] - saddle)) / norm)
        if projected_parity < -0.5 and np.max(np.abs(transformed[0] - saddle)) < 1e-7:
            partners.append((operation.label, transformed))
    if not partners:
        raise ValueError("ORACLE finds no saddle operation reversing the confined path")
    partner_disagreement = max(float(np.max(np.abs(value - partners[0][1]))) for _, value in partners)
    if partner_disagreement > 2e-4:
        raise ValueError("path-reversing operations produce distinct negative paths; a multidimensional grid is required")
    xyz = np.concatenate((partners[0][1][1:][::-1], xyz_positive))
    q = np.concatenate((-q_positive[1:][::-1], q_positive))
    energy = np.concatenate((energy_positive[1:][::-1], energy_positive))
    contract, action = infer_confined_path_reflection(atoms, labels, xyz, masses, coordinates=q)
    surface = lam_rotation_surface_from_cartesian_grid(
        (q,), (energy - energy.min()) * HARTREE_TO_MHZ, masses, xyz,
        periodic=(False,), atoms=atoms, nuclear_labels=labels,
        permutation_inversion_contract="auto",
    )
    # Coefficients remain in the input reference frame after body-frame
    # transport; compare them with the untransported ORACLE cocycle.
    scalar_error = action.validate_scalar_field(surface.potential_MHz)
    kinetic_errors = {"F_MHz": 0.0, "R_MHz": 0.0, "rho": 0.0,
                      "geometric_potential_MHz": 0.0}
    for g, targets in enumerate(action.targets):
        rotations = action.compensating_rotations[g]
        parity = np.where(targets == np.arange(len(q)), 1.0, -1.0)
        expected_R = np.einsum("qai,qab,qbj->qij", rotations, surface.R_MHz, rotations)
        expected_rho = parity[:, None] * np.einsum(
            "qai,qa->qi", rotations, surface.rho[:, :, 0],
        )
        kinetic_errors["R_MHz"] = max(kinetic_errors["R_MHz"], float(np.max(np.abs(surface.R_MHz[targets] - expected_R))))
        kinetic_errors["rho"] = max(kinetic_errors["rho"], float(np.max(np.abs(surface.rho[targets, :, 0] - expected_rho))))
        kinetic_errors["F_MHz"] = max(kinetic_errors["F_MHz"], float(np.max(np.abs(surface.F_MHz[targets] - surface.F_MHz))))
        kinetic_errors["geometric_potential_MHz"] = max(
            kinetic_errors["geometric_potential_MHz"],
            float(np.max(np.abs(surface.geometric_potential_MHz[targets] - surface.geometric_potential_MHz))),
        )
    scales = {
        "F_MHz": float(np.max(np.abs(surface.F_MHz))),
        "R_MHz": float(np.max(np.abs(surface.R_MHz))),
        "rho": float(np.max(np.abs(surface.rho))),
        "geometric_potential_MHz": float(np.max(np.abs(surface.geometric_potential_MHz))),
    }
    relative_errors = {name: error / max(scales[name], 1e-12)
                       for name, error in kinetic_errors.items()}
    if max(relative_errors.values()) > 1e-4:
        raise ValueError(f"high-level path kinetic tensors violate PI covariance: {relative_errors}")
    result = {
        "source": str(source), "source_citation": payload["source"],
        "source_method": payload["method"],
        "source_positive_points": source_positive_points,
        "interpolation_subdivisions": subdivisions,
        "positive_points": len(q_positive),
        "complete_points": len(q), "saddle_point_group": symmetry.point_group,
        "partner_operations": [name for name, _ in partners],
        "partner_max_disagreement_angstrom": partner_disagreement,
        "pi_order": contract.order, "pi_max_rmsd_angstrom": action.maximum_rmsd_angstrom,
        "potential_max_error_MHz": scalar_error,
        "kinetic_covariance_max_absolute_errors": kinetic_errors,
        "kinetic_covariance_max_relative_errors": relative_errors,
        "surface_potential_scope": "electronic PES only; transverse bath and dipole absent",
    }
    if pilot_levels:
        from matrix_rovib.lam_rotation import LAMRotationSurface, solve_lam_basis, solve_lam_rotation

        spectrum = solve_lam_rotation(surface, j_values=(0, 1, 2), lam_state_count=8)
        n = len(q)
        constant_mass_surface = LAMRotationSurface(
            coordinates=(q,), potential_MHz=surface.potential_MHz,
            F_MHz=np.full((n, 1, 1), ROTATIONAL_FACTOR_MHZ_AMU_ANGSTROM2),
            rho=np.zeros((n, 3, 1)),
            R_MHz=np.broadcast_to(np.eye(3), (n, 3, 3)).copy(),
            periodic=(False,),
        )
        constant_mass_basis = solve_lam_basis(constant_mass_surface, state_count=2)
        reference_path = source_dir / "relaxed_qim_1d_dvr.json"
        reference = json.loads(reference_path.read_text())
        reference_rows = [row for row in reference["calculations"]
                          if row["qmax"] == q_positive[-1]]
        reference_finest = max(reference_rows, key=lambda row: row["grid_interior_points"])
        result["pilot_levels"] = {
            "scope": f"{n}-point electronic one-coordinate diagnostic; no transverse bath or dipole",
            "induced_path_metric_ground_splitting_cm": float(
                (spectrum.basis.energies_MHz[1] - spectrum.basis.energies_MHz[0]) / MHZ_PER_CM),
            "constant_mass_control_ground_splitting_cm": float(
                (constant_mass_basis.energies_MHz[1] - constant_mass_basis.energies_MHz[0]) / MHZ_PER_CM),
            "independent_constant_mass_control_ground_splitting_cm": reference_finest["splitting_cm"],
            "independent_control_grid_interior_points": reference_finest["grid_interior_points"],
            "basis_energies_MHz": spectrum.basis.energies_MHz.tolist(),
            "j_block_low_energies_MHz": {
                str(J): block.energies_MHz[:min(8, len(block.energies_MHz))].tolist()
                for J, block in spectrum.blocks.items()
            },
            "hermiticity_error_MHz": spectrum.hermiticity_error_MHz,
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--pilot-levels", action="store_true")
    parser.add_argument("--subdivisions", type=int, default=1)
    args = parser.parse_args()
    result = qualify(args.source_dir, pilot_levels=args.pilot_levels,
                     subdivisions=args.subdivisions)
    rendered = json.dumps(result, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
