"""Run the restartable ORACLE--SMITH--LINK Qim path for formic-acid dimer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from matrix_chem import cartesian_operation_matrix, read_molecular_symmetry
from matrix_chem.topology.elements import atomic_symbol
from matrix_gaussian.fchk import BOHR_TO_ANGSTROM, lower_to_symmetric, read_gaussian_fchk
from matrix_link import (
    GaussianPointCalculator,
    QMScanBackend,
    mass_orthogonal_basis,
    optimize_constrained_qim,
    write_constrained_qim_result,
)
from matrix_smith import build_tunneling_coordinate_contract


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--symmetry", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--q", type=float, nargs="+", required=True)
    parser.add_argument("--gdv", default="gdv")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--max-iterations", type=int, default=120)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    fchk = read_gaussian_fchk(args.reference)
    symmetry = read_molecular_symmetry(args.symmetry)
    atoms = tuple(atomic_symbol(int(number)) for number in fchk.atomic_numbers)
    coordinates = np.asarray(fchk.cartesian_coordinates_bohr, dtype=float) * BOHR_TO_ANGSTROM
    actions = {
        operation.label: cartesian_operation_matrix(
            operation.rotation,
            tuple(int(atom) - 1 for atom in operation.permutation),
            natoms=len(atoms),
        )
        for operation in symmetry.operations
    }
    contract_grid = tuple(sorted(set(args.q)))
    if len(contract_grid) < 3:
        extent = max((abs(value) for value in contract_grid), default=0.0) or 1.0
        contract_grid = (-extent, 0.0, extent)
    contract = build_tunneling_coordinate_contract(
        lower_to_symmetric(fchk.cartesian_hessian_lower),
        fchk.masses_amu,
        contract_grid,
        periodic=False,
        reference_coordinates_angstrom=coordinates,
        imaginary_frequency_cm1=float(np.min(fchk.harmonic_frequencies_cm)),
        oracle_point_group=symmetry.point_group,
        oracle_symmetry_actions=actions,
    )
    backend = QMScanBackend(
        name="gdv",
        method="B3LYP",
        basis="def2TZVP",
        route="EmpiricalDispersion=GD3BJ",
        executable=args.gdv,
        processors=args.workers,
        memory_gb=64,
        timeout=1800,
        gaussian_accuracy_tier="final",
    )
    calculator = GaussianPointCalculator(backend, atoms, args.output / "electronic_points")
    transverse_basis = mass_orthogonal_basis(
        np.asarray(contract.cartesian_direction),
        contract.cartesian_masses,
        reference_coordinates_angstrom=coordinates,
    )
    hessian = lower_to_symmetric(fchk.cartesian_hessian_lower)
    transverse_curvatures = (
        np.einsum("ia,ab,ib->i", transverse_basis, hessian, transverse_basis)
        * 1.8897261246257702**2
    )
    transverse_scales = np.clip(
        0.05 / np.sqrt(np.maximum(np.abs(transverse_curvatures), 1.0e-8)),
        0.02,
        0.5,
    )
    result = optimize_constrained_qim(
        calculator,
        coordinates,
        contract,
        args.q,
        max_iterations=args.max_iterations,
        gradient_tolerance=2.0e-5,
        trust_radius=0.25,
        checkpoint_path=args.output / "qim_checkpoint.json",
        symmetry_actions=actions,
        transverse_coordinate_scales=transverse_scales,
    )
    result_path = write_constrained_qim_result(args.output / "qim_path_result.json", result)
    summary = {
        "schema": "matrix.lock.formic_acid_dimer_qim_summary.v1",
        "result": str(result_path),
        "point_group": contract.oracle_point_group,
        "mode_characters": dict(contract.symmetry_characters),
        "electronic_calls": calculator.electronic_calls,
        "cache_hits": calculator.cache_hits,
        "all_converged": result.all_converged,
        "points": [
            {
                "q_im_sqrt_amu_angstrom": point.q_im,
                "energy_hartree": point.energy_hartree,
                "orthogonal_gradient_norm": point.orthogonal_gradient_norm,
                "iterations": point.iterations,
                "function_evaluations": point.function_evaluations,
            }
            for point in result.points
        ],
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
