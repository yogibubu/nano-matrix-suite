"""Continue the FAD path curvilinearly and converge its LOCK splitting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from matrix_chem import cartesian_operation_matrix, read_molecular_symmetry
from matrix_chem.topology.elements import atomic_symbol
from matrix_gaussian.fchk import lower_to_symmetric, read_gaussian_fchk
from matrix_link import (
    ConstrainedQimPoint,
    GaussianPointCalculator,
    QMScanBackend,
    optimize_curvilinear_tunneling_path,
    write_curvilinear_optimization_result,
)
from matrix_rovib import converge_curvilinear_tunneling_splitting
from matrix_smith import TunnelingCoordinateContract


def _point(payload: dict[str, object]) -> ConstrainedQimPoint:
    return ConstrainedQimPoint(
        q_im=float(payload["q_im"]),
        coordinates_angstrom=np.asarray(payload["coordinates_angstrom"], dtype=float),
        energy_hartree=float(payload["energy_hartree"]),
        orthogonal_gradient_norm=float(payload["orthogonal_gradient_norm"]),
        iterations=int(payload["iterations"]),
        converged=bool(payload["converged"]),
        orthogonal_coordinates=np.asarray(payload["orthogonal_coordinates"], dtype=float),
        function_evaluations=int(payload.get("function_evaluations", 0)),
        optimizer_message=str(payload.get("optimizer_message", "seed image")),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--symmetry", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gdv", default="gdv")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--maximum-images", type=int, default=20)
    parser.add_argument("--outer-wall-hartree", type=float, default=0.012)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    seed_payload = json.loads(args.seed.read_text(encoding="utf-8"))
    contract = TunnelingCoordinateContract.from_dict(seed_payload["coordinate_contract"])
    seed_points = tuple(_point(row) for row in seed_payload["points"] if float(row["q_im"]) >= 0.0)
    fchk = read_gaussian_fchk(args.reference)
    atoms = tuple(atomic_symbol(int(number)) for number in fchk.atomic_numbers)
    symmetry = read_molecular_symmetry(args.symmetry)
    actions = {
        operation.label: cartesian_operation_matrix(
            operation.rotation,
            tuple(int(atom) - 1 for atom in operation.permutation),
            natoms=len(atoms),
        )
        for operation in symmetry.operations
    }
    reversing_labels = [
        label for label, character in contract.symmetry_characters if character == -1 and label in actions
    ]
    if not reversing_labels:
        raise RuntimeError("ORACLE supplied no Cartesian operation that reverses this path")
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
    result = optimize_curvilinear_tunneling_path(
        calculator,
        contract,
        seed_points,
        reversing_action=actions[reversing_labels[0]],
        preconditioner_hessian_hartree_per_bohr2=lower_to_symmetric(
            fchk.cartesian_hessian_lower
        ),
        maximum_images=args.maximum_images,
        outer_wall_hartree=args.outer_wall_hartree,
        checkpoint_path=args.output / "curvilinear_checkpoint.json",
    )
    result_path = write_curvilinear_optimization_result(
        args.output / "curvilinear_path_result.json", result
    )
    summary: dict[str, object] = {
        "schema": "matrix.lock.formic_acid_dimer_curvilinear.v1",
        "result": str(result_path),
        "reversing_operation": reversing_labels[0],
        "reached_outer_wall": result.reached_outer_wall,
        "electronic_calls": result.electronic_calls,
        "cache_hits": result.cache_hits,
        "source_images": len(result.path.coordinates),
        "path_range_sqrt_amu_angstrom": [
            result.path.coordinates[0],
            result.path.coordinates[-1],
        ],
        "metric_range": [
            min(result.path.kinetic_metric),
            max(result.path.kinetic_metric),
        ],
    }
    if result.reached_outer_wall:
        convergence = converge_curvilinear_tunneling_splitting(
            result.path,
            grid_sizes=(81, 121, 181, 241, 321, 481, 641, 801, 1001),
            tolerance_MHz=0.01,
            outer_wall_hartree=0.012,
        )
        summary["lock"] = {
            "grid_sizes": convergence.grid_sizes,
            "splittings_MHz": convergence.splittings_MHz,
            "ground_energies_MHz": convergence.ground_energies_MHz,
            "boundary_probabilities": convergence.boundary_probabilities,
            "converged": convergence.converged,
            "tolerance_MHz": convergence.tolerance_MHz,
        }
    (args.output / "curvilinear_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
