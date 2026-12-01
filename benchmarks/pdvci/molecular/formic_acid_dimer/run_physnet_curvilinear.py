"""Relax the FAD tunnelling path and curvatures on one PhysNet PES."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from matrix_chem import cartesian_operation_matrix, read_molecular_symmetry
from matrix_gaussian.fchk import BOHR_TO_ANGSTROM, lower_to_symmetric, read_gaussian_fchk
from matrix_link import (
    ASEPotentialSession,
    mass_orthogonal_basis,
    optimize_constrained_qim,
    optimize_curvilinear_tunneling_path,
    write_curvilinear_optimization_result,
)
from matrix_smith import TunnelingCoordinateContract


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--coordinate-contract", type=Path, required=True)
    parser.add_argument("--symmetry-xyzin", type=Path, required=True)
    parser.add_argument("--physnet-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed-q", type=float, nargs="+", default=(0.0, 0.25, 0.5))
    parser.add_argument("--maximum-images", type=int, default=16)
    parser.add_argument("--hessian-step-bohr", type=float, default=2.0e-3)
    parser.add_argument("--gradient-tolerance", type=float, default=2.0e-4)
    parser.add_argument("--maximum-turn-angle-degrees", type=float, default=35.0)
    args = parser.parse_args()

    import tensorflow.compat.v1 as tensorflow_v1

    tensorflow_v1.disable_v2_behavior()
    sys.modules["tensorflow"] = tensorflow_v1
    sys.path.insert(0, str(args.physnet_source.resolve()))
    from ase import Atoms
    from NNCalculator.NNCalculator import NNCalculator

    reference = read_gaussian_fchk(args.reference)
    symbols = tuple(
        {1: "H", 6: "C", 8: "O"}[int(value)]
        for value in reference.atomic_numbers
    )
    coordinates = (
        np.asarray(reference.cartesian_coordinates_bohr, dtype=float)
        * BOHR_TO_ANGSTROM
    )
    contract = TunnelingCoordinateContract.from_dict(
        json.loads(args.coordinate_contract.read_text(encoding="utf-8"))
    )
    symmetry = read_molecular_symmetry(args.symmetry_xyzin)
    actions = {
        operation.label: cartesian_operation_matrix(
            operation.rotation,
            tuple(int(atom) - 1 for atom in operation.permutation),
            natoms=len(symbols),
        )
        for operation in symmetry.operations
    }
    reversing_labels = [
        label
        for label, character in contract.symmetry_characters
        if character == -1 and label in actions
    ]
    if not reversing_labels:
        raise RuntimeError("ORACLE supplied no operation that reverses the path")
    atoms = Atoms(symbols=symbols, positions=coordinates)
    calculator = NNCalculator(
        checkpoint=str(args.physnet_source / "tl_models" / "tl_866_fad_ccsdt"),
        atoms=atoms,
        charge=0,
        F=128,
        K=64,
        num_blocks=5,
        num_residual_atomic=2,
        num_residual_interaction=3,
        num_residual_output=1,
        sr_cut=10.0,
        use_electrostatic=True,
        use_dispersion=True,
        s6=1.0000,
        s8=2.3550,
        a1=0.5238,
        a2=3.5016,
    )
    session = ASEPotentialSession(atoms, calculator)

    preconditioner = lower_to_symmetric(reference.cartesian_hessian_lower)
    transverse_basis = mass_orthogonal_basis(
        np.asarray(contract.cartesian_direction),
        contract.cartesian_masses,
        reference_coordinates_angstrom=coordinates,
    )
    transverse_curvatures = (
        np.einsum(
            "ia,ab,ib->i", transverse_basis, preconditioner, transverse_basis,
        )
        * 1.8897261246257702**2
    )
    transverse_scales = np.clip(
        0.05 / np.sqrt(np.maximum(np.abs(transverse_curvatures), 1.0e-8)),
        0.02,
        0.50,
    )
    seed_q = tuple(sorted(set(float(value) for value in args.seed_q)))
    if seed_q[0] != 0.0 or len(seed_q) < 3 or any(value < 0.0 for value in seed_q):
        raise ValueError("seed-q must contain zero and two positive values")
    seed_result = optimize_constrained_qim(
        session,
        coordinates,
        contract,
        seed_q,
        max_iterations=160,
        gradient_tolerance=args.gradient_tolerance,
        trust_radius=0.25,
        checkpoint_path=args.output / "physnet_qim_checkpoint.json",
        transverse_coordinate_scales=transverse_scales,
    )
    if not seed_result.all_converged:
        raise RuntimeError("the PhysNet Qim seed did not converge")
    result = optimize_curvilinear_tunneling_path(
        session,
        contract,
        seed_result.points,
        reversing_action=actions[reversing_labels[0]],
        preconditioner_hessian_hartree_per_bohr2=preconditioner,
        maximum_images=args.maximum_images,
        maximum_turn_angle_degrees=args.maximum_turn_angle_degrees,
        gradient_tolerance=args.gradient_tolerance,
        outer_wall_hartree=0.012,
        checkpoint_path=args.output / "physnet_curvilinear_checkpoint.json",
        label="s_physnet",
    )
    if not result.reached_outer_wall:
        raise RuntimeError("the PhysNet path did not reach its declared outer wall")
    args.output.mkdir(parents=True, exist_ok=True)
    result_path = write_curvilinear_optimization_result(
        args.output / "physnet_curvilinear_path_result.json", result,
    )

    path = result.path
    indices = tuple(range(path.center_index, len(path.coordinates)))
    hessians = []
    gradients = []
    energies = []
    for index in indices:
        geometry = path.geometries_angstrom[index]
        evaluated = session.evaluate(geometry)
        hessians.append(
            session.numerical_hessian(
                geometry, step_bohr=args.hessian_step_bohr,
            )
        )
        gradients.append(evaluated.gradient_hartree_per_bohr)
        energies.append(evaluated.energy_hartree)
        print("hessian", index, path.coordinates[index], flush=True)
    archive = args.output / "physnet_positive_branch_hessians.npz"
    np.savez_compressed(
        archive,
        indices=np.asarray(indices, dtype=int),
        coordinates=np.asarray([path.coordinates[index] for index in indices]),
        geometries_angstrom=np.asarray(path.geometries_angstrom)[list(indices)],
        hessians_hartree_per_bohr2=np.asarray(hessians),
        gradients_hartree_per_bohr=np.asarray(gradients),
        energies_hartree=np.asarray(energies),
    )
    summary = {
        "schema": "matrix.lock.formic_acid_dimer_physnet_curvilinear.v1",
        "path": str(result_path),
        "hessians": str(archive),
        "reversing_operation": reversing_labels[0],
        "path_images": len(path.coordinates),
        "electronic_calls": session.electronic_calls,
        "cache_hits": session.cache_hits,
        "maximum_transverse_gradient_hartree_per_bohr": float(
            np.max(np.linalg.norm(np.asarray(gradients), axis=1))
        ),
        "hessian_step_bohr": args.hessian_step_bohr,
        "gradient_tolerance_hartree_per_sqrt_amu_bohr": (
            args.gradient_tolerance
        ),
        "maximum_turn_angle_degrees": args.maximum_turn_angle_degrees,
        "electronic_model": "transfer-learned PhysNet CCSD(T)/aug-cc-pVTZ",
    }
    (args.output / "physnet_curvilinear_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
