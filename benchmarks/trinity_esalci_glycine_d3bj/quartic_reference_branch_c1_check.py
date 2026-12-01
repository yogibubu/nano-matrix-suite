"""Reproduce the glycine C1-limit reference for single-mode F4 stencils."""

from __future__ import annotations

import json

import numpy as np

from matrix_chem import BOHR_TO_ANGSTROM, MolecularGeometry, analyze_molecular_symmetry
from matrix_gaussian import read_gaussian_fchk
from matrix_gaussian.fchk import lower_to_symmetric
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from matrix_smith import build_gic_b_matrix, curvilinear_hessian
from matrix_trinity.keymaker_esalci_gvpt2 import _eckart_projected_cartesian_modes
from matrix_trinity.symmetry_stencil import SymmetryStencilEvaluator
from matrix_zaff.bmatrix_derivative import build_sparse_gic_b_matrix_derivative

from benchmarks.trinity_esalci_glycine_d3bj.compare import (
    ATOMS, MASSES, ROOT, glycine_definition,
)
from benchmarks.trinity_esalci_glycine_d3bj.torsion_bath_anharmonic import _cached_array


def check() -> dict:
    record = json.loads((ROOT / "quartic_reference_branch_c1.json").read_text())
    reference = read_gaussian_fchk(ROOT / "reference/reference.fchk")
    xyz0 = np.asarray(reference.cartesian_coordinates_bohr).reshape(10, 3)
    frozen = glycine_definition(xyz0 * BOHR_TO_ANGSTROM)
    with np.load(ROOT / "quartic_reference_branch_c1_points.npz") as points:
        modes = np.asarray(points["mode_one_based"])
        steps = np.asarray(points["step_dimensionless"])
        signs = np.asarray(points["sign"])
        xyz = np.asarray(points["xyz_angstrom"])
        gradients = np.asarray(points["gradient_offset_corrected_hartree_per_bohr"])
        hessians = np.asarray(points["hessian_hartree_per_bohr2"])
        modal = np.asarray(points["modal_transform_s_per_dimensionless_q"])
    if (modal.shape != (24, 24) or xyz.shape != (15, 10, 3)
            or gradients.shape != (15, 30) or hessians.shape != (15, 30, 30)):
        raise ValueError("invalid saved glycine C1-limit point dimensions")
    centered = xyz0 - np.average(xyz0, axis=0, weights=MASSES)
    constraints = np.zeros((6, 30))
    for atom, mass in enumerate(MASSES):
        constraints[:3, 3 * atom:3 * atom + 3] = mass * np.eye(3)
        for axis in range(3):
            constraints[3 + axis, 3 * atom:3 * atom + 3] = (
                mass * np.cross(np.eye(3)[axis], centered[atom])
            )
    rhs = np.vstack((np.eye(24), np.zeros((6, 24))))
    matrices: dict[tuple[int, float, int], np.ndarray] = {}
    for mode, step, sign, coordinates, gradient, hessian in zip(
        modes, steps, signs, xyz, gradients, hessians, strict=True,
    ):
        b = (np.asarray(build_gic_b_matrix(
            frozen, coordinates_angstrom=coordinates,
        ).rows) * BOHR_TO_ANGSTROM)
        bprime = (build_sparse_gic_b_matrix_derivative(
            frozen, coordinates_angstrom=coordinates,
        ).to_dense() * BOHR_TO_ANGSTROM**2)
        tangent = np.linalg.solve(np.vstack((b, constraints)), rhs)
        curvature = -np.einsum(
            "ai,ijk->ajk", tangent,
            np.einsum("iab,aj,bk->ijk", bprime, tangent, tangent, optimize=True),
            optimize=True,
        )
        transformed = curvilinear_hessian(
            hessian, tangent, gradient, second_back_transform=curvature,
        )
        matrices[(int(mode), float(step), int(sign))] = (
            CM_PER_HARTREE * modal.T @ transformed @ modal
        )
    centre = matrices[(0, 0.0, 0)]

    def limit(mode: int, values: tuple[float, ...]) -> np.ndarray:
        averages = np.stack([
            (matrices[(mode, h, -1)] + matrices[(mode, h, 1)]) / 2
            for h in values
        ])
        vandermonde = np.array([
            [h ** (2 * power) for power in range(len(values))] for h in values
        ])
        return np.linalg.solve(vandermonde, averages.reshape(len(values), -1))[0].reshape(24, 24)

    c1 = limit(15, (0.08, 0.16, 0.24))
    delta = c1 - centre
    expected = np.asarray(record["h0_c1_minus_cs_modal_cm"])
    if not np.allclose(delta, expected, atol=1e-6):
        raise ValueError("saved C1-limit Hessian disagrees with electronic points")
    independent = max(
        float(np.max(abs(limit(mode, (0.08, 0.16)) - c1))) for mode in (1, 2)
    )
    if independent > 0.06:
        raise ValueError("independent out-of-plane C1 limits disagree")

    symmetry = analyze_molecular_symmetry(
        MolecularGeometry(atoms=ATOMS, coordinates_angstrom=xyz0 * BOHR_TO_ANGSTROM),
        distance_tolerance=1e-8, inertia_tolerance=1e-8, max_rotation_order=6,
    )
    action = SymmetryStencilEvaluator(
        lambda _: None, xyz0 * BOHR_TO_ANGSTROM, MASSES, symmetry.operations,
    ).operations[0][2]
    cartesian_frequencies, cartesian_modes = _eckart_projected_cartesian_modes(
        lower_to_symmetric(reference.cartesian_hessian_lower), xyz0, MASSES, 3,
    )
    odd = [index + 1 for index in range(24) if (
        cartesian_modes[:, index] * np.repeat(MASSES, 3)
    ) @ action @ cartesian_modes[:, index] < -0.99]
    if odd != record["symmetry_breaking_modes_one_based"]:
        raise ValueError("saved symmetry-breaking mode list differs from the molecular action")
    n = modal.shape[0]
    if n != 24:
        raise ValueError("glycine vibrational dimension changed")
    gamma = np.sqrt(cartesian_frequencies * CM_PER_HARTREE) / HESSIAN_EIGENVALUE_TO_CM
    cartesian_displacements = cartesian_modes / gamma
    cartesian_matrices = {
        (int(mode), float(step), int(sign)):
        CM_PER_HARTREE * cartesian_displacements.T @ hessian @ cartesian_displacements
        for mode, step, sign, hessian in zip(modes, steps, signs, hessians, strict=True)
    }
    cartesian_centre = cartesian_matrices[(0, 0.0, 0)]
    def cartesian_limit(mode: int, values: tuple[float, ...]) -> np.ndarray:
        averages = np.stack([
            (cartesian_matrices[(mode, h, -1)] + cartesian_matrices[(mode, h, 1)]) / 2
            for h in values
        ])
        vandermonde = np.array([
            [h ** (2 * power) for power in range(len(values))] for h in values
        ])
        return np.linalg.solve(vandermonde, averages.reshape(len(values), -1))[0].reshape(n, n)
    cartesian_c1 = cartesian_limit(15, (0.08, 0.16, 0.24))
    cartesian_delta = cartesian_c1 - cartesian_centre
    cartesian_independent = max(float(np.max(abs(
        cartesian_limit(mode, (0.08, 0.16)) - cartesian_c1
    ))) for mode in (1, 2))
    if cartesian_independent > 0.06:
        raise ValueError("independent Cartesian C1 limits disagree")

    def reciprocity_for_chart(chart: str, reference_shift: np.ndarray) -> list[dict]:
        f4 = np.zeros((n, n, n, n))
        for k in range(n):
            with np.load(ROOT / f"mode_contributions/{chart}/mode_{k:04d}.npz") as part:
                f4[:, :, k, k] = _cached_array(part, "f4")
        corrected = f4.copy()
        for k in odd:
            corrected[:, :, k - 1, k - 1] -= 2 * reference_shift / record["step_dimensionless"]**2
        result = []
        for mode in odd:
            k = mode - 1
            others = np.arange(n)
            before = float(np.sum(np.abs(f4[k, k, others, others]
                                         - f4[others, others, k, k])) / 8)
            after = float(np.sum(np.abs(corrected[k, k, others, others]
                                        - corrected[others, others, k, k])) / 8)
            if after >= before / 10:
                raise ValueError(f"{chart} mode {mode} fails quartic reciprocity improvement")
            result.append({"mode_ascending": mode, "before_cm": before,
                           "after_cm": after, "after_over_before": after / before})
        return result
    reciprocity = reciprocity_for_chart("esalci", delta)
    cartesian_reciprocity = reciprocity_for_chart("esalcc", cartesian_delta)
    composite = json.loads((ROOT / "literature_harmonic_transfer.json").read_text())
    bath = json.loads((ROOT / "torsion_bath_anharmonic.json").read_text())
    comparison = json.loads((ROOT / "comparison_c1_corrected.json").read_text())
    band = composite["bands"][9]
    if band["literature_mode"] != 10 or band["parent_mode_one_based"] != 15:
        raise ValueError("literature mode 10 does not map to ascending mode 15")
    bath_index = band["constrained_mode_one_based"]
    sorted_index = bath["hybrid_sorted_to_bath_mode_one_based"].index(bath_index) + 1
    block = next(b for b in bath["hybrid_pt2d_blocks"]
                 if sorted_index in b["indices"])
    row = block["indices"].index(sorted_index)
    column = int(np.argmax(np.abs(block["eigenvectors"][row])))
    eigenvalue = block["eigenvalues_cm"][column]
    if abs(eigenvalue - band["hybrid_fundamental_cm"]) > 1e-8:
        raise ValueError("mode 10 polyad root and composite fundamental differ")
    partners = []
    for state_index in block["indices"]:
        state = bath["hybrid_pt2d_states"][state_index]
        occupied = [i + 1 for i, occupation in enumerate(state) if occupation]
        partners.append({"state_index": state_index,
                         "sorted_mode_occupations": occupied})
    def real(value):
        return float(value["real"] if isinstance(value, dict) else value)
    return {
        "c1_limit_mode15_shift_cm": float(delta[14, 14]),
        "independent_max_disagreement_cm": independent,
        "quartic_reciprocity_by_mode": reciprocity,
        "cartesian_c1_limit_mode15_shift_cm": float(cartesian_delta[14, 14]),
        "cartesian_independent_max_disagreement_cm": cartesian_independent,
        "cartesian_quartic_reciprocity_by_mode": cartesian_reciprocity,
        "literature_mode10": {
            "parent_mode_ascending": 15,
            "composite_fundamental_cm": eigenvalue,
            "observed_band_cm": band["experimental_cm"],
            "one_quantum_weight": float(block["eigenvectors"][row][column]**2),
            "polyad_eigenvalues_cm": block["eigenvalues_cm"],
            "polyad_basis": partners,
            "b3lyp_harmonic_ir_km_mol": real(comparison["esalci"]["harmonic_ir_km_mol"][14]),
            "b3lyp_pt2d_ir_km_mol": real(comparison["esalci"]["fundamental_ir_km_mol"][14]),
            "composite_ir_status": "not calculated",
        },
    }


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
