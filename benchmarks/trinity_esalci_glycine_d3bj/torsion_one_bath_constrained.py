"""Constrained second-order-chart torsion plus one transverse oscillator.

The bath displacement has a quadratic Cartesian correction obtained from
SMITH's analytic dihedral B-prime. It preserves the dihedral to second order
and makes the sampled constrained Lagrangian Hessian the correct local
quadratic potential. The other 22 modes are projected onto local harmonic
ground states; their off-diagonal couplings are omitted.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import null_space

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from matrix_smith import build_gic_b_matrix
from matrix_trinity.torsional_bath import (
    constrained_bath_frame, constraint_preserving_second_derivative,
    solve_torsion_one_bath,
)
from matrix_trinity.torsional_dvr import AMU_TO_ELECTRON_MASS, solve_periodic_torsion_dvr
from matrix_zaff.bmatrix_derivative import build_sparse_gic_b_matrix_derivative

from benchmarks.trinity_esalci_formic_d3bj.compare import align_eckart
from benchmarks.trinity_esalci_glycine_d3bj.compare import MASSES, ROOT
from benchmarks.trinity_esalci_glycine_d3bj.torsion_geometry_diagnostic import _torsion_definition


def _mirror_operator(xyz: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    reflection = np.diag((1.0, 1.0, -1.0))
    permutation = np.array((0, 1, 2, 3, 4, 6, 5, 7, 9, 8))
    mirrored = (xyz @ reflection)[permutation]
    centered = mirrored - np.average(mirrored, axis=0, weights=MASSES)
    target = reference - np.average(reference, axis=0, weights=MASSES)
    left, _, right = np.linalg.svd((centered * MASSES[:, None]).T @ target)
    rotation = left @ np.diag((1.0, 1.0, np.linalg.det(left @ right))) @ right
    basis = np.eye(30).reshape(30, 10, 3)
    transform = ((basis @ reflection)[:, permutation] @ rotation).reshape(30, 30).T
    dipole_transform = rotation.T @ reflection
    return transform, dipole_transform


def _scan_arrays(data_root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    points = data_root / ("points" if (data_root / "points").exists()
                          else "torsion_relaxed")
    hessians = data_root / ("hessians" if (data_root / "hessians").exists()
                            else "torsion_bath_curvatures")
    xyz = np.empty((64, 10, 3))
    gradient = np.empty((64, 30))
    hessian = np.empty((64, 30, 30))
    dipole = np.empty((64, 3))
    dipole_jacobian = np.empty((64, 3, 30))
    for index in range(33):
        name = (f"point_{index // 2:02d}.json" if index % 2 == 0
                else f"point_{index:02d}_n64.json")
        point = json.loads((points / name).read_text())
        xyz[index] = point["xyz_bohr"]
        dipole[index] = point["dipole_au"]
        with np.load(hessians / f"point_{index:02d}.npz") as saved:
            gradient[index] = saved["gradient"]
            hessian[index] = saved["hessian"]
            dipole_jacobian[index] = saved["dipole_jacobian"]
        if 0 < index < 32:
            transform, dipole_transform = _mirror_operator(xyz[index], xyz[0])
            opposite = 64 - index
            mirrored = (xyz[index] * (1.0, 1.0, -1.0))[[0, 1, 2, 3, 4, 6, 5, 7, 9, 8]]
            xyz[opposite] = (align_eckart(mirrored, xyz[0], MASSES)
                             + np.average(xyz[0], axis=0, weights=MASSES))
            gradient[opposite] = transform @ gradient[index]
            hessian[opposite] = transform @ hessian[index] @ transform.T
            dipole[opposite] = dipole_transform @ dipole[index]
            dipole_jacobian[opposite] = (dipole_transform @ dipole_jacobian[index]
                                         @ transform.T)
    return xyz, gradient, hessian, dipole, dipole_jacobian


def _rigid_free_metric(xyz: np.ndarray, tangent_weighted: np.ndarray,
                       transverse_weighted: np.ndarray) -> np.ndarray:
    centered = xyz - np.average(xyz, axis=0, weights=MASSES)
    roots = np.sqrt(MASSES)[:, None]
    rigid = np.column_stack(
        [(roots * np.tile(axis, (10, 1))).ravel() for axis in np.eye(3)]
        + [(roots * np.cross(axis, centered)).ravel() for axis in np.eye(3)]
    )
    rigid_basis, _ = np.linalg.qr(rigid)
    jacobian = np.column_stack((tangent_weighted, transverse_weighted))
    projected = jacobian - rigid_basis @ (rigid_basis.T @ jacobian)
    return projected.T @ projected


def run(*, data_root: Path = ROOT, output: Path | None = None,
        mode: int = 2, occupations: tuple[int, ...] = (4, 6)) -> dict:
    data_root = Path(data_root)
    xyz, gradient, hessian, dipole, dipole_jacobian = _scan_arrays(data_root)
    scan = json.loads((data_root / "torsion_dvr_relaxed.json").read_text())
    potential_path = np.asarray(scan["potential_cm"], dtype=float)
    wave_numbers = np.fft.fftfreq(64, d=1 / 64)
    xyz_prime = np.fft.ifft(
        (1j * wave_numbers)[:, None, None] * np.fft.fft(xyz, axis=0), axis=0,
    ).real
    mass_root = np.repeat(np.sqrt(MASSES), 3)
    frames = []
    constraint_gradients = []
    constraint_hessians = []
    lagrangian_hessians = []
    residuals = []
    for index in range(64):
        definition = _torsion_definition(xyz[index] * BOHR_TO_ANGSTROM)
        b = np.asarray(build_gic_b_matrix(
            definition, coordinates_angstrom=xyz[index] * BOHR_TO_ANGSTROM,
        ).rows).reshape(-1) * BOHR_TO_ANGSTROM
        derivative = build_sparse_gic_b_matrix_derivative(
            definition, coordinates_angstrom=xyz[index] * BOHR_TO_ANGSTROM,
        )
        if derivative.numerical_fallback_primitives:
            raise ValueError("the torsional second-order chart requires analytic B-prime")
        bprime = derivative.to_dense()[0] * BOHR_TO_ANGSTROM**2
        multiplier = gradient[index] @ b / (b @ b)
        residuals.append(float(np.linalg.norm(gradient[index] - multiplier * b)))
        constraint_gradients.append(b)
        constraint_hessians.append(bprime)
        lagrangian_hessians.append(hessian[index] - multiplier * bprime)
        frames.append(constrained_bath_frame(xyz[index], MASSES, b))
    reference_cartesian = frames[0].basis / mass_root[:, None]
    reference_stiffness = reference_cartesian.T @ lagrangian_hessians[0] @ reference_cartesian
    reference_eigenvalues, reference_modes = np.linalg.eigh(reference_stiffness)
    if not 0 <= mode < len(reference_eigenvalues):
        raise ValueError("selected constrained-bath mode is outside the reference spectrum")
    reference_channel = frames[0].basis @ reference_modes[:, mode]
    channel = np.empty((64, 30))
    second = np.empty((64, 30))
    effective_stiffness = np.empty(64)
    effective_potential = np.empty(64)
    effective_dipole_prime = np.empty((64, 3))
    remaining_zpe = np.empty(64)
    full_zpe_values = np.empty(64)
    projection_norms = np.empty(64)
    zpe_reduction_difference = np.empty(64)
    for index in range(64):
        frame = frames[index]
        coefficients = frame.basis.T @ reference_channel
        projection_norms[index] = np.linalg.norm(coefficients)
        if projection_norms[index] < 0.2:
            raise ValueError(f"reference constrained channel loses identity at {index}")
        coefficients /= projection_norms[index]
        rotated = frame.basis @ np.column_stack((coefficients,
                                                null_space(coefficients[None, :])))
        channel[index] = rotated[:, 0]
        cartesian = rotated / mass_root[:, None]
        stiffness = cartesian.T @ lagrangian_hessians[index] @ cartesian
        remaining = stiffness[1:, 1:]
        remaining_eigenvalues = np.linalg.eigvalsh(remaining)
        if remaining_eigenvalues[0] <= 0:
            raise ValueError(f"constrained residual bath unstable at {index}")
        effective_stiffness[index] = stiffness[0, 0]
        effective_dipole_prime[index] = dipole_jacobian[index] @ cartesian[:, 0]
        remaining_zpe[index] = (0.5 * np.sqrt(remaining_eigenvalues).sum()
                                * HESSIAN_EIGENVALUE_TO_CM)
        full_zpe = (0.5 * np.sqrt(np.linalg.eigvalsh(stiffness)).sum()
                    * HESSIAN_EIGENVALUE_TO_CM)
        full_zpe_values[index] = full_zpe
        reduced_zpe = (remaining_zpe[index]
                       + 0.5 * np.sqrt(effective_stiffness[index])
                       * HESSIAN_EIGENVALUE_TO_CM)
        zpe_reduction_difference[index] = reduced_zpe - full_zpe
        b = constraint_gradients[index]
        bprime = constraint_hessians[index]
        u = cartesian[:, 0]
        second[index] = constraint_preserving_second_derivative(MASSES, b, bprime, u)
        if abs(b @ u) > 1e-10 or abs(b @ second[index] + u @ bprime @ u) > 1e-10:
            raise ValueError("quadratic chart does not preserve the dihedral")
        effective_potential[index] = potential_path[index]
    if np.any(effective_stiffness <= 0):
        raise ValueError("selected constrained channel has nonpositive stiffness")
    effective_potential += remaining_zpe - remaining_zpe[0]
    channel_prime = np.fft.ifft(
        (1j * wave_numbers)[:, None] * np.fft.fft(channel, axis=0), axis=0,
    ).real
    second_prime = np.fft.ifft(
        (1j * wave_numbers)[:, None] * np.fft.fft(second, axis=0), axis=0,
    ).real
    omega = float(np.sqrt(effective_stiffness[0]) * HESSIAN_EIGENVALUE_TO_CM)
    quadrature = 16
    nodes = np.polynomial.hermite.hermgauss(quadrature)[0]
    q_grid = nodes / np.sqrt(AMU_TO_ELECTRON_MASS * omega / CM_PER_HARTREE)
    potential = np.empty((64, quadrature))
    metric = np.empty((64, quadrature, 2, 2))
    sampled_dipole = np.empty((64, quadrature, 3))
    for index in range(64):
        for q_index, q in enumerate(q_grid):
            displaced = (xyz[index].ravel() + channel[index] / mass_root * q
                         + 0.5 * second[index] * q**2).reshape(10, 3)
            tangent = (xyz_prime[index].ravel() * mass_root + channel_prime[index] * q
                       + 0.5 * second_prime[index] * mass_root * q**2)
            transverse = channel[index] + second[index] * mass_root * q
            metric[index, q_index] = _rigid_free_metric(displaced, tangent, transverse)
            potential[index, q_index] = (effective_potential[index]
                                         + 0.5 * effective_stiffness[index]
                                         * q**2 * CM_PER_HARTREE)
            sampled_dipole[index, q_index] = (dipole[index]
                                               + effective_dipole_prime[index] * q)
    one_dimensional = solve_periodic_torsion_dvr(
        effective_potential
        + 0.5 * (np.sqrt(effective_stiffness) - np.sqrt(effective_stiffness[0]))
        * HESSIAN_EIGENVALUE_TO_CM,
        np.asarray(scan["inertia_amu_bohr2"]), dipole_au=dipole,
    )
    results = {}
    for occupied in occupations:
        for grid_count in (32, 64):
            stride = 64 // grid_count
            solved = solve_torsion_one_bath(
                potential[::stride], metric[::stride], oscillator_frequency_cm=omega,
                quadrature_count=quadrature, occupation_count=occupied,
                dipole_au=sampled_dipole[::stride],
            )
            results[f"{grid_count}x{occupied}"] = {
                "first_gap_cm": float(solved.energies_cm[1] - solved.energies_cm[0]),
                "first_ir_km_mol": float(solved.ir_intensities_km_mol[1]),
                "first_eight_energies_relative_cm": (solved.energies_cm
                                                      - solved.energies_cm[0]).tolist(),
                "overlap_condition": solved.overlap_condition,
            }
    report = {
        "schema": "trinity.glycine_torsion_one_bath_constrained.v1",
        "method": "B3LYP-D3BJ/6-31G*", "backend": "G16.C02 on ORACLE",
        "reference_mode_index_zero_based": mode,
        "selected_reference_frequency_cm": float(
            np.sqrt(reference_eigenvalues[mode]) * HESSIAN_EIGENVALUE_TO_CM),
        "minimum_projection_norm": float(min(projection_norms)),
        "maximum_gradient_constraint_residual_hartree_per_bohr": float(max(residuals)),
        "maximum_reduced_zpe_error_cm": float(max(abs(zpe_reduction_difference))),
        "maximum_reflected_full_zpe_error_cm": float(max(
            abs(full_zpe_values[1:32] - full_zpe_values[-1:32:-1]))),
        "one_dimensional_projected": {
            "first_gap_cm": float(one_dimensional.energies_cm[1]
                                  - one_dimensional.energies_cm[0]),
            "first_ir_km_mol": float(one_dimensional.ir_intensities_km_mol[1]),
        },
        "two_coordinate": results,
        "model_limit": ("one torsion plus one constrained transverse harmonic coordinate; "
                        "the other 22 bath coordinates contribute local harmonic ZPE, "
                        "but their off-diagonal potential and kinetic couplings are omitted"),
    }
    if output is not None:
        Path(output).write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mode", type=int, default=2)
    options = parser.parse_args()
    print(json.dumps(run(data_root=options.data_root, output=options.output,
                         mode=options.mode), indent=2))
