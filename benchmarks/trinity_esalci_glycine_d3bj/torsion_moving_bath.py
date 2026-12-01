"""Cache-only moving-bath and mixed-metric audit of glycine-I torsion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_gaussian import read_gaussian_fchk
from matrix_gaussian.fchk import lower_to_symmetric
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from matrix_smith import build_gic_b_matrix
from matrix_trinity.keymaker_esalci_gvpt2 import _eckart_projected_cartesian_modes
from matrix_trinity.torsional_bath import (
    constrained_bath_frame, path_orthogonal_bath_frame,
    torsional_bath_metric, transport_bath_frame,
)
from matrix_trinity.torsional_dvr import solve_periodic_torsion_dvr
from matrix_zaff.bmatrix_derivative import build_sparse_gic_b_matrix_derivative

from benchmarks.trinity_esalci_formic_d3bj.compare import align_eckart
from benchmarks.trinity_esalci_glycine_d3bj.compare import MASSES, ROOT
from benchmarks.trinity_esalci_glycine_d3bj.torsion_dvr import _projected_tangent
from benchmarks.trinity_esalci_glycine_d3bj.torsion_geometry_diagnostic import _torsion_definition


def run(*, data_root: Path = ROOT, output: Path | None = None) -> dict:
    """Audit stored 33-point constrained bath without electronic calculations."""
    data_root = Path(data_root)
    reference_path = (data_root / "reference.fchk" if (data_root / "reference.fchk").exists()
                      else data_root / "reference/reference.fchk")
    points = data_root / ("points" if (data_root / "points").exists()
                          else "torsion_relaxed")
    hessians = data_root / ("hessians" if (data_root / "hessians").exists()
                            else "torsion_bath_curvatures")
    reference = read_gaussian_fchk(reference_path)
    xyz0 = np.asarray(reference.cartesian_coordinates_bohr).reshape(10, 3)
    harmonic, _ = _eckart_projected_cartesian_modes(
        lower_to_symmetric(reference.cartesian_hessian_lower), xyz0, MASSES, 3)
    xyz = np.empty((64, 10, 3))
    reflection = np.array((1.0, 1.0, -1.0))
    center = np.average(xyz0, axis=0, weights=MASSES)
    for index in range(33):
        name = (f"point_{index // 2:02d}.json" if index % 2 == 0
                else f"point_{index:02d}_n64.json")
        xyz[index] = json.loads((points / name).read_text())["xyz_bohr"]
        if 0 < index < 32:
            mirror = xyz[index] * reflection
            mirror[[5, 6]] = mirror[[6, 5]]
            mirror[[8, 9]] = mirror[[9, 8]]
            xyz[-index] = align_eckart(mirror, xyz0, MASSES) + center
    wave_numbers = np.fft.fftfreq(64, d=1 / 64)
    path_tangent = np.fft.ifft(
        (1j * wave_numbers)[:, None, None] * np.fft.fft(xyz, axis=0), axis=0,
    ).real
    previous = None
    entries = []
    metric_consistency = []
    for index in range(33):
        with np.load(hessians / f"point_{index:02d}.npz") as saved:
            hessian = np.asarray(saved["hessian"])
            gradient = np.asarray(saved["gradient"])
        definition = _torsion_definition(xyz[index] * BOHR_TO_ANGSTROM)
        b = np.asarray(build_gic_b_matrix(
            definition, coordinates_angstrom=xyz[index] * BOHR_TO_ANGSTROM,
        ).rows).reshape(-1) * BOHR_TO_ANGSTROM
        bprime = build_sparse_gic_b_matrix_derivative(
            definition, coordinates_angstrom=xyz[index] * BOHR_TO_ANGSTROM,
        )
        if bprime.numerical_fallback_primitives:
            raise ValueError("torsion B-prime must be analytic")
        multiplier = gradient @ b / (b @ b)
        lagrangian_hessian = hessian - multiplier * bprime.to_dense()[0] * BOHR_TO_ANGSTROM**2
        frame = constrained_bath_frame(xyz[index], MASSES, b)
        if previous is not None:
            frame = transport_bath_frame(previous, frame)
            overlap = np.linalg.svd(frame.basis.T @ previous.basis, compute_uv=False)
            minimum_overlap = float(min(overlap))
        else:
            minimum_overlap = 1.0
        previous = frame
        # The saved scan runs opposite to the sign of the SMITH dihedral.
        weighted_tangent = -_projected_tangent(xyz[index], path_tangent[index])
        tangent = weighted_tangent / np.repeat(np.sqrt(MASSES), 3)
        metric = torsional_bath_metric(frame, tangent, MASSES, b)
        expected_normal = 1.0 / np.dot(b / np.repeat(np.sqrt(MASSES), 3),
                                       b / np.repeat(np.sqrt(MASSES), 3))
        metric_consistency.append(abs(metric.normal_inertia_amu_bohr2
                                      - expected_normal))
        bath_cartesian = frame.basis / np.repeat(np.sqrt(MASSES), 3)[:, None]
        stiffness = bath_cartesian.T @ lagrangian_hessian @ bath_cartesian
        eigval, eigvec = np.linalg.eigh(stiffness)
        if eigval[0] <= 0:
            raise ValueError(f"unstable transverse bath at point {index}")
        bath_force = bath_cartesian.T @ gradient
        residual_relaxation = (-0.5 * bath_force
                               @ np.linalg.solve(stiffness, bath_force)
                               * CM_PER_HARTREE)
        mixed_local = eigvec.T @ metric.mixed_amu_sqrt_bohr
        orthogonal = path_orthogonal_bath_frame(xyz[index], MASSES, tangent)
        ortho_cartesian = orthogonal.basis / np.repeat(np.sqrt(MASSES), 3)[:, None]
        ortho_stiffness = ortho_cartesian.T @ hessian @ ortho_cartesian
        ortho_gradient = ortho_cartesian.T @ gradient
        ortho_eigenvalues = np.linalg.eigvalsh(ortho_stiffness)
        if ortho_eigenvalues[0] <= 0:
            raise ValueError(f"path-orthogonal bath unstable at point {index}")
        linear_relaxation = (-0.5 * ortho_gradient
                             @ np.linalg.solve(ortho_stiffness, ortho_gradient)
                             * CM_PER_HARTREE)
        entries.append({
            "angle_degrees": 360.0 * index / 64,
            "path_inertia_amu_bohr2": metric.path_inertia_amu_bohr2,
            "normal_inertia_amu_bohr2": metric.normal_inertia_amu_bohr2,
            "mixed_metric_fraction": float(np.dot(metric.mixed_amu_sqrt_bohr,
                                                  metric.mixed_amu_sqrt_bohr)
                                           / metric.path_inertia_amu_bohr2),
            "g_contravariant_phi_phi_inverse_amu_bohr2": float(metric.contravariant[0, 0]),
            "smallest_adjacent_subspace_overlap": minimum_overlap,
            "transverse_frequencies_cm": (np.sqrt(eigval) * HESSIAN_EIGENVALUE_TO_CM).tolist(),
            "transverse_zpe_cm": float(0.5 * np.sqrt(eigval).sum()
                                        * HESSIAN_EIGENVALUE_TO_CM),
            "residual_relaxation_cm": float(residual_relaxation),
            "mixed_local_channels_amu_sqrt_bohr": mixed_local.tolist(),
            "path_orthogonal_min_frequency_cm": float(
                np.sqrt(ortho_eigenvalues[0]) * HESSIAN_EIGENVALUE_TO_CM),
            "path_orthogonal_linear_relaxation_cm": float(linear_relaxation),
        })
    scan = json.loads((data_root / "torsion_dvr_relaxed.json").read_text())
    zpe = np.zeros(64)
    residual = np.zeros(64)
    for index, entry in enumerate(entries):
        zpe[index] = entry["transverse_zpe_cm"] - entries[0]["transverse_zpe_cm"]
        residual[index] = entry["residual_relaxation_cm"]
        if 0 < index < 32:
            zpe[-index] = zpe[index]
            residual[-index] = residual[index]
    potential = np.asarray(scan["potential_cm"], dtype=float) + zpe
    inertia = np.asarray(scan["inertia_amu_bohr2"], dtype=float)
    baseline = solve_periodic_torsion_dvr(potential, inertia, level_count=2)
    corrected = solve_periodic_torsion_dvr(potential + residual, inertia, level_count=2)
    result = {
        "schema": "trinity.glycine_torsion_moving_bath.v1",
        "method": "B3LYP-D3BJ/6-31G*", "backend": "G16.C02 on ORACLE",
        "points": len(entries),
        "harmonic_mode1_cm": float(harmonic[0]),
        "maximum_mixed_metric_fraction": max(item["mixed_metric_fraction"] for item in entries),
        "minimum_adjacent_subspace_overlap": min(item["smallest_adjacent_subspace_overlap"] for item in entries),
        "maximum_schur_wilson_inertia_error_amu_bohr2": max(metric_consistency),
        "minimum_path_orthogonal_frequency_cm": min(
            item["path_orthogonal_min_frequency_cm"] for item in entries),
        "largest_path_orthogonal_linear_relaxation_cm": min(
            item["path_orthogonal_linear_relaxation_cm"] for item in entries),
        "largest_constraint_residual_relaxation_cm": min(
            item["residual_relaxation_cm"] for item in entries),
        "first_gap_shift_from_constraint_residual_cm": float(
            (corrected.energies_cm[1] - corrected.energies_cm[0])
            - (baseline.energies_cm[1] - baseline.energies_cm[0])),
        "model_limit": ("metric at the constrained path only; no bath-coordinate metric "
                        "derivatives, kinetic derivative couplings, or mixed DVR/PT2D spectrum"),
        "entries": entries,
    }
    if output is not None:
        Path(output).write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    print(json.dumps(run(data_root=options.data_root, output=options.output), indent=2))
