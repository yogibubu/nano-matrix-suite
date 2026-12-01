"""Check whether the glycine relaxed rotor admits a fixed 23-mode bath.

This is a cache-only diagnostic of Cartesian Hessians acquired on ORACLE.
The Hessian of the constrained PES is H - lambda * phi'', with phi'' built
analytically by SMITH's primitive B-prime provider.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import null_space
from scipy.optimize import linear_sum_assignment

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_gaussian import read_gaussian_fchk
from matrix_gaussian.fchk import lower_to_symmetric
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from matrix_smith import FrozenGIC, GICDefinition, GICPrimitive, build_gic_b_matrix
from matrix_trinity.keymaker_esalci_gvpt2 import _eckart_projected_cartesian_modes
from matrix_trinity.torsional_dvr import solve_periodic_torsion_dvr
from matrix_zaff.bmatrix_derivative import build_sparse_gic_b_matrix_derivative

from benchmarks.trinity_esalci_formic_d3bj.compare import align_eckart
from benchmarks.trinity_esalci_glycine_d3bj.compare import MASSES, ROOT
from benchmarks.trinity_esalci_glycine_d3bj.torsion_dvr import _projected_tangent


def _torsion_definition(xyz_angstrom: np.ndarray) -> GICDefinition:
    primitive = GICPrimitive("TOR", "TOR", "TORSION", "D", (2, 1, 5, 8))
    gic = FrozenGIC("G", "TOR", "TORSION", "A", "TOR",
                    primitive.gaussian_expression())
    return GICDefinition(
        backend="matrix-smith-native.v1", point_group="C1", symmetrize=False,
        target_rank=1, rank=1, candidate_count=1,
        reference_coordinates_angstrom=tuple(map(tuple, xyz_angstrom)),
        primitives=(primitive,), gics=(gic,),
    )


def run(*, data_root: Path = ROOT) -> dict:
    data_root = Path(data_root)
    reference_path = (data_root / "reference.fchk" if (data_root / "reference.fchk").exists()
                      else data_root / "reference/reference.fchk")
    points_dir = data_root / ("points" if (data_root / "points").exists()
                              else "torsion_relaxed")
    hessians_dir = data_root / ("hessians" if (data_root / "hessians").exists()
                                else "torsion_bath_curvatures")
    reference = read_gaussian_fchk(reference_path)
    xyz0 = np.asarray(reference.cartesian_coordinates_bohr).reshape(10, 3)
    frequencies, modes = _eckart_projected_cartesian_modes(
        lower_to_symmetric(reference.cartesian_hessian_lower), xyz0, MASSES, 3)
    mass = np.repeat(MASSES, 3)
    xyz = np.empty((64, 10, 3))
    scan_dipole = np.empty((64, 3))
    reflection = np.array((1.0, 1.0, -1.0))
    center = np.average(xyz0, axis=0, weights=MASSES)
    for index in range(33):
        name = (f"point_{index // 2:02d}.json" if index % 2 == 0
                else f"point_{index:02d}_n64.json")
        point = json.loads((points_dir / name).read_text())
        xyz[index] = point["xyz_bohr"]
        scan_dipole[index] = point["dipole_au"]
        if 0 < index < 32:
            mirrored = xyz[index] * reflection
            mirrored[[5, 6]] = mirrored[[6, 5]]
            mirrored[[8, 9]] = mirrored[[9, 8]]
            xyz[-index] = align_eckart(mirrored, xyz0, MASSES) + center
            scan_dipole[-index] = scan_dipole[index] * reflection
    wave_numbers = np.fft.fftfreq(64, d=1 / 64)
    tangent = np.fft.ifft(
        (1j * wave_numbers)[:, None, None] * np.fft.fft(xyz, axis=0), axis=0,
    ).real
    mode1_weighted = modes[:, 0] * np.sqrt(mass)
    entries = []
    first_bath = None
    reference_bath_zpe = None
    bprime_check = None
    for index in range(33):
        path = hessians_dir / f"point_{index:02d}.npz"
        with np.load(path) as point:
            hessian = np.asarray(point["hessian"])
            gradient = np.asarray(point["gradient"])
        definition = _torsion_definition(xyz[index] * BOHR_TO_ANGSTROM)
        b = (np.asarray(build_gic_b_matrix(
            definition, coordinates_angstrom=xyz[index] * BOHR_TO_ANGSTROM,
        ).rows).reshape(-1) * BOHR_TO_ANGSTROM)
        derivative = build_sparse_gic_b_matrix_derivative(
            definition, coordinates_angstrom=xyz[index] * BOHR_TO_ANGSTROM,
        )
        if derivative.numerical_fallback_primitives:
            raise ValueError("torsional B-prime is not analytic")
        bprime = derivative.to_dense()[0] * BOHR_TO_ANGSTROM**2
        if index == 20:
            finite = np.zeros((30, 30))
            step_angstrom = 1e-5
            current = (xyz[index] * BOHR_TO_ANGSTROM).ravel()
            for column in range(30):
                plus, minus = current.copy(), current.copy()
                plus[column] += step_angstrom
                minus[column] -= step_angstrom
                b_plus = np.asarray(build_gic_b_matrix(
                    definition, coordinates_angstrom=plus.reshape(10, 3),
                ).rows).reshape(-1)
                b_minus = np.asarray(build_gic_b_matrix(
                    definition, coordinates_angstrom=minus.reshape(10, 3),
                ).rows).reshape(-1)
                finite[:, column] = (b_plus - b_minus) / (2 * step_angstrom)
            bprime_check = float(np.max(abs(
                finite - bprime / BOHR_TO_ANGSTROM**2
            )))
        multiplier = float(gradient @ b / (b @ b))
        constrained_hessian = hessian - multiplier * bprime
        roots = np.sqrt(MASSES)[:, None]
        centered = xyz[index] - np.average(xyz[index], axis=0, weights=MASSES)
        rigid = np.column_stack(
            [(roots * np.tile(axis, (10, 1))).ravel() for axis in np.eye(3)]
            + [(roots * np.cross(axis, centered)).ravel() for axis in np.eye(3)]
        )
        vibrational_weighted = null_space(rigid.T)
        constraint_normal = vibrational_weighted.T @ (b / np.sqrt(mass))
        bath_weighted = vibrational_weighted @ null_space(constraint_normal[None, :])
        bath_cartesian = bath_weighted / np.sqrt(mass)[:, None]
        bath_hessian = bath_cartesian.T @ constrained_hessian @ bath_cartesian
        values, bath_vectors = np.linalg.eigh(bath_hessian)
        if min(values) <= 0:
            raise ValueError(f"constrained bath unstable at scan point {index}")
        bath_frequencies = np.sqrt(values) * HESSIAN_EIGENVALUE_TO_CM
        bath_zpe = 0.5 * float(sum(bath_frequencies))
        if reference_bath_zpe is None:
            reference_bath_zpe = bath_zpe
            first_bath = bath_cartesian @ bath_vectors
        fixed_bath = modes[:, 1:]
        fixed_hessian = fixed_bath.T @ constrained_hessian @ fixed_bath
        fixed_min = float(np.linalg.eigvalsh(fixed_hessian)[0])
        weighted_tangent = _projected_tangent(xyz[index], tangent[index])
        overlap = float(abs(mode1_weighted @ weighted_tangent)
                        / np.linalg.norm(weighted_tangent))
        entries.append({
            "angle_degrees": 360 * index / 64,
            "path_tangent_mode1_overlap": overlap,
            "constrained_bath_min_frequency_cm": float(min(bath_frequencies)),
            "constrained_bath_zpe_shift_cm": bath_zpe - reference_bath_zpe,
            "fixed_reference_bath_min_hessian_eigenvalue_hartree_per_amu_bohr2": fixed_min,
            "gradient_constraint_residual_hartree_per_bohr": float(
                np.linalg.norm(gradient - multiplier * b)),
        })
    reference_modes = modes[:, 1:]
    overlap_matrix = (reference_modes * mass[:, None]).T @ first_bath
    rows, columns = linear_sum_assignment(-overlap_matrix**2)
    assigned = np.zeros(23)
    assigned[rows] = overlap_matrix[rows, columns]**2
    scan = json.loads((data_root / "torsion_dvr_relaxed.json").read_text())
    zpe_grid = np.zeros(64)
    for index, item in enumerate(entries):
        zpe_grid[index] = item["constrained_bath_zpe_shift_cm"]
        if 0 < index < 32:
            zpe_grid[-index] = zpe_grid[index]
    potential = np.asarray(scan["potential_cm"]) + zpe_grid
    inertia = np.asarray(scan["inertia_amu_bohr2"])
    adiabatic = {}
    for count in (32, 64):
        stride = 64 // count
        dvr = solve_periodic_torsion_dvr(
            potential[::stride], inertia[::stride],
            dipole_au=scan_dipole[::stride],
        )
        adiabatic[str(count)] = {
            "first_gap_cm": float(dvr.energies_cm[1] - dvr.energies_cm[0]),
            "first_ir_km_mol": float(dvr.ir_intensities_km_mol[1]),
        }
    report = {
        "schema": "trinity.glycine_torsion_geometry_diagnostic.v1",
        "method": "B3LYP-D3BJ/6-31G*", "backend": "G16.C02 on ORACLE",
        "points_independently_acquired": 33,
        "analytic_constraint_bprime": True,
        "bprime_finite_difference_check_max_per_angstrom2": bprime_check,
        "reference_constrained_bath_mode_overlap_min": float(min(assigned)),
        "reference_constrained_bath_mode_overlap_median": float(np.median(assigned)),
        "reference_constrained_bath_zpe_minus_drop_mode1_cm": float(
            reference_bath_zpe - 0.5 * sum(frequencies[1:])),
        "minimum_constrained_bath_frequency_cm": float(min(
            item["constrained_bath_min_frequency_cm"] for item in entries)),
        "maximum_gradient_constraint_residual_hartree_per_bohr": float(max(
            item["gradient_constraint_residual_hartree_per_bohr"] for item in entries)),
        "vibrationally_adiabatic_torsion": adiabatic,
        "adiabatic_model_limit": (
            "bath zero-point correction only; no kinetic derivative coupling "
            "or mixed torsion-bath excited-state diagonalization"
        ),
        "entries": entries,
    }
    (data_root / "torsion_geometry_diagnostic.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=ROOT)
    print(json.dumps(run(data_root=parser.parse_args().data_root), indent=2))
