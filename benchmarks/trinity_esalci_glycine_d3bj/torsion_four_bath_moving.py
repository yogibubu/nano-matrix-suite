"""Cache-only glycine torsion with the four softest moving bath modes."""

from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.linalg import expm, logm
from scipy.signal import resample

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from matrix_smith import build_gic_b_matrix
from matrix_trinity.torsional_bath import constrained_bath_frame, solve_torsion_many_bath
from matrix_trinity.torsional_dvr import AMU_TO_ELECTRON_MASS
from matrix_zaff.bmatrix_derivative import build_sparse_gic_b_matrix_derivative

from benchmarks.trinity_esalci_glycine_d3bj.compare import MASSES, ROOT
from benchmarks.trinity_esalci_glycine_d3bj.torsion_geometry_diagnostic import _torsion_definition
from benchmarks.trinity_esalci_glycine_d3bj.torsion_one_bath_constrained import (
    _rigid_free_metric, _scan_arrays,
)


def _periodic_transport(raw: np.ndarray) -> tuple[np.ndarray, dict]:
    """Parallel-transport an orientable four-plane and close its SO(4) gauge."""
    transported = raw.copy()
    singular_minimum = 1.0
    for index in range(1, len(raw)):
        left, singular, right = np.linalg.svd(raw[index].T @ transported[index - 1])
        transported[index] = raw[index] @ left @ right
        singular_minimum = min(singular_minimum, float(min(singular)))
    left, seam_singular, right = np.linalg.svd(transported[-1].T @ transported[0])
    holonomy = left @ right
    if np.linalg.det(holonomy) < 0:
        raise ValueError("the four-mode bundle is nonorientable")
    logarithm = logm(holonomy)
    if np.max(np.abs(logarithm.imag)) > 1e-9:
        raise ValueError("complex SO(4) holonomy logarithm")
    generator = 0.5 * (logarithm.real - logarithm.real.T)
    for index in range(len(raw)):
        transported[index] = transported[index] @ expm(generator * index / len(raw))
    seam = transported[-1].T @ transported[0]
    return transported, {
        "minimum_neighbor_subspace_overlap": singular_minimum,
        "minimum_seam_subspace_overlap": float(min(seam_singular)),
        "seam_frame_distance": float(np.linalg.norm(seam - np.eye(4))),
    }


def run(*, data_root: Path = ROOT, output: Path | None = None,
        torsion_grid: int = 64, occupation_count: int = 3,
        quadrature_count: int = 5,
        spectator_geometric: bool = False,
        spectator_dipole: bool = False) -> dict:
    data_root = Path(data_root)
    if torsion_grid not in (32, 64, 128):
        raise ValueError("the four-mode control uses the cached or interpolated grid")
    xyz, gradient, hessian, dipole, dipole_jacobian = _scan_arrays(data_root)
    path_potential = np.asarray(json.loads(
        (data_root / "torsion_dvr_relaxed.json").read_text())["potential_cm"])
    if spectator_geometric:
        geometric_data = json.loads(
            (data_root / "torsion_spectator_geometric.json").read_text())
        spectator_shift = np.asarray(geometric_data["four_point"][
            "spectator_inclusive_geometric_potential_cm"], dtype=float)
        if spectator_shift.shape != (64,):
            raise ValueError("spectator geometric correction must use the cached 64-point grid")
        path_potential = path_potential + spectator_shift
    response_data = None
    if spectator_dipole:
        if not spectator_geometric:
            raise ValueError("the cached spectator dipole targets the geometric-corrected gap")
        response_data = json.loads(
            (data_root / "torsion_spectator_dipole.json").read_text())
    mass_root = np.repeat(np.sqrt(MASSES), 3)
    rows = np.empty((64, 30))
    row_prime = np.empty((64, 30, 30))
    lagrangian = np.empty((64, 30, 30))
    raw = np.empty((64, 30, 4))
    full_zpe = np.empty(64)
    remaining_zpe = np.empty(64)
    for j in range(64):
        definition = _torsion_definition(xyz[j] * BOHR_TO_ANGSTROM)
        rows[j] = np.asarray(build_gic_b_matrix(
            definition, coordinates_angstrom=xyz[j] * BOHR_TO_ANGSTROM,
        ).rows).reshape(-1) * BOHR_TO_ANGSTROM
        derivative = build_sparse_gic_b_matrix_derivative(
            definition, coordinates_angstrom=xyz[j] * BOHR_TO_ANGSTROM)
        if derivative.numerical_fallback_primitives:
            raise ValueError("analytic torsion B-prime required")
        row_prime[j] = derivative.to_dense()[0] * BOHR_TO_ANGSTROM**2
        lagrangian[j] = (hessian[j]
                         - (gradient[j] @ rows[j] / (rows[j] @ rows[j])) * row_prime[j])
        frame = constrained_bath_frame(xyz[j], MASSES, rows[j])
        cartesian = frame.basis / mass_root[:, None]
        eigenvalues, eigenvectors = np.linalg.eigh(cartesian.T @ lagrangian[j] @ cartesian)
        if eigenvalues[0] <= 0:
            raise ValueError(f"unstable constrained bath at {j}")
        raw[j] = frame.basis @ eigenvectors[:, :4]
        full_zpe[j] = (0.5 * np.sqrt(eigenvalues).sum()
                       * HESSIAN_EIGENVALUE_TO_CM)
        remaining_zpe[j] = (0.5 * np.sqrt(eigenvalues[4:]).sum()
                            * HESSIAN_EIGENVALUE_TO_CM)
    moving, gauge = _periodic_transport(raw)
    stiffness = np.empty((64, 4, 4))
    dipole_prime = np.empty((64, 3, 4))
    second = np.empty((64, 30, 4, 4))
    zpe_error = 0.0
    for j in range(64):
        cartesian = moving[j] / mass_root[:, None]
        stiffness[j] = cartesian.T @ lagrangian[j] @ cartesian
        dipole_prime[j] = dipole_jacobian[j] @ cartesian
        zpe_error = max(zpe_error, abs(remaining_zpe[j]
            + 0.5 * np.sqrt(np.linalg.eigvalsh(stiffness[j])).sum()
            * HESSIAN_EIGENVALUE_TO_CM - full_zpe[j]))
        normal = rows[j] / mass_root**2
        denominator = rows[j] @ normal
        for a in range(4):
            for b in range(4):
                second[j, :, a, b] = (
                    -(cartesian[:, a] @ row_prime[j] @ cartesian[:, b])
                    / denominator * normal * mass_root)
    wave_numbers = np.fft.fftfreq(64, d=1 / 64)

    def derivative(values: np.ndarray) -> np.ndarray:
        shape = (-1,) + (1,) * (values.ndim - 1)
        return np.fft.ifft(
            (1j * wave_numbers).reshape(shape) * np.fft.fft(values, axis=0),
            axis=0).real

    xyz_prime = derivative(xyz)
    moving_prime = derivative(moving)
    second_prime = derivative(second)
    reference_frequencies = (np.sqrt(np.linalg.eigvalsh(stiffness[0]))
                             * HESSIAN_EIGENVALUE_TO_CM)
    nodes = np.polynomial.hermite.hermgauss(quadrature_count)[0]
    grids = [nodes / np.sqrt(AMU_TO_ELECTRON_MASS * omega / CM_PER_HARTREE)
             for omega in reference_frequencies]
    shape = (64,) + (quadrature_count,) * 4
    potential = np.empty(shape)
    metric = np.empty(shape + (5, 5))
    sampled_dipole = np.empty(shape + (3,))
    for j in range(64):
        for indices in product(range(quadrature_count), repeat=4):
            q = np.array([grids[a][index] for a, index in enumerate(indices)])
            displaced = (xyz[j].ravel()
                         + np.einsum("ia,a->i", moving[j], q) / mass_root
                         + 0.5 * np.einsum("iab,a,b->i", second[j], q, q) / mass_root)
            tangent = (xyz_prime[j].ravel() * mass_root
                       + np.einsum("ia,a->i", moving_prime[j], q)
                       + 0.5 * np.einsum("iab,a,b->i", second_prime[j], q, q))
            transverse = moving[j] + np.einsum("iab,b->ia", second[j], q)
            key = (j,) + indices
            metric[key] = _rigid_free_metric(
                displaced.reshape(10, 3), tangent, transverse)
            potential[key] = (path_potential[j]
                              + remaining_zpe[j] - remaining_zpe[0]
                              + 0.5 * q @ stiffness[j] @ q * CM_PER_HARTREE)
            sampled_dipole[key] = dipole[j] + dipole_prime[j] @ q
    if torsion_grid == 128:
        sampled_potential = resample(potential, torsion_grid, axis=0)
        sampled_metric = resample(metric, torsion_grid, axis=0)
        sampled_mu = resample(sampled_dipole, torsion_grid, axis=0)
    else:
        stride = 64 // torsion_grid
        sampled_potential = potential[::stride]
        sampled_metric = metric[::stride]
        sampled_mu = sampled_dipole[::stride]
    spectator_response = None
    if response_data is not None:
        source_arrays = {
            "frequencies_cm": "spectator_frequencies_cm",
            "mixed_metric": "mixed_metric_c_amu_sqrt_bohr",
            "dipole_gradient": "dipole_gradient_au_per_sqrt_amu_bohr",
        }
        spectator_response = {}
        for name, source in source_arrays.items():
            values = np.asarray(response_data[source], dtype=float)
            spectator_response[name] = (
                resample(values, torsion_grid, axis=0) if torsion_grid == 128
                else values[::64 // torsion_grid])
    solved = solve_torsion_many_bath(
        sampled_potential, sampled_metric,
        oscillator_frequencies_cm=tuple(reference_frequencies),
        quadrature_count=quadrature_count, occupation_count=occupation_count,
        dipole_au=sampled_mu, spectator_kinetic_response=spectator_response,
        level_count=6)
    result = {
        "schema": "trinity.glycine_torsion_four_bath_moving.v1",
        "method": "B3LYP-D3BJ/6-31G*", "backend": "G16.C02 on ORACLE",
        "selected_local_bath_indices_zero_based": [0, 1, 2, 3],
        "gauge": gauge,
        "maximum_zpe_partition_error_cm": float(zpe_error),
        "torsion_grid": torsion_grid,
        "grid_above_64_from_periodic_fourier_interpolation": torsion_grid > 64,
        "bath_occupation_count_each": occupation_count,
        "gauss_hermite_points_each": quadrature_count,
        "spectator_geometric_correction_added": spectator_geometric,
        "spectator_linear_dipole_response_added": spectator_dipole,
        "spectator_dipole_response_frequency_cm": (
            None if response_data is None else response_data["transition_cm"]),
        "first_gap_cm": float(solved.energies_cm[1] - solved.energies_cm[0]),
        "first_ir_km_mol": float(solved.ir_intensities_km_mol[1]),
        "relative_energies_cm": (solved.energies_cm - solved.energies_cm[0]).tolist(),
        "overlap_condition": solved.overlap_condition,
        "model_limit": ("four moving harmonic channels and 19 local-ZPE spectators; "
                        "path-level Gaussian geometric and linear kinetic dipole "
                        "responses can be added, but spectator potential response, "
                        "dipole curvature and excited amplitudes are not solved"),
    }
    if spectator_dipole:
        correction = solved.spectator_transition_corrections_au[1]
        original = solved.transition_dipoles_au[1] - correction
        result["first_transition_correction_norm_au"] = float(np.linalg.norm(correction))
        result["first_ir_without_spectator_response_km_mol"] = float(
            solved.ir_intensities_km_mol[1]
            * np.vdot(original, original).real
            / np.vdot(solved.transition_dipoles_au[1],
                      solved.transition_dipoles_au[1]).real)
        result["response_frequency_difference_cm"] = float(
            result["first_gap_cm"] - response_data["transition_cm"])
    if output is not None:
        Path(output).write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--grid", type=int, default=64)
    parser.add_argument("--occupations", type=int, default=3)
    parser.add_argument("--quadrature", type=int, default=5)
    parser.add_argument("--spectator-geometric", action="store_true")
    parser.add_argument("--spectator-dipole", action="store_true")
    options = parser.parse_args()
    print(json.dumps(run(data_root=options.data_root, output=options.output,
                         torsion_grid=options.grid,
                         occupation_count=options.occupations,
                         quadrature_count=options.quadrature,
                         spectator_geometric=options.spectator_geometric,
                         spectator_dipole=options.spectator_dipole), indent=2))
