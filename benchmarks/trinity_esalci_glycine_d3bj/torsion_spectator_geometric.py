"""Fixed-path Gaussian-bath derivative diagnostic from cached glycine Hessians.

This Born--Huang term tests the 19 projected harmonic channels collectively.
It is a diagnostic of the ground-state bath derivative, not a complete
torsion--bath coupled-channel spectrum.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import polar

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_smith import build_gic_b_matrix
from matrix_trinity.torsional_bath import constrained_bath_frame
from matrix_trinity.torsional_dvr import AMU_TO_ELECTRON_MASS, solve_periodic_torsion_dvr
from matrix_zaff.bmatrix_derivative import build_sparse_gic_b_matrix_derivative

from benchmarks.trinity_esalci_glycine_d3bj.compare import MASSES, ROOT
from benchmarks.trinity_esalci_glycine_d3bj.torsion_geometry_diagnostic import _torsion_definition
from benchmarks.trinity_esalci_glycine_d3bj.torsion_one_bath_constrained import _scan_arrays


def run(*, data_root: Path = ROOT, output: Path | None = None) -> dict:
    data_root = Path(data_root)
    xyz, gradient, hessian, dipole, _ = _scan_arrays(data_root)
    scan = json.loads((data_root / "torsion_dvr_relaxed.json").read_text())
    bath = json.loads((data_root / "torsion_moving_bath.json").read_text())
    mass_root = np.repeat(np.sqrt(MASSES), 3)
    frames = []
    covariances = []
    for j in range(64):
        definition = _torsion_definition(xyz[j] * BOHR_TO_ANGSTROM)
        b = np.asarray(build_gic_b_matrix(
            definition, coordinates_angstrom=xyz[j] * BOHR_TO_ANGSTROM,
        ).rows).reshape(-1) * BOHR_TO_ANGSTROM
        derivative = build_sparse_gic_b_matrix_derivative(
            definition, coordinates_angstrom=xyz[j] * BOHR_TO_ANGSTROM)
        if derivative.numerical_fallback_primitives:
            raise ValueError("analytic torsion B-prime required")
        bprime = derivative.to_dense()[0] * BOHR_TO_ANGSTROM**2
        frame = constrained_bath_frame(xyz[j], MASSES, b).basis
        cartesian = frame / mass_root[:, None]
        lagrangian = (hessian[j]
                      - (gradient[j] @ b / (b @ b)) * bprime)
        eigenvalues, eigenvectors = np.linalg.eigh(
            cartesian.T @ lagrangian @ cartesian)
        if eigenvalues[0] <= 0:
            raise ValueError(f"unstable harmonic bath at {j}")
        frames.append(frame)
        covariances.append((eigenvectors * np.sqrt(eigenvalues)) @ eigenvectors.T)
    frames = np.asarray(frames)
    covariances = np.asarray(covariances)
    inertia = np.asarray(scan["inertia_amu_bohr2"])
    potential = np.asarray(scan["potential_cm"])
    zpe = np.empty(64)
    for j in range(33):
        zpe[j] = (bath["entries"][j]["transverse_zpe_cm"]
                  - bath["entries"][0]["transverse_zpe_cm"])
        if 0 < j < 32:
            zpe[-j] = zpe[j]

    def response(stencil: int) -> dict:
        full_qmetric = np.empty(64)
        selected_qmetric = np.empty(64)
        step = 2 * np.pi / 64
        for j in range(64):
            def mapped(offset: int) -> np.ndarray:
                target = (j + offset) % 64
                rotation = polar(frames[j].T @ frames[target])[0]
                return rotation @ covariances[target] @ rotation.T

            if stencil == 2:
                prime = (mapped(1) - mapped(-1)) / (2 * step)
            else:
                prime = (-mapped(2) + 8 * mapped(1)
                         - 8 * mapped(-1) + mapped(-2)) / (12 * step)
            alpha, eigenvectors = np.linalg.eigh(covariances[j])
            derivative = eigenvectors.T @ prime @ eigenvectors
            terms = derivative**2 / (alpha[:, None] * alpha[None, :]) / 8
            full_qmetric[j] = np.sum(terms)
            selected_qmetric[j] = np.sum(terms[:4, :4])
        scale = CM_PER_HARTREE / (2 * AMU_TO_ELECTRON_MASS * inertia)
        bands = {}
        for label, qmetric in (("without_geometric", np.zeros(64)),
                               ("selected_four_block", selected_qmetric),
                               ("full_twenty_three", full_qmetric)):
            solved = solve_periodic_torsion_dvr(
                potential + zpe + scale * qmetric, inertia,
                dipole_au=dipole, level_count=2)
            bands[label] = {
                "first_gap_cm": float(solved.energies_cm[1] - solved.energies_cm[0]),
                "first_ir_km_mol": float(solved.ir_intensities_km_mol[1]),
            }
        return {
            "stencil_points": stencil,
            "maximum_full_gaussian_metric": float(max(full_qmetric)),
            "maximum_spectator_inclusive_gaussian_metric": float(
                max(full_qmetric - selected_qmetric)),
            "maximum_spectator_inclusive_geometric_potential_cm": float(
                max(scale * (full_qmetric - selected_qmetric))),
            "spectator_inclusive_geometric_potential_cm": (
                scale * (full_qmetric - selected_qmetric)).tolist(),
            "bands": bands,
        }

    result = {
        "schema": "trinity.glycine_torsion_spectator_geometric.v1",
        "method": "B3LYP-D3BJ/6-31G*", "backend": "G16.C02 on ORACLE",
        "derivation": ("Gaussian ground-state quantum metric: "
                       "Tr[(A^-1 A')^2]/8, with A = sqrt(K) and neighboring "
                       "covariances mapped by polar overlap of bath frames"),
        "two_point": response(2),
        "four_point": response(4),
        "model_limit": ("fixed-path Born-Huang diagnostic; mixed kinetic terms, "
                        "excited-bath amplitudes, and the bath-coordinate "
                        "dependence of the metric are not solved here"),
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
