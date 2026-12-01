"""Recover the saved glycine field and evaluate the torsion-free bath PT2D."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from itertools import combinations_with_replacement, permutations
from pathlib import Path

import numpy as np

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_gaussian import read_gaussian_fchk
from matrix_gaussian.fchk import lower_to_symmetric
from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from matrix_smith import build_gic_b_matrix
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input, solve_sonic_gvpt2
from matrix_trinity.keymaker_esalci_gvpt2 import _eckart_projected_cartesian_modes
from matrix_trinity.torsional_bath import constrained_bath_frame
from matrix_zaff.bmatrix_derivative import build_sparse_gic_b_matrix_derivative

from benchmarks.trinity_esalci_glycine_d3bj.compare import MASSES, ROOT, STEP
from benchmarks.trinity_esalci_glycine_d3bj.literature_harmonic_transfer import BEST_HARMONIC
from benchmarks.trinity_esalci_glycine_d3bj.torsion_geometry_diagnostic import (
    _torsion_definition,
)


def _cached_array(record: np.lib.npyio.NpzFile, name: str) -> np.ndarray:
    shape = tuple(int(value) for value in record[f"{name}_shape"])
    indices = np.asarray(record[f"{name}_indices"], dtype=int)
    values = np.asarray(record[f"{name}_values"], dtype=float)
    result = np.zeros(shape)
    result[tuple(indices[:, :len(shape)].T)] = values
    return result


def _saved_field(root: Path, frequencies: np.ndarray) -> tuple[SonicVPT2Input, str, float]:
    n = len(frequencies)
    directory = root / "mode_contributions/esalci"
    f3 = np.zeros((n, n, n))
    f4 = np.zeros((n, n, n, n))
    g1 = np.zeros_like(f3)
    g2 = np.zeros_like(f4)
    logdet_first = np.empty(n)
    determinant_second = np.empty(n)
    signatures = set()
    for k in range(n):
        with np.load(directory / f"mode_{k:04d}.npz", allow_pickle=False) as record:
            signatures.add(str(record["signature"]))
            f3[:, :, k] = _cached_array(record, "f3")
            f4[:, :, k, k] = _cached_array(record, "f4")
            g1[:, :, k] = _cached_array(record, "g1")
            g2[:, :, :, k] = _cached_array(record, "g2")
            logdet_first[k] = float(record["logdet_first"])
            determinant_second[k] = float(record["determinant_second"])
    if len(signatures) != 1:
        raise ValueError("saved single-mode contributions have incompatible signatures")
    raw_cubic = f3.copy()
    f3 = sum(np.transpose(raw_cubic, axes) for axes in (
        (0, 1, 2), (0, 2, 1), (1, 0, 2),
        (1, 2, 0), (2, 0, 1), (2, 1, 0),
    )) / 6
    cubic_symmetry = float(np.linalg.norm(raw_cubic - f3) / max(np.linalg.norm(f3), 1e-8))
    if cubic_symmetry > 0.01:
        raise ValueError(f"saved cubic field fails symmetry: {cubic_symmetry}")
    branch = json.loads((root / "quartic_reference_branch_c1.json").read_text())
    if branch.get("schema") != "trinity.glycine_quartic_reference_branch.v1":
        raise ValueError("unknown glycine quartic reference-branch correction")
    if not np.isclose(branch["step_dimensionless"], STEP):
        raise ValueError("quartic reference-branch step differs from the Hessian stencil")
    shift = np.asarray(branch["h0_c1_minus_cs_modal_cm"], dtype=float)
    odd = tuple(int(mode) - 1 for mode in branch["symmetry_breaking_modes_one_based"])
    if (shift.shape != (n, n) or not np.all(np.isfinite(shift))
            or not np.allclose(shift, shift.T, atol=1e-8)
            or len(set(odd)) != len(odd) or any(k < 0 or k >= n for k in odd)):
        raise ValueError("invalid C1-limit reference Hessian or symmetry-breaking modes")
    probe = int(branch["limit_extrapolation_mode_one_based"]) - 1
    def reciprocity() -> float:
        return float(sum(abs(f4[probe, probe, j, j]
                             - f4[j, j, probe, probe]) for j in range(n)) / 8)
    before = reciprocity()
    for k in odd:
        f4[:, :, k, k] -= 2 * shift / STEP**2
    after = reciprocity()
    if (not np.isclose(before, branch["quartic_reciprocity_mode15_aggregate_cm_before"], atol=0.1)
            or not np.isclose(after, branch["quartic_reciprocity_mode15_aggregate_cm_after"], atol=0.1)
            or after >= before / 10):
        raise ValueError("quartic C1-limit correction fails directional reciprocity")
    raw_semidiagonal = f4.copy()
    f4.fill(0)
    for indices in combinations_with_replacement(range(n), 4):
        repeated = {mode for mode in indices if indices.count(mode) >= 2}
        if not repeated:
            continue
        estimates = []
        for mode in repeated:
            remaining = list(indices)
            remaining.remove(mode)
            remaining.remove(mode)
            estimates.append(raw_semidiagonal[remaining[0], remaining[1], mode, mode])
        value = float(np.mean(estimates))
        for arranged in set(permutations(indices)):
            f4[arranged] = value
    g2 = (g2 + g2.swapaxes(0, 1) + g2.swapaxes(2, 3)
          + g2.swapaxes(0, 1).swapaxes(2, 3)) / 4
    pseudopotential = float(np.sum(
        5 * frequencies * logdet_first**2
        - 4 * frequencies * determinant_second
        - 4 * np.einsum("iji,j->i", g1, logdet_first)
    ) / 32)
    gamma = np.sqrt(frequencies * CM_PER_HARTREE) / HESSIAN_EIGENVALUE_TO_CM
    metric_scale = HESSIAN_EIGENVALUE_TO_CM**2 / CM_PER_HARTREE
    field = SonicVPT2Input(
        harmonic_sonic=np.diag((frequencies / HESSIAN_EIGENVALUE_TO_CM)**2),
        cubic_sonic=np.einsum("ijk,i,j,k->ijk", f3, gamma, gamma, gamma) / CM_PER_HARTREE,
        quartic_sonic=np.einsum("ijkl,i,j,k,l->ijkl", f4, gamma, gamma, gamma, gamma) / CM_PER_HARTREE,
        metric_sonic=np.eye(n),
        metric_first_sonic=np.einsum(
            "ijk,k,i,j->ijk", g1, gamma, 1 / gamma, 1 / gamma,
        ) / metric_scale,
        metric_second_sonic=np.einsum(
            "ijkl,k,l,i,j->ijkl", g2, gamma, gamma, 1 / gamma, 1 / gamma,
        ) / metric_scale,
        pseudopotential_cm=pseudopotential,
    )
    return field, signatures.pop(), cubic_symmetry


def _project(field: SonicVPT2Input, overlap: np.ndarray,
             bath_frequencies: np.ndarray) -> SonicVPT2Input:
    transform = overlap
    if np.max(np.abs(transform.T @ transform - np.eye(23))) > 1e-8:
        raise ValueError("constrained bath is not in the parent vibrational space")
    if np.max(np.abs(
        transform.T @ field.harmonic_sonic @ transform
        - np.diag((bath_frequencies / HESSIAN_EIGENVALUE_TO_CM)**2)
    )) > 1e-5:
        raise ValueError("bath harmonic projection does not match the local Hessian")
    return SonicVPT2Input(
        harmonic_sonic=np.diag((bath_frequencies / HESSIAN_EIGENVALUE_TO_CM)**2),
        cubic_sonic=np.einsum(
            "abc,ai,bj,ck->ijk", field.cubic_sonic,
            transform, transform, transform, optimize=True,
        ),
        quartic_sonic=np.einsum(
            "abcd,ai,bj,ck,dl->ijkl", field.quartic_sonic,
            transform, transform, transform, transform, optimize=True,
        ),
        metric_sonic=np.eye(23),
        metric_first_sonic=np.einsum(
            "abc,ai,bj,ck->ijk", field.metric_first_sonic,
            transform, transform, transform, optimize=True,
        ),
        metric_second_sonic=np.einsum(
            "abcd,ai,bj,ck,dl->ijkl", field.metric_second_sonic,
            transform, transform, transform, transform, optimize=True,
        ),
        pseudopotential_cm=0.0,
    )


def run(*, data_root: Path = ROOT) -> dict:
    root = Path(data_root)
    comparison = json.loads((root / "comparison.json").read_text())
    parent_frequency = np.asarray(comparison["esalci"]["harmonic_cm"])
    field, signature, cubic_symmetry = _saved_field(root, parent_frequency)
    options = dict(max_quanta=2, max_states=500,
                   resonance_policy="fermi_auto", fermi_basis_policy="tars_auto")
    full = solve_sonic_gvpt2(field, **options)
    branch = json.loads((root / "quartic_reference_branch_c1.json").read_text())
    residual = float(np.max(np.abs(
        full.fundamentals_cm - np.asarray(branch["expected_corrected_full_pt2d_cm"])
    )))
    if residual > 0.01:
        raise ValueError(f"C1-corrected full PT2D does not reproduce its reference: {residual}")
    reference = read_gaussian_fchk(root / "reference/reference.fchk")
    xyz = np.asarray(reference.cartesian_coordinates_bohr).reshape(10, 3)
    _, parent_mode = _eckart_projected_cartesian_modes(
        lower_to_symmetric(reference.cartesian_hessian_lower), xyz, MASSES, 3,
    )
    definition = _torsion_definition(xyz * BOHR_TO_ANGSTROM)
    b = np.asarray(build_gic_b_matrix(
        definition, coordinates_angstrom=xyz * BOHR_TO_ANGSTROM,
    ).rows).reshape(-1) * BOHR_TO_ANGSTROM
    bprime = build_sparse_gic_b_matrix_derivative(
        definition, coordinates_angstrom=xyz * BOHR_TO_ANGSTROM,
    ).to_dense()[0] * BOHR_TO_ANGSTROM**2
    with np.load(root / "torsion_bath_curvatures/point_00.npz") as point:
        hessian = np.asarray(point["hessian"])
        gradient = np.asarray(point["gradient"])
    lagrangian = hessian - (gradient @ b / (b @ b)) * bprime
    frame = constrained_bath_frame(xyz, MASSES, b)
    cartesian = frame.basis / np.repeat(np.sqrt(MASSES), 3)[:, None]
    eigval, eigvec = np.linalg.eigh(cartesian.T @ lagrangian @ cartesian)
    bath_frequency = np.sqrt(eigval) * HESSIAN_EIGENVALUE_TO_CM
    overlap = ((parent_mode * np.repeat(np.sqrt(MASSES), 3)[:, None]).T
               @ frame.basis @ eigvec)
    bath_field = _project(field, overlap, bath_frequency)
    bath = solve_sonic_gvpt2(bath_field, **options)
    adiabatic = json.loads((root / "torsion_other_fundamentals.json").read_text())
    best_harmonic = np.empty(23)
    torsion_average = np.empty(23)
    for band in adiabatic["bands"]:
        index = band["constrained_mode_one_based"] - 1
        parent = band["parent_mode_one_based"]
        best_harmonic[index] = BEST_HARMONIC[24 - parent]
        torsion_average[index] = band["torsion_averaging_shift_cm"]
    hybrid_harmonic = best_harmonic + torsion_average
    hybrid_field = replace(
        bath_field,
        harmonic_sonic=np.diag((hybrid_harmonic / HESSIAN_EIGENVALUE_TO_CM)**2),
    )
    hybrid = solve_sonic_gvpt2(hybrid_field, **options)
    hybrid_order = np.argsort(hybrid_harmonic)
    hybrid_fundamentals_by_bath = np.empty(23)
    hybrid_fundamentals_by_bath[hybrid_order] = hybrid.fundamentals_cm
    result = {
        "schema": "trinity.glycine_torsion_free_bath_pt2d.v1",
        "method": "B3LYP-D3BJ/6-31G*",
        "source_signature": signature,
        "source_cubic_symmetry_residual": cubic_symmetry,
        "source_full_pt2d_max_residual_cm": residual,
        "quartic_reference_branch": branch["schema"],
        "approximation": (
            "Correct the stored single-mode semidiagonal quartic ESALC-I "
            "field for the C1-limit reference Hessian along symmetry-breaking "
            "modes, then project it onto the 23-dimensional constrained "
            "bath at the minimum; "
            "exclude the torsion from all F3/F4/G'/G'' contractions and "
            "solve bath GVPT2 polyads. Unknown all-distinct quartic elements "
            "are zero in the stored field and remain so before projection."
        ),
        "bath_harmonic_cm": bath_frequency.tolist(),
        "bath_pt2d_cm": bath.fundamentals_cm.tolist(),
        "bath_anharmonic_shift_cm": (bath.fundamentals_cm - bath_frequency).tolist(),
        "best_harmonic_bath_cm": best_harmonic.tolist(),
        "torsion_averaging_shift_bath_cm": torsion_average.tolist(),
        "hybrid_input_harmonic_cm": hybrid_harmonic.tolist(),
        "hybrid_pt2d_fundamentals_cm": hybrid.fundamentals_cm.tolist(),
        "hybrid_pt2d_fundamentals_by_bath_cm": hybrid_fundamentals_by_bath.tolist(),
        "hybrid_sorted_to_bath_mode_one_based": (hybrid_order + 1).tolist(),
        "hybrid_pt2d_resonances": list(hybrid.resonances),
        "hybrid_pt2d_states": [list(state) for state in hybrid.states],
        "hybrid_pt2d_deperturbed_cm": hybrid.deperturbed_cm.tolist(),
        "hybrid_pt2d_blocks": [
            {
                "indices": list(block["indices"]),
                "hamiltonian_cm": block["hamiltonian_cm"].tolist(),
                "eigenvalues_cm": block["eigenvalues_cm"].tolist(),
                "eigenvectors": block["eigenvectors"].tolist(),
            }
            for block in hybrid.blocks
        ],
        "bath_resonances": list(bath.resonances),
        "bath_states": [list(state) for state in bath.states],
        "bath_deperturbed_cm": bath.deperturbed_cm.tolist(),
        "bath_blocks": [
            {
                "indices": list(block["indices"]),
                "hamiltonian_cm": block["hamiltonian_cm"].tolist(),
                "eigenvalues_cm": block["eigenvalues_cm"].tolist(),
                "eigenvectors": block["eigenvectors"].tolist(),
            }
            for block in bath.blocks
        ],
        "parent_to_bath_overlap": np.abs(overlap).tolist(),
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=ROOT)
    args = parser.parse_args()
    print(json.dumps(run(data_root=args.data_root), indent=2))
