"""Replay glycine ZAFF frequency checks using saved data; never launch QM.

The accompanying bundle is a development checkpoint, not a certified PES.
The molecular reference-limit check comes from the existing TRINITY benchmark.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from matrix_chem.geometry_alignment import kabsch_rotation, rotate_cartesian_derivatives
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input, solve_sonic_gvpt2
from matrix_trinity.torsional_dvr import solve_periodic_torsion_dvr


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "benchmarks/architect_glycine_fit/spectral_audit_20261015.npz"
CM_PER_HARTREE = 219474.6313705


def reference_limit_check(data: dict[str, np.ndarray]) -> dict:
    """Recheck the saved limit against two independently displaced modes."""
    source = ROOT / "benchmarks/trinity_esalci_glycine_d3bj/quartic_reference_branch_c1_points.npz"
    with np.load(source) as points:
        rotation = kabsch_rotation(points["xyz_angstrom"][0], data["reference"])
        matrices = {
            (int(mode), float(step), int(sign)):
            rotate_cartesian_derivatives(gradient, rotation, hessian)[1]
            for mode, step, sign, gradient, hessian in zip(
                points["mode_one_based"], points["step_dimensionless"], points["sign"],
                points["gradient_offset_corrected_hartree_per_bohr"],
                points["hessian_hartree_per_bohr2"], strict=True,
            )
        }
        gradients = {
            (int(mode), float(step), int(sign)):
            rotate_cartesian_derivatives(gradient, rotation)[0]
            for mode, step, sign, gradient in zip(
                points["mode_one_based"], points["step_dimensionless"], points["sign"],
                points["gradient_offset_corrected_hartree_per_bohr"], strict=True,
            )
        }

    def limit(mode: int, steps: tuple[float, ...]) -> np.ndarray:
        weights = np.array([[step ** (2 * k) for k in range(len(steps))] for step in steps])
        averages = np.array([(matrices[mode, step, 1] + matrices[mode, step, -1]) / 2
                             for step in steps])
        return np.linalg.solve(weights, averages.reshape(len(steps), -1))[0].reshape(30, 30)

    delta = limit(15, (0.08, 0.16, 0.24)) - matrices[0, 0.0, 0]
    np.testing.assert_allclose(delta, data["delta_cart_hartree_bohr2"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        data["modes"].T @ matrices[0, 0.0, 0] @ data["modes"],
        data["QM_F2"], atol=1e-10, rtol=0,
    )
    displacement = data["modes"] * data["step_s"][None, :] / 0.16
    independent = max(float(np.max(np.abs(
        displacement.T @ (limit(mode, (0.08, 0.16)) - matrices[0, 0.0, 0] - delta)
        @ displacement))) * CM_PER_HARTREE for mode in (1, 2))
    def gradient_limit(mode, steps):
        weights = np.array([[step ** (2*k) for k in range(len(steps))] for step in steps])
        averages = np.array([(gradients[mode, step, 1] + gradients[mode, step, -1])/2
                             for step in steps])
        return np.linalg.solve(weights, averages)[0] - gradients[0, 0., 0]
    gradient_delta = gradient_limit(15, (.08, .16, .24))
    np.testing.assert_allclose(gradient_delta, data["delta_gradient_hartree_bohr"], atol=1e-13, rtol=0)
    gradient_independent = max(float(np.max(np.abs(
        gradient_limit(mode, (.08, .16)) - gradient_delta))) for mode in (1, 2))
    return {
        "source": str(source.relative_to(ROOT)),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "independent_limit_disagreement_cm": independent,
        "independent_gradient_limit_disagreement_hartree_bohr": gradient_independent,
        "note": "Saved analytic E/G/H are unchanged. Independently extrapolated limits are used only as centres of the even finite differences.",
    }


def _root_vectors(result, common_states: tuple) -> np.ndarray:
    positions = {state: i for i, state in enumerate(common_states)}
    vectors = np.zeros((len(common_states), len(result.states)))
    for j, state in enumerate(result.states):
        vectors[positions[state], j] = 1
    for block in result.blocks:
        rows = [positions[result.states[i]] for i in block["indices"]]
        for position, index in enumerate(block["indices"]):
            vectors[:, index] = 0
            vectors[rows, index] = block["eigenvectors"][:, block["basis_to_root"][position]]
    return vectors


def matched_fundamentals(reference, fitted, data: dict[str, np.ndarray]) -> tuple[list, float]:
    """Compare state character after aligning the signs of the harmonic modes.

    This diagnostic requires almost coincident harmonic bases. It does not
    approximate a finite rotation between substantially different mode sets.
    """
    qm_modes = np.linalg.eigh(data["QM_F2"])[1]
    zaff_modes = np.linalg.eigh(data["ZAFF_F2"])[1]
    overlap = np.diag(qm_modes.T @ zaff_modes)
    minimum = float(np.min(overlap**2))
    if minimum < 0.999:
        raise ValueError("harmonic bases require a full state-basis transformation")
    common = tuple(sorted(set(reference.states) | set(fitted.states)))
    signs = np.prod(np.sign(overlap)[None, :] ** np.asarray(common), axis=1)
    weights = np.abs(_root_vectors(reference, common).T @
                     (signs[:, None] * _root_vectors(fitted, common)))**2
    rows, columns = linear_sum_assignment(-weights)
    assignment = dict(zip(rows, columns))
    bands = []
    for mode in range(1, len(overlap)):  # the excluded LAM is evaluated separately
        state = tuple(int(i == mode) for i in range(len(overlap)))
        i = reference.states.index(state)
        j = assignment[i]
        bands.append({
            "mode_one_based": mode + 1,
            "qm_cm": float(reference.energies_cm[i]),
            "zaff_cm": float(fitted.energies_cm[j]),
            "difference_cm": float(fitted.energies_cm[j] - reference.energies_cm[i]),
            "squared_state_overlap": float(weights[i, j]),
            "same_fundamental_assignment": fitted.states[j] == state,
        })
    return bands, minimum


def run(bundle: Path = DEFAULT_INPUT) -> dict:
    with np.load(bundle, allow_pickle=False) as saved:
        data = {key: saved[key] for key in saved}
    check = reference_limit_check(data)
    n = len(data["QM_F2"])
    results = {}
    for label, source, quartic in (
        ("raw_reference", "QM", data["QM_F4_raw"]),
        ("consistent_reference", "QM", data["QM_F4_raw"] + data["correction_f4"]),
        ("fitted", "ZAFF", data["ZAFF_F4"]),
    ):
        field = SonicVPT2Input(
            data[f"{source}_F2"],
            data["QM_F3_raw"] if label == "raw_reference" else data[f"{source}_F3"], quartic,
            np.eye(n), np.zeros((n,) * 3), data["metric_second"], 0.0,
            quartic_coverage="semidiagonal",
        )
        results[label] = solve_sonic_gvpt2(
            field, max_quanta=2, max_states=500, resonance_policy="fermi_auto",
            fermi_basis_policy="tars_auto", polyad_excluded_modes=(0,),
        )
    bands, harmonic_overlap = matched_fundamentals(
        results["consistent_reference"], results["fitted"], data,
    )
    torsion = {}
    for label, key in (("qm", "qm_stationary_potential_cm"), ("zaff", "potential_cm")):
        dvr = solve_periodic_torsion_dvr(data[key], data["inertia_amu_bohr2"])
        torsion[f"{label}_levels_cm"] = (dvr.energies_cm - dvr.energies_cm[0]).tolist()
    torsion["gap_difference_cm"] = torsion["zaff_levels_cm"][1] - torsion["qm_levels_cm"][1]
    torsion["scope"] = "Same QM relaxed path and inertia; ZAFF has not been relaxed. No bath zero-point correction or LAM/SAM coupled result is claimed."
    torsion["maximum_path_energy_error_cm"] = float(np.max(np.abs(
        data["potential_cm"] - data["qm_stationary_potential_cm"])))
    return {
        "schema": "matrix.architect.glycine_spectral_audit.v1",
        "status": "NOT_CERTIFIED",
        "bundle_sha256": hashlib.sha256(bundle.read_bytes()).hexdigest(),
        "qm_level": "B3LYP-D3BJ/6-31G(d)",
        "population_source": "Frozen PCS2 diagnostic, not the default PBE0/def2-SVP population step",
        "no_new_qm": True,
        "reference_check": check,
        "minimum_harmonic_overlap_squared": harmonic_overlap,
        "sam_frequency_maximum_error_cm": max(abs(b["difference_cm"]) for b in bands),
        "sam_frequency_mean_absolute_error_cm": float(np.mean([abs(b["difference_cm"]) for b in bands])),
        "raw_reference_mode2_cm": float(results["raw_reference"].fundamentals_cm[1]),
        "consistent_reference_mode2_cm": float(results["consistent_reference"].fundamentals_cm[1]),
        "bands": bands,
        "torsion_dvr": torsion,
        "comparison_scope": "Potential terms containing mode 1 are excluded from the SAM diagnostic in both fields. The same analytic Cartesian Coriolis tensor is included. This is not the full coupled LAM/SAM spectrum.",
        "fit_scope": "Hessian-assisted development candidate, with both saved C-C and C-N scans. Point E/G/H determine coefficients; spectral comparisons influenced development. This is not an independent prediction test or validation of the E/G-only protocol.",
        "free_coefficient_count": len(data["coefficients"]),
        "remaining": ["Freeze an E/G-only selection without anharmonic reference data", "Low-mode spectral residuals in this diagnostic", "Joint LAM/SAM calculation", "Term reduction and complete-field certification"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run(args.bundle)
    text = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(text)
    print(text)
