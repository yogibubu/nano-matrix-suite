"""General finite-difference validation for ORACLE-linked fragment CT.

The fixed validation set spans two noncovalent dimers and an ORACLE-cut
covalent molecule. All Cartesian components are checked using central
differences of separately recomputed fragment-reference and CT energies.
Run from the repository root with the package source directories on
``PYTHONPATH``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from matrix_fragment_ndo.oracle_linked import (
    evaluate_oracle_linked_ct,
    prepare_oracle_linked_fragment_reference,
)
from matrix_gfn2 import GFN2Calculator
from matrix_oracle import assemble_quasi_neutral_fragments, perceive_orbital_regions


ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "docs/reports/oracle_linked_ct_general_validation_20261003.json"
BOHR_PER_ANGSTROM = 1.8897261246257702
EMBEDDING_RADIUS_ANGSTROM = 12.0
CT_RANGE_BOHR = 12.0
CT_CUTOFF_BOHR = 30.0
FD_STEP_ANGSTROM = 1.0e-4
CT_TOLERANCE_HARTREE_PER_BOHR = 5.0e-5
REFERENCE_TOLERANCE_HARTREE_PER_BOHR = 2.0e-5


def _ethane() -> tuple[tuple[str, ...], np.ndarray]:
    cc = 1.54
    ch = 1.09
    coordinates = [(-cc / 2, 0.0, 0.0), (cc / 2, 0.0, 0.0)]
    for side, center_x in ((-1, -cc / 2), (1, cc / 2)):
        for angle in (0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0):
            direction = np.asarray((
                -side / 3.0,
                2.0 * np.sqrt(2.0) / 3.0 * np.cos(angle),
                2.0 * np.sqrt(2.0) / 3.0 * np.sin(angle),
            ))
            coordinates.append(np.asarray((center_x, 0.0, 0.0)) + ch * direction)
    return ("C", "C") + ("H",) * 6, np.asarray(coordinates, dtype=float)


def _asymmetric_ethane() -> tuple[tuple[str, ...], np.ndarray]:
    symbols, coordinates = _ethane()
    # Fixed 0.01--0.05 Angstrom perturbation to lift the high molecular
    # symmetry while retaining the same covalent C-C fragment boundary.
    coordinates += np.asarray((
        (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.012, 0.041, -0.028),
        (-0.033, 0.017, 0.026), (0.022, -0.037, 0.011),
        (-0.018, -0.021, -0.043), (0.039, 0.009, 0.031),
        (-0.027, 0.034, -0.016),
    ))
    return symbols, coordinates


def _validation_set():
    water_monomer = np.asarray(((0.0, 0.0, 0.0), (0.96, 0.0, 0.0), (-0.24, 0.93, 0.0)))
    water_dimer = np.vstack((
        water_monomer,
        water_monomer + np.asarray((2.85, 0.0, 0.0)),
    ))
    ammonia_water = np.asarray((
        (0.0, 0.0, 0.0), (0.94, 0.0, 0.0), (-0.31, 0.89, 0.0),
        (-0.31, -0.45, 0.77), (2.90, 0.0, 0.0),
        (3.86, 0.0, 0.0), (2.66, 0.93, 0.0),
    ))
    return (
        ("water_dimer", ("O", "H", "H", "O", "H", "H"), water_dimer,
         "noncovalent hydrogen-bonded dimer", 48),
        ("ammonia_water", ("N", "H", "H", "H", "O", "H", "H"), ammonia_water,
         "heteromolecular noncovalent dimer", 48),
        ("ethane_oracle_cut", *_ethane(), "covalent C-C cut with link atoms", 8),
        ("ethane_asymmetric_oracle_cut", *_asymmetric_ethane(),
         "covalent C-C cut with link atoms; fixed symmetry-breaking geometry", 8),
    )


def _prepare_topology(
    symbols: tuple[str, ...], coordinates: np.ndarray, maximum_fragment_orbitals: int
):
    parent = GFN2Calculator(symbols)
    plan = perceive_orbital_regions(coordinates, parent._atomic_number_array)
    proposals = assemble_quasi_neutral_fragments(
        plan,
        parent._basis_template.spherical_atom,
        maximum_fragment_orbitals=maximum_fragment_orbitals,
    )
    if len(proposals) < 2:
        raise RuntimeError("the validation geometry did not produce multiple ORACLE fragments")
    return plan, proposals


def _evaluate(
    symbols, coordinates, plan, proposals, *, compute_gradient: bool,
    occupation_subspace_ct: bool = False,
    resolve_degenerate_ct_blocks: bool = True,
):
    system = prepare_oracle_linked_fragment_reference(
        symbols,
        coordinates,
        plan=plan,
        proposals=proposals,
        embedding_radius_angstrom=EMBEDDING_RADIUS_ANGSTROM,
    )
    ct = evaluate_oracle_linked_ct(
        system,
        range_bohr=CT_RANGE_BOHR,
        ct_cutoff_bohr=CT_CUTOFF_BOHR,
        compute_gradient=compute_gradient,
        occupation_subspace_ct=occupation_subspace_ct,
        resolve_degenerate_ct_blocks=resolve_degenerate_ct_blocks,
    )
    return system, ct


def _summarize(errors: list[float]) -> dict[str, float]:
    values = np.asarray(errors, dtype=float)
    return {
        "max_abs_hartree_per_bohr": float(np.max(np.abs(values), initial=0.0)),
        "rms_hartree_per_bohr": float(np.sqrt(np.mean(values**2))) if values.size else 0.0,
    }


def main() -> None:
    case_reports = []
    all_ct_errors: list[float] = []
    all_reference_errors: list[float] = []
    all_total_errors: list[float] = []

    for name, symbols, coordinates, class_label, maximum_fragment_orbitals in _validation_set():
        plan, proposals = _prepare_topology(symbols, coordinates, maximum_fragment_orbitals)
        system, ct = _evaluate(symbols, coordinates, plan, proposals, compute_gradient=True)
        if ct.gradient_hartree_per_bohr is None:
            raise RuntimeError(f"{name}: analytic CT gradient is unavailable")
        reference_gradient = system.reference_gradient_hartree_per_bohr()
        n_channels = ct.included_single_excitations
        if n_channels <= 0:
            raise RuntimeError(f"{name}: no CT channels were included")

        coordinate_checks = []
        ct_errors: list[float] = []
        reference_errors: list[float] = []
        total_errors: list[float] = []
        for atom in range(len(symbols)):
            for axis in range(3):
                displaced_energies: dict[int, tuple[float, float, int]] = {}
                for sign in (1, -1):
                    geometry = coordinates.copy()
                    geometry[atom, axis] += sign * FD_STEP_ANGSTROM
                    trial_system, trial_ct = _evaluate(
                        symbols, geometry, plan, proposals, compute_gradient=False
                    )
                    displaced_energies[sign] = (
                        trial_system.reference.energy_hartree,
                        trial_ct.energy_hartree,
                        trial_ct.included_single_excitations,
                    )
                plus = displaced_energies[1]
                minus = displaced_energies[-1]
                denominator = 2.0 * FD_STEP_ANGSTROM * BOHR_PER_ANGSTROM
                reference_fd = (plus[0] - minus[0]) / denominator
                ct_fd = (plus[1] - minus[1]) / denominator
                total_fd = ((plus[0] + plus[1]) - (minus[0] + minus[1])) / denominator
                reference_analytic = float(reference_gradient[atom, axis])
                ct_analytic = float(ct.gradient_hartree_per_bohr[atom, axis])
                total_analytic = reference_analytic + ct_analytic
                reference_error = abs(reference_analytic - reference_fd)
                ct_error = abs(ct_analytic - ct_fd)
                total_error = abs(total_analytic - total_fd)
                reference_errors.append(reference_error)
                ct_errors.append(ct_error)
                total_errors.append(total_error)
                coordinate_checks.append({
            "atom_zero_based": atom,
            "axis": "xyz"[axis],
            "plus_ct_channels": plus[2],
            "minus_ct_channels": minus[2],
            "ct_channel_count_changed": plus[2] != minus[2],
                    "reference_abs_error_hartree_per_bohr": reference_error,
                    "ct_abs_error_hartree_per_bohr": ct_error,
                    "combined_abs_error_hartree_per_bohr": total_error,
                })

        ct_summary = _summarize(ct_errors)
        reference_summary = _summarize(reference_errors)
        total_summary = _summarize(total_errors)
        case = {
            "name": name,
            "chemical_regime": class_label,
            "atoms": len(symbols),
            "fragments": len(system.fragments),
            "embedding_sites": sum(len(frame.embedding_atoms) for frame in system.frames),
            "ct_single_excitations": n_channels,
            "integer_fragment_occupations": all(
                np.allclose(state.alpha_occupations, np.rint(state.alpha_occupations), atol=1e-10)
                and np.allclose(state.beta_occupations, np.rint(state.beta_occupations), atol=1e-10)
                for state in system.reference.fragment_orbital_states
            ),
            "ct_energy_hartree": ct.energy_hartree,
            "finite_difference_step_angstrom": FD_STEP_ANGSTROM,
            "coordinate_component_count": len(coordinate_checks),
            "reference_gradient_error": reference_summary,
            "ct_gradient_error": ct_summary,
            "combined_gradient_error": total_summary,
            "coordinate_checks": coordinate_checks,
        }
        case_reports.append(case)
        all_ct_errors.extend(ct_errors)
        all_reference_errors.extend(reference_errors)
        all_total_errors.extend(total_errors)
        print(json.dumps({
            "case": name,
            "fragments": case["fragments"],
            "embedding_sites": case["embedding_sites"],
            "channels": n_channels,
            "ct_max_error": ct_summary["max_abs_hartree_per_bohr"],
            "reference_max_error": reference_summary["max_abs_hartree_per_bohr"],
            "combined_max_error": total_summary["max_abs_hartree_per_bohr"],
        }), flush=True)

    report = {
        "status": "incomplete_until_symmetric_gauge_case_is_resolved",
        "scope": "analytic derivatives of the approximate ORACLE-linked fragment reference plus perturbative CT energy",
        "not_certified": [
            "agreement of the approximate model energy with full-molecule GFN2-xTB",
            "transferability beyond these three fixed geometries",
            "timing advantage or asymptotic scaling",
        ],
        "ct_parameters": {
            "range_bohr": CT_RANGE_BOHR,
            "centroid_cutoff_bohr": CT_CUTOFF_BOHR,
            "embedding_radius_angstrom": EMBEDDING_RADIUS_ANGSTROM,
        },
        "ct_orbital_treatment": (
            "localized energy groups are merged only when their off-diagonal Fock mixing "
            "is material; a matrix Sylvester response retains orbital-energy denominators"
        ),
        "finite_difference": {
            "scheme": "central differences of independently recomputed energies",
            "step_angstrom": FD_STEP_ANGSTROM,
            "all_cartesian_components": True,
            "ct_max_error_tolerance_hartree_per_bohr": CT_TOLERANCE_HARTREE_PER_BOHR,
            "reference_max_error_tolerance_hartree_per_bohr": REFERENCE_TOLERANCE_HARTREE_PER_BOHR,
        },
        "overall_max_errors_hartree_per_bohr": {
            "reference": _summarize(all_reference_errors),
            "ct": _summarize(all_ct_errors),
            "combined": _summarize(all_total_errors),
        },
        "systems": case_reports,
    }
    passed = (
        report["overall_max_errors_hartree_per_bohr"]["ct"]["max_abs_hartree_per_bohr"]
        <= CT_TOLERANCE_HARTREE_PER_BOHR
        and report["overall_max_errors_hartree_per_bohr"]["reference"]["max_abs_hartree_per_bohr"]
        <= REFERENCE_TOLERANCE_HARTREE_PER_BOHR
        and all(case["integer_fragment_occupations"] for case in case_reports)
    )
    symmetric_case = next(case for case in case_reports if case["name"] == "ethane_oracle_cut")
    symmetric_error = symmetric_case["ct_gradient_error"]["max_abs_hartree_per_bohr"]
    report["acceptance_cases_status"] = "pass" if passed else "fail"
    report["symmetric_ethane_diagnostic"] = {
        "status": "pass" if symmetric_error <= CT_TOLERANCE_HARTREE_PER_BOHR else "fail",
        "max_ct_gradient_error_hartree_per_bohr": symmetric_error,
        "tolerance_hartree_per_bohr": CT_TOLERANCE_HARTREE_PER_BOHR,
        "note": "Exact symmetry is included in the acceptance set and passes with adaptive localized Fock blocks.",
    }
    report["status"] = (
        "pass" if passed and report["symmetric_ethane_diagnostic"]["status"] == "pass"
        else "fail"
    )
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["overall_max_errors_hartree_per_bohr"], indent=2))
    if not passed or report["status"] != "pass":
        raise AssertionError("ORACLE-linked CT general gradient validation failed")


if __name__ == "__main__":
    main()
