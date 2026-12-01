#!/usr/bin/env python3
"""Check the adaptive virtual controller on contracts and saved HF/DFT references.

Run on Mac Studio. Contract tests use an explicitly synthetic solver; molecular
checks use the unchanged Ohno operator and independently expanded full-space
state overlaps. No new SCF or backend two-electron integrals are needed.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import platform
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
for package in ("matrix-numerics", "matrix-gfn2"):
    sys.path.insert(0, str(ROOT / "packages" / package / "src"))

import numpy as np
from scipy.optimize import linear_sum_assignment

from matrix_gfn2 import (
    ImportedTDAReference, ImportedTDASelection, ImportedTDAResult,
    OhnoTDAParameters, imported_ohno_tda, TDAVirtualConvergencePolicy,
    converge_imported_ohno_tda,
)
from matrix_gfn2.sf_tda import HARTREE_TO_EV as EV


def write_json(path, document):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(document, indent=2, allow_nan=False,
        default=lambda item: item.tolist() if isinstance(item, np.ndarray) else item.item()) + "\n")
    temporary.replace(path)


def contract_checks():
    energies = np.array([-.5, -.2, -.1, 0., .1, .2])
    reference = ImportedTDAReference("synthetic-controller", np.array([2]), np.zeros((1, 3)),
        np.zeros(6, dtype=int), np.eye(6), np.diag(energies), np.eye(6), energies,
        np.array([2., 0., 0., 0., 0., 0.]), np.zeros((3, 6, 6)))
    params = OhnoTDAParameters(.2, extent_exchange_damping=0)
    base = TDAVirtualConvergencePolicy(windows_ev=(9., 12., 15., 18.), candidate_buffer=1,
        candidate_root_limit=5, full_space_fallback=False, confirmation_factor=1.2)

    def fake_solver(kind):
        def solve(ref, *, parameters, selection, roots, **kwargs):
            virtual = np.flatnonzero(ref.occupations < 1)
            virtual = virtual[ref.orbital_energies_hartree[virtual] <= -.5 + selection.virtual_window_ev / EV]
            nv = len(virtual)
            count = min(roots, nv)
            amplitudes = np.eye(nv)[:count]
            level = 1. + .001 * (nv - 1)
            strength = .1
            if kind == "energy_guard" and nv >= 4:
                level += .2
            if kind == "intensity_guard" and nv >= 4:
                strength = .2
            e = np.r_[level, np.arange(1, count) + 10.] / EV
            f = np.full(count, strength)
            if kind == "ambiguous" and nv >= 2:
                amplitudes[:2] = 0
                amplitudes[0, :2] = np.array([1., 1.]) / np.sqrt(2)
                if count > 1:
                    amplitudes[1, :2] = np.array([1., -1.]) / np.sqrt(2)
            if kind == "crossing":
                e = np.r_[2., 3., np.arange(2, count) + 10.][:count] / EV
                if nv >= 3:
                    amplitudes[:2] = amplitudes[[1, 0]]
                    e[:2] = np.array([1.9, 2.]) / EV
            return ImportedTDAResult(ref.model_id, parameters, selection, e, amplitudes,
                np.zeros(nv, dtype=int), virtual, virtual, 5 - nv, np.zeros(count), kind != "unconverged",
                "synthetic-controller-contract", np.zeros((count, 3)) if ref.dipole_ao is not None else None,
                f if ref.dipole_ao is not None else None)
        return solve

    def run(kind="stable", policy=base, ref=reference, target_roots=None):
        with patch("matrix_gfn2.tda_virtual_convergence.imported_ohno_tda", side_effect=fake_solver(kind)) as mocked:
            result = converge_imported_ohno_tda(ref, parameters=params, policy=policy, roots=1,
                                               target_roots=target_roots)
        return result, mocked.call_count

    stable, _ = run()
    repeat, calls = run(policy=replace(base, windows_ev=(9., 9.1, 9.2)))
    failed_energy, _ = run("energy_guard")
    failed_intensity, _ = run("intensity_guard")
    ambiguous, _ = run("ambiguous", replace(base, full_space_fallback=True))
    budget, _ = run(policy=replace(base, maximum_virtuals=2))
    empty, _ = run(policy=replace(base, windows_ev=(1., 9., 12., 15., 18.)))
    crossing, _ = run("crossing", replace(base, windows_ev=(12., 15., 18., 21.)), target_roots=(1,))
    lowest, _ = run("crossing", replace(base, windows_ev=(12., 15., 18., 21.)))
    missing_dipoles = False
    try:
        run(ref=replace(reference, dipole_ao=None))
    except ValueError:
        missing_dipoles = True
    energy_only, _ = run(policy=replace(base, check_oscillator_strengths=False),
                         ref=replace(reference, dipole_ao=None))
    unconverged, _ = run("unconverged")
    with patch("matrix_gfn2.tda_virtual_convergence.imported_ohno_tda", side_effect=RuntimeError("synthetic failure")):
        failure = converge_imported_ohno_tda(reference, parameters=params, policy=base, roots=1)
    checks = {
        "stable_requires_larger_confirmation": stable.converged and stable.reason == "confirmed_window_stability"
            and len(stable.history) == 4 and stable.history[-1].virtual_count == 4,
        "unchanged_spaces_do_not_count": not repeat.converged and calls == 1
            and sum(s.status == "unchanged_virtual_space" for s in repeat.history) == 2,
        "energy_plateau_guard_rejects": not failed_energy.converged
            and failed_energy.history[-1].status == "confirmation_failed",
        "intensity_guard_rejects": not failed_intensity.converged
            and failed_intensity.history[-1].status == "confirmation_failed",
        "ambiguous_full_space_rejects": not ambiguous.converged
            and ambiguous.reason == "full_space_tracking_unresolved",
        "budget_is_not_convergence": not budget.converged and budget.reason == "virtual_budget_exhausted",
        "empty_windows_are_skipped": empty.converged and empty.history[0].status == "empty_virtual_space",
        "fixed_state_survives_crossing": crossing.converged and crossing.target_roots == (2,),
        "lowest_set_restart_on_crossing": lowest.converged
            and any(s.status == "lowest_set_changed" for s in lowest.history),
        "missing_dipoles_explicit": missing_dipoles,
        "energy_only_explicit": energy_only.converged and energy_only.oscillator_strengths is None,
        "solver_failure_is_not_convergence": not failure.converged and failure.reason == "eigensolver_failure",
        "unconverged_solver_recorded": not unconverged.converged
            and unconverged.history[-1].status == "eigensolver_not_converged",
        "history_arrays_readonly": not stable.history[-1].energies_ev.flags.writeable,
    }
    return {"checks": checks, "passed": bool(all(checks.values())),
            "note": "Synthetic solver tests exercise controller decisions, not the Ohno physics."}


def expanded(result, indices, nmo):
    out = np.zeros((len(indices), nmo, nmo))
    out[:, result.occupied_orbitals, result.virtual_orbitals] = result.amplitudes[indices]
    return out.reshape(len(indices), -1)


def evaluate(reference, full, *, roots, seed_roots=None, expected_full_roots=None):
    policy = TDAVirtualConvergencePolicy()
    result = converge_imported_ohno_tda(reference,
        parameters=OhnoTDAParameters(0 if "/PBE/" in reference.model_id else .2, extent_exchange_damping=0),
        policy=policy, roots=roots, target_roots=seed_roots, maximum_subspace=160)
    record = {"mode": result.mode, "seed_roots": seed_roots, "requested_roots": roots,
              "converged": result.converged, "reason": result.reason,
              "target_roots": result.target_roots, "history": [asdict(s) for s in result.history],
              "policy": asdict(policy), "validated_against_full": False}
    current = result.candidate_result
    if current is None or not result.target_roots:
        return record
    indices = np.asarray(result.target_roots) - 1
    old = expanded(current, indices, reference.coefficients.shape[1])
    new = expanded(full, np.arange(len(full.amplitudes)), reference.coefficients.shape[1])
    scores = np.abs(old @ new.T)
    rows, cols = linear_sum_assignment(-scores)
    matches = []
    for i, j in zip(rows, cols):
        delta = float((current.excitation_energies_hartree[indices[i]] - full.excitation_energies_hartree[j]) * EV)
        df = float(current.oscillator_strengths[indices[i]] - full.oscillator_strengths[j])
        margin = float(scores[i, j] - np.max(np.delete(scores[i], j), initial=0))
        matches.append({"target": int(i + 1), "candidate_root": int(indices[i] + 1), "full_root": int(j + 1),
                        "overlap": float(scores[i, j]), "margin": margin,
                        "energy_error_ev": delta, "strength_error": df,
                        "within_tolerances": bool(abs(delta) <= policy.energy_tolerance_ev
                            and abs(df) <= policy.strength_absolute_tolerance
                                + policy.strength_relative_tolerance * max(
                                    abs(current.oscillator_strengths[indices[i]]), abs(full.oscillator_strengths[j]))
                            and scores[i, j] >= policy.minimum_overlap and margin >= policy.minimum_margin)})
    expected = tuple(range(1, roots + 1)) if expected_full_roots is None else expected_full_roots
    found = tuple(m["full_root"] for m in matches)
    identity_ok = set(found) == set(expected) if seed_roots is None else found == expected
    record.update(final_virtual_count=len(current.retained_virtual_orbitals),
        full_virtual_count=len(full.retained_virtual_orbitals), matches_to_full=matches,
        max_residual_hartree=float(np.max(current.residual_norms_hartree)),
        final_energies_ev=(result.excitation_energies_hartree * EV).tolist(),
        final_oscillator_strengths=result.oscillator_strengths.tolist(),
        validated_against_full=bool(result.converged and identity_ok
            and len(matches) == roots and all(m["within_tolerances"] for m in matches)))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    source = (Path(__file__), ROOT / "packages/matrix-gfn2/src/matrix_gfn2/tda_virtual_convergence.py",
              ROOT / "packages/matrix-gfn2/src/matrix_gfn2/imported_tda.py")
    document = {"host": platform.node(), "python": sys.version,
        "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source},
        "contract_tests": contract_checks(), "cases": [], "errors": []}
    for system, method in (("formaldehyde", "b3lyp"), ("formaldehyde", "pbe"),
                            ("ethylene", "b3lyp"), ("acrolein", "b3lyp"), ("aminobenzonitrile", "b3lyp")):
        name = f"{system}_{method}"
        try:
            ref_path = args.references / name / "reference.npz"
            ref = ImportedTDAReference.from_npz(ref_path)
            params = OhnoTDAParameters(0 if method == "pbe" else .2, extent_exchange_damping=0)
            full = imported_ohno_tda(ref, parameters=params, selection=ImportedTDASelection(2000),
                                     roots=24, maximum_subspace=160, maximum_iterations=500,
                                     tolerance_hartree=1e-9)
            if not full.converged or full.discarded_virtual_count:
                raise RuntimeError("full-space validation reference is incomplete or not converged")
            case = {"reference": name, "reference_sha256": hashlib.sha256(ref_path.read_bytes()).hexdigest(),
                    "lowest_six": evaluate(ref, full, roots=6)}
            if method == "b3lyp" and system in {"formaldehyde", "ethylene", "acrolein"}:
                seed, expected = ((8,), (5,)) if system == "ethylene" else ((1,), (1,))
                case["valence_state"] = evaluate(ref, full, roots=1, seed_roots=seed, expected_full_roots=expected)
            document["cases"].append(case)
            print(json.dumps({"reference": name, "converged": case["lowest_six"]["converged"],
                "reason": case["lowest_six"]["reason"], "validated": case["lowest_six"]["validated_against_full"]}), flush=True)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            document["errors"].append({"reference": name, "type": type(exc).__name__, "message": str(exc)})
        write_json(args.output / "qualification.json", document)
    passed = document["contract_tests"]["passed"] and not document["errors"] and all(
        mode["validated_against_full"] for case in document["cases"]
        for key, mode in case.items() if key in {"lowest_six", "valence_state"})
    document["passed"] = bool(passed)
    write_json(args.output / "qualification.json", document)
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
