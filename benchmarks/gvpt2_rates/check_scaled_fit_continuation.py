"""Check a continued fit on the last two acquired supports at the final parameters.

Uses the existing support history; no external-state enumeration is repeated.
"""

import argparse
import hashlib
import json
import pickle
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits

CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in sorted((CODE / "packages").glob("*/src"))]


def check(base):
    out = base / "final_refit"
    summary = json.loads((out / "fit_summary.json").read_text())
    req = summary["request"]
    best = summary["selected"]
    ev = pickle.loads(Path(req["compiled_evaluator"]).read_bytes())
    theta = np.asarray(best["log_frequency_scales"])
    previous_fit = json.loads((base / "fit_summary.json").read_text())["selected"]
    theta_before = np.asarray(previous_fit["log_frequency_scales"])
    seed = json.loads((base / "assignment_seed.json").read_text())
    mapping = np.asarray(seed["mode_map_base_to_fitted_zero_based"])
    closure = json.loads((base / "qualification/connected_closure_checkpoint.json").read_text())
    initial = json.loads((base / "qualification/connected_native_reference.json").read_text())
    if not closure["result"]["converged"]:
        raise ValueError("parent support qualification is not converged")
    native_states = {tuple(initial["states"][i]) for b in initial["blocks"] for i in b["indices"]}
    for history in closure["history"][:-2]:
        for addition in history["operator_family_expansion"]:
            native_states.add(tuple(addition["partner"]))
            native_states.update(map(tuple, addition["translated_additions"]))
    if len(native_states) != closure["history"][-2]["states"]:
        raise ValueError("cannot reconstruct penultimate acquired support exactly")
    reduced = {tuple(np.asarray(s)[mapping]) for s in native_states}
    chars = np.asarray([np.sign(np.diag(a)) for a in ev.modal_actions])
    signatures = np.prod(chars[None, :, :] ** ev.occupations[:, None, :], axis=2)
    sectors = [
        np.flatnonzero(np.all(signatures == s, axis=1)) for s in np.unique(signatures, axis=0)
    ]
    targets = sorted({tuple(s) for o in req["observations"] for s in o["states"]})
    positions = [ev.states.index(t) for t in targets]
    A = np.zeros((len(req["observations"]), len(targets)))
    for i, o in enumerate(req["observations"]):
        for s, w in zip(o["states"], o["coefficients"]):
            A[i, targets.index(tuple(s))] += w
    h, diagnostics = ev.matrix(theta)
    full_energies = np.empty(len(targets))
    reduced_energies = np.empty(len(targets))
    level_j = np.zeros((len(targets), len(req["active_modes_zero_based"])))
    level_j_half = np.zeros_like(level_j)
    eigen = []
    for ix in sectors:
        eigen.append(eigh(h[np.ix_(ix, ix)], check_finite=False))
    overlaps = []
    for si, ix in enumerate(sectors):
        local = [j for j, pos in enumerate(positions) if pos in ix]
        if not local:
            continue
        roots = [best["ranks"][str(j)] for j in local]
        values, vectors = eigen[si]
        sub = np.asarray([k for k, i in enumerate(ix) if ev.states[i] in reduced])
        vv, cc = eigh(h[np.ix_(ix[sub], ix[sub])], check_finite=False)
        weights = abs(vectors[np.ix_(sub, roots)].conj().T @ cc) ** 2
        rr, cols = linear_sum_assignment(-weights)
        for row, col in zip(rr, cols):
            j = local[row]
            full_energies[j] = values[roots[row]]
            reduced_energies[j] = vv[col]
            overlaps.append(float(weights[row, col]))
    for k, mode in enumerate(req["active_modes_zero_based"]):
        for step, jac in [
            (req["jacobian_step"], level_j),
            (req["jacobian_step"] / 2, level_j_half),
        ]:
            delta = np.zeros(ev.n)
            delta[mode] = step
            hp, dp = ev.matrix(theta + delta)
            hm, dm = ev.matrix(theta - delta)
            if (
                dp["resonance_signature"] != diagnostics["resonance_signature"]
                or dm["resonance_signature"] != diagnostics["resonance_signature"]
            ):
                raise ValueError("final Jacobian crosses a resonance-policy boundary")
            derivative = (hp - hm) / (2 * step)
            for si, ix in enumerate(sectors):
                for j, pos in enumerate(positions):
                    if pos in ix:
                        v = eigen[si][1][:, best["ranks"][str(j)]]
                        jac[j, k] = float(np.real(v.conj() @ derivative[np.ix_(ix, ix)] @ v))
    pred = A @ full_energies
    saved = np.asarray([o["predicted_cm"] for o in best["observations"]])
    change = A @ (full_energies - reduced_energies)
    jac = A @ level_j
    half = A @ level_j_half
    tolerance = req["fixed_support_tolerance_cm"]
    report = dict(
        full_states=len(ev.states),
        nested_states=len(reduced),
        maximum_nested_support_change_cm=float(np.max(abs(change))),
        nested_support_changes_cm=change.tolist(),
        minimum_nested_target_overlap=min(overlaps),
        maximum_saved_prediction_difference_cm=float(np.max(abs(pred - saved))),
        jacobian_half_step_relative_difference=float(
            np.linalg.norm(jac - half) / np.linalg.norm(half)
        ),
        maximum_saved_jacobian_difference=float(np.max(abs(jac - np.asarray(best["jacobian"])))),
        maximum_log_scale_change_since_external_qualification=float(
            np.max(abs(theta - theta_before))
        ),
        normalized_gradient=best["normalized_gradient"],
        field_sha256=hashlib.sha256((out / "dual_level_field.npz").read_bytes()).hexdigest(),
        external_qualification=str(base / "qualification/comparison.json"),
        scope="External acquisition qualified at the parent fit. Final parameters checked on the last two acquired supports; external enumeration not repeated.",
    )
    report["accepted"] = bool(
        report["maximum_nested_support_change_cm"] < tolerance
        and report["maximum_saved_prediction_difference_cm"] < 1e-7
        and report["jacobian_half_step_relative_difference"] < 1e-5
        and report["normalized_gradient"] < 1e-5
    )
    (out / "final_checks.json").write_text(json.dumps(report, indent=2) + "\n")
    if not report["accepted"]:
        raise ValueError(f"continued fit not qualified: {report}")
    summary["status"] = (
        "conditional four-factor fit completed; nested support and local Jacobian qualified"
    )
    summary["final_checks"] = report
    (out / "fit_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-directory", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=2, user_api="blas"):
        check(args.fit_directory)
