"""Fit coherent PES scaling factors using a precontracted native operator.

The JSON request supplies mode groups, observations and optional covariance;
no mode identifiers or molecule-specific corrections are built into the tool.
"""

import argparse
import hashlib
import json
import pickle
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import least_squares, linear_sum_assignment
from threadpoolctl import threadpool_limits

CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in sorted((CODE / "packages").glob("*/src"))]
from matrix_trinity.targeted_polyads import _decode
from matrix_numerics.least_squares import CovarianceWhitening, svd_covariance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args()
    request = json.loads(args.request.read_text())
    out = Path(request["output"])
    out.mkdir(exist_ok=True, parents=True)
    compiled = Path(request["compiled_evaluator"])
    checks = json.loads(compiled.with_name("initial_matrix_checks.json").read_text())
    module = CODE / "packages/matrix-trinity/src/matrix_trinity/scaled_field_fit.py"
    if hashlib.sha256(module.read_bytes()).hexdigest() != checks["code_sha256"]:
        raise ValueError("compiled evaluator code changed; rebuild contractions")
    ev = pickle.loads(compiled.read_bytes())
    reference = json.loads(Path(request["reference"]).read_text(), object_hook=_decode)
    states = ev.states
    positions = {s: i for i, s in enumerate(states)}
    observations = request["observations"]
    targets = sorted({tuple(s) for row in observations for s in row["states"]})
    target_indices = [positions[s] for s in targets]
    A = np.zeros((len(observations), len(targets)))
    for i, row in enumerate(observations):
        for s, w in zip(row["states"], row["coefficients"]):
            A[i, targets.index(tuple(s))] += w
    measured = np.array([row["value_cm"] for row in observations])
    sigma = np.array([row.get("sigma_cm", 1.0) for row in observations])
    whitener = CovarianceWhitening(
        sigma, np.asarray(request["covariance_cm2"]) if "covariance_cm2" in request else None
    )
    anchor = np.zeros((len(states), len(targets)))
    for j, idx in enumerate(target_indices):
        block = next((b for b in reference["blocks"] if idx in b["indices"]), None)
        if block is None:
            anchor[idx, j] = 1.0
        else:
            anchor[np.asarray(block["indices"]), j] = np.asarray(block["eigenvectors"])[
                :, block["basis_to_root"][block["indices"].index(idx)]
            ].real
    # Exact character sectors prevent mixing of distinct symmetry labels.
    # Assignment uses harmonic-product character, allowing energy ranks to change.
    sectors = [np.arange(len(states))]
    if ev.modal_actions and all(
        np.max(abs(a - np.diag(np.diag(a)))) < ev.field.symmetry_tolerance for a in ev.modal_actions
    ):
        chars = np.array([np.sign(np.diag(a)) for a in ev.modal_actions])
        signatures = np.prod(chars[None, :, :] ** ev.occupations[:, None, :], axis=2)
        sectors = [
            np.flatnonzero(np.all(signatures == s, axis=1)) for s in np.unique(signatures, axis=0)
        ]
    initial_h, _ = ev.matrix(np.zeros(ev.n))
    branches = {}
    initial_vectors = {}
    for sector_index, indices in enumerate(sectors):
        values, vectors = eigh(initial_h[np.ix_(indices, indices)], check_finite=False)
        local = [j for j, idx in enumerate(target_indices) if idx in indices]
        if not local:
            continue
        rr, cc = linear_sum_assignment(-(abs(anchor[np.ix_(indices, local)].T @ vectors) ** 2))
        for row, col in zip(rr, cc):
            branches[local[row]] = (sector_index, int(col))
            initial_vectors[local[row]] = vectors[:, col]
    cache = {}
    trace = []
    started = perf_counter()
    best_cost = np.inf
    best_theta = None

    def evaluate(theta):
        nonlocal best_cost, best_theta
        theta = np.asarray(theta, float)
        key = theta.tobytes()
        if key in cache:
            return cache[key]
        h, diagnostics = ev.matrix(theta)
        energies = np.empty(len(targets))
        minimum_overlap = 1.0
        minimum_gap = np.inf
        characters = {}
        assigned_roots = {}
        for si, indices in enumerate(sectors):
            local = [j for j, (group, _) in branches.items() if group == si]
            if not local:
                continue
            values, vectors = eigh(h[np.ix_(indices, indices)], check_finite=False)
            local_rows = [list(indices).index(target_indices[j]) for j in local]
            rr, cc = linear_sum_assignment(-(abs(vectors[local_rows, :]) ** 2))
            assigned = {local[row]: int(col) for row, col in zip(rr, cc)}
            for j in local:
                rank = assigned[j]
                assigned_roots[str(j)] = rank
                energies[j] = values[rank]
                c = vectors[:, rank]
                minimum_overlap = min(
                    minimum_overlap, float(abs(np.vdot(initial_vectors[j], c)) ** 2)
                )
                distances = np.delete(abs(values - values[rank]), rank)
                if len(distances):
                    minimum_gap = min(minimum_gap, float(np.min(distances)))
                characters[str(targets[j])] = float(
                    abs(c[list(indices).index(target_indices[j])]) ** 2
                )
        diagnostics = dict(diagnostics, assigned_roots=assigned_roots)
        predicted = A @ energies
        residual = predicted - measured
        weighted = whitener.apply(residual)
        cost = float(weighted @ weighted)
        result = (predicted, residual, diagnostics, characters)
        cache[key] = result
        trace.append(
            dict(
                evaluation=len(trace) + 1,
                seconds=perf_counter() - started,
                cost=cost,
                log_frequency_scales=theta.tolist(),
                minimum_anchor_overlap=minimum_overlap,
                minimum_sector_gap_cm=minimum_gap,
                **diagnostics,
            )
        )
        if cost < best_cost:
            best_cost = cost
            best_theta = theta.copy()
            (out / "best_checkpoint.json").write_text(
                json.dumps(
                    dict(
                        request_sha256=hashlib.sha256(args.request.read_bytes()).hexdigest(),
                        cost=cost,
                        log_frequency_scales=theta.tolist(),
                        predicted_cm=predicted.tolist(),
                        residual_cm=residual.tolist(),
                        complete=False,
                    ),
                    indent=2,
                )
                + "\n"
            )
        if len(trace) % 25 == 0:
            print(
                "evaluations",
                len(trace),
                "best cost",
                round(best_cost, 8),
                "seconds",
                round(perf_counter() - started, 2),
                flush=True,
            )
        return result

    initial_pred = evaluate(np.zeros(ev.n))[0]
    expected = np.array(
        [
            sum(
                w * reference["energies_cm"][positions[tuple(s)]]
                for s, w in zip(row["states"], row["coefficients"])
            )
            for row in observations
        ]
    )
    initial_error = float(np.max(abs(initial_pred - expected)))
    if initial_error > request["fixed_support_tolerance_cm"]:
        raise ValueError(f"global branches do not reproduce native observables: {initial_error}")
    stages = []
    theta = np.zeros(ev.n)
    for stage in request["stages"]:
        modes = np.asarray(stage["modes_zero_based"], int)
        if len(set(modes)) != len(modes) or np.any(modes < 0) or np.any(modes >= ev.n):
            raise ValueError("invalid active modes")

        def full(x):
            t = np.zeros(ev.n)
            t[modes] = x
            return t

        def objective(x):
            return whitener.apply(evaluate(full(x))[1])

        step = request.get("jacobian_step", 2e-5)

        def jacobian(x, h=step):
            j = np.empty((len(observations), len(x)))
            for k in range(len(x)):
                delta = np.zeros(len(x))
                delta[k] = h
                j[:, k] = (objective(x + delta) - objective(x - delta)) / (2 * h)
            return j

        x0 = theta[modes]
        j0 = jacobian(x0)
        _, rank0, singular0 = svd_covariance(j0)
        print("stage", stage["name"], "initial rank", rank0, "parameters", len(modes), flush=True)
        if rank0 < len(modes):
            stages.append(
                dict(name=stage["name"], status="unidentifiable_initial_model", rank=rank0)
            )
            continue
        bound = request.get("maximum_log_frequency_scale", 0.03)
        informed = x0.copy()
        predicted = evaluate(full(x0))[0]
        for row, obs in enumerate(observations):
            if obs.get("kind") != "fundamental":
                continue
            occupied = [tuple(st) for st in obs["states"] if sum(st) == 1]
            if len(occupied) != 1:
                continue
            mode = occupied[0].index(1)
            if mode in modes:
                position = list(modes).index(mode)
                shift = (measured[row] - predicted[row]) / ev.freq[mode]
                informed[position] = np.clip(
                    informed[position] + shift, -bound * 0.99, bound * 0.99
                )
        starts = [x0]
        if np.max(abs(informed - x0)) > 1e-6:
            starts.append(informed)
        candidates = []
        for seed in starts:
            candidate = least_squares(
                objective,
                seed,
                jac=jacobian,
                bounds=(-bound, bound),
                x_scale="jac",
                ftol=1e-9,
                xtol=1e-9,
                gtol=1e-7,
                max_nfev=request.get("max_nfev", 100),
            )
            candidates.append(candidate)
        result = min(candidates, key=lambda candidate: np.sum(candidate.fun**2))
        theta = full(result.x)
        pred, res, diagnostics, characters = evaluate(theta)
        j = jacobian(result.x)
        jhalf = jacobian(result.x, h=step / 2)
        covariance, rank, singular = svd_covariance(j)
        dof = len(observations) - rank
        sse = float(np.sum(whitener.apply(res) ** 2))
        # With unit working weights, estimate the unexplained residual scale.
        if not request.get("absolute_observation_covariance", False):
            covariance *= sse / dof
        std = np.sqrt(np.maximum(np.diag(covariance), 0))
        correlation = covariance / np.outer(std, std)
        likelihood_parameters = rank + (
            0 if request.get("absolute_observation_covariance", False) else 1
        )
        criterion = (
            sse
            if request.get("absolute_observation_covariance", False)
            else len(observations) * np.log(max(sse / len(observations), 1e-300))
        )
        aicc = (
            criterion
            + 2 * likelihood_parameters
            + 2
            * likelihood_parameters
            * (likelihood_parameters + 1)
            / (len(observations) - likelihood_parameters - 1)
        )
        stage_result = dict(
            name=stage["name"],
            success=bool(result.success),
            message=result.message,
            nfev=result.nfev,
            starts=[
                dict(cost=float(np.sum(c.fun**2)), success=bool(c.success), nfev=c.nfev)
                for c in candidates
            ],
            optimality=float(result.optimality),
            active_modes_zero_based=modes.tolist(),
            log_frequency_scales=theta.tolist(),
            K_ii=np.exp(2 * theta).tolist(),
            frequency_scales=np.exp(theta).tolist(),
            frequencies_before_cm=ev.freq.tolist(),
            frequencies_after_cm=(ev.freq * np.exp(theta)).tolist(),
            rank=rank,
            singular_values=singular.tolist(),
            parameter_covariance=covariance.tolist(),
            parameter_std_log_scale=std.tolist(),
            parameter_correlation=correlation.tolist(),
            degrees_of_freedom=dof,
            weighted_sse=sse,
            rmse_cm=float(np.sqrt(np.mean(res**2))),
            aicc=float(aicc),
            maximum_jacobian_step_change=float(np.max(abs(j - jhalf))),
            relative_jacobian_step_change=float(np.linalg.norm(j - jhalf) / np.linalg.norm(j)),
            jacobian=j.tolist(),
            parameters_at_bounds=(np.abs(result.x) >= bound * (1 - 1e-6)).tolist(),
            observations=[
                dict(row, predicted_cm=float(p), residual_cm=float(e))
                for row, p, e in zip(observations, pred, res)
            ],
            diagnostics=diagnostics,
            parent_weights=characters,
            normalized_gradient=float(
                np.max(abs(j.T @ whitener.apply(res)))
                / (np.linalg.norm(j) * np.linalg.norm(whitener.apply(res)))
            ),
            assignment_stable_in_jacobian=all(
                evaluate(full(result.x + np.eye(len(modes))[k] * step))[2]["assigned_roots"]
                == diagnostics["assigned_roots"]
                and evaluate(full(result.x - np.eye(len(modes))[k] * step))[2]["assigned_roots"]
                == diagnostics["assigned_roots"]
                for k in range(len(modes))
            ),
        )
        stages.append(stage_result)
        (out / (stage["name"] + ".json")).write_text(json.dumps(stage_result, indent=2) + "\n")
        print(
            "stage finished",
            stage["name"],
            "RMSE",
            stage_result["rmse_cm"],
            "AICc",
            aicc,
            "success",
            result.success,
            flush=True,
        )
    eligible = [
        s
        for s in stages
        if s.get("success")
        and s.get("rank") == len(s.get("active_modes_zero_based", []))
        and s.get("assignment_stable_in_jacobian")
        and s.get("relative_jacobian_step_change", np.inf) < 1e-3
        and s.get("normalized_gradient", np.inf) < 1e-5
    ]
    if not eligible:
        diagnostic = dict(
            schema="matrix.trinity.scaled-pes-fit.v1",
            request=request,
            stages=stages,
            status="conditional_assignment_search_required",
            reason="No full-rank stationary stage has a stable assignment and Jacobian.",
            initial_rmse_cm=float(np.sqrt(np.mean((initial_pred - measured) ** 2))),
            total_evaluations=len(trace),
            seconds=perf_counter() - started,
        )
        (out / "fit_summary.json").write_text(json.dumps(diagnostic, indent=2) + "\n")
        (out / "trace.json").write_text(json.dumps(trace, indent=2) + "\n")
        print("conditional assignment search required; no fitted field is adopted", flush=True)
        return
    selected = min(eligible, key=lambda s: s["aicc"])
    theta = np.asarray(selected["log_frequency_scales"])
    fitted = ev.native_field(theta)
    arrays = dict(np.load(request["source_field"]))
    for key, value in zip(
        ("f2", "f3", "f4"), (fitted.harmonic_sonic, fitted.cubic_sonic, fitted.quartic_sonic)
    ):
        arrays[key] = value
    np.savez_compressed(out / "fitted_field.npz", **arrays)
    summary = dict(
        schema="matrix.trinity.scaled-pes-fit.v1",
        request=request,
        initial_observable_error_cm=initial_error,
        initial_predicted_cm=initial_pred.tolist(),
        initial_rmse_cm=float(np.sqrt(np.mean((initial_pred - measured) ** 2))),
        stages=stages,
        selected_stage=selected["name"],
        selection="minimum AICc among converged full-rank stages",
        assignment_policy="one-to-one maximum harmonic-product character within exact symmetry sectors; roots are reassigned at each parameter point",
        total_evaluations=len(trace),
        seconds=perf_counter() - started,
        uncertainty_scope="Conditional local parameter uncertainty; unit working weights use the residual variance, not experimental uncertainties.",
        validation_status="Fixed-support native-operator fit completed; independent fitted-field support qualification remains required.",
    )
    (out / "fit_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "trace.json").write_text(json.dumps(trace, indent=2) + "\n")
    (out / "best_checkpoint.json").write_text(
        json.dumps(
            dict(
                complete=True,
                selected_stage=selected["name"],
                log_frequency_scales=theta.tolist(),
                request_sha256=hashlib.sha256(args.request.read_bytes()).hexdigest(),
            ),
            indent=2,
        )
        + "\n"
    )
    print(
        json.dumps(
            dict(
                selected=selected["name"],
                initial_rmse=summary["initial_rmse_cm"],
                final_rmse=selected["rmse_cm"],
                seconds=summary["seconds"],
                evaluations=len(trace),
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    with threadpool_limits(limits=2, user_api="blas"):
        main()
