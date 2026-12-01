"""Fixed-branch least squares for spectroscopic assignments in mixed polyads.

Enumerates appreciable root alternatives only for ambiguously labelled states.
All trials use exactly the same user-specified PES scale parameters and data.
"""

import argparse
import hashlib
import json
import pickle
from pathlib import Path
import sys
from itertools import product
from time import perf_counter
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import least_squares, linear_sum_assignment
from threadpoolctl import threadpool_limits

CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(p) for p in sorted((CODE / "packages").glob("*/src"))]
from matrix_numerics.least_squares import CovarianceWhitening, svd_covariance
from matrix_trinity.curvilinear_vpt2 import _modalize_sonic_field


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args()
    r = json.loads(args.request.read_text())
    run_identity = hashlib.sha256(
        args.request.read_bytes()
        + Path(__file__).read_bytes()
        + (CODE / "packages/matrix-trinity/src/matrix_trinity/scaled_field_fit.py").read_bytes()
    ).hexdigest()
    out = Path(r["output"])
    out.mkdir(parents=True, exist_ok=True)
    ev = pickle.loads(Path(r["compiled_evaluator"]).read_bytes())
    observations = r["observations"]
    states = ev.states
    modes = np.array(r["active_modes_zero_based"], int)
    theta0 = np.array(r["initial_log_frequency_scales"])
    targets = sorted({tuple(s) for o in observations for s in o["states"]})
    positions = [states.index(t) for t in targets]
    A = np.zeros((len(observations), len(targets)))
    data = np.array([o["value_cm"] for o in observations])
    whitener = CovarianceWhitening(np.ones(len(data)))
    for i, o in enumerate(observations):
        for s, w in zip(o["states"], o["coefficients"]):
            A[i, targets.index(tuple(s))] += w
    if not ev.modal_actions or not all(
        np.max(abs(a - np.diag(np.diag(a)))) < ev.field.symmetry_tolerance for a in ev.modal_actions
    ):
        raise ValueError(
            "conditional assignment helper requires explicit diagonal symmetry actions; full evaluator remains general"
        )
    chars = np.array([np.sign(np.diag(a)) for a in ev.modal_actions])
    signatures = np.prod(chars[None, :, :] ** ev.occupations[:, None, :], axis=2)
    sectors = [
        np.flatnonzero(np.all(signatures == s, axis=1)) for s in np.unique(signatures, axis=0)
    ]
    owner = {
        j: (si, list(ix).index(positions[j]))
        for si, ix in enumerate(sectors)
        for j in range(len(targets))
        if positions[j] in ix
    }
    cache = {}
    started = perf_counter()
    evaluations = 0

    def full(x):
        theta = np.zeros(ev.n)
        theta[modes] = x
        return theta

    def spectral(x):
        nonlocal evaluations
        x = np.asarray(x, float)
        key = x.tobytes()
        if key not in cache:
            h, di = ev.matrix(full(x))
            eigens = [eigh(h[np.ix_(ix, ix)], check_finite=False) for ix in sectors]
            cache[key] = (h, di, eigens)
            evaluations += 1
            if len(cache) > 300:
                cache.pop(next(iter(cache)))
        return cache[key]

    _, _, initial = spectral(theta0[modes])
    choices = {}
    baseline = {}
    for si, ix in enumerate(sectors):
        local = [j for j, (s, _) in owner.items() if s == si]
        if not local:
            continue
        _, v = initial[si]
        rows = [owner[j][1] for j in local]
        rr, cc = linear_sum_assignment(-(abs(v[rows, :]) ** 2))
        for row, col in zip(rr, cc):
            j = local[row]
            weights = abs(v[rows[row], :]) ** 2
            baseline[j] = int(col)
            if weights[col] < r.get("ambiguous_parent_weight", 0.6):
                candidates = np.flatnonzero(
                    weights >= r.get("relative_candidate_weight", 0.5) * np.max(weights)
                )
                choices[j] = list(map(int, candidates))
    keys = sorted(choices)
    # A previously qualified branch can be carried into an enlarged support.
    # Ranks refer to the sorted eigenvalues in its molecular character sector.
    if "fixed_target_ranks" in r:
        choices = {int(j): [int(rank)] for j, rank in r["fixed_target_ranks"].items()}
        if any(
            j not in owner or not 0 <= ranks[0] < len(sectors[owner[j][0]])
            for j, ranks in choices.items()
        ):
            raise ValueError("fixed target rank is outside its symmetry sector")
        keys = sorted(choices)
    combinations = list(product(*(choices[j] for j in keys))) or [()]
    if len(combinations) > r.get("maximum_assignments", 16):
        raise ValueError("assignment search exceeds explicit resource limit")
    results = []
    for trial, selected in enumerate(combinations):
        forced = dict(zip(keys, selected))
        if len({(owner[j][0], rank) for j, rank in forced.items()}) < len(forced):
            continue
        completed = out / f"assignment_{trial + 1}.json"
        if completed.exists():
            saved = json.loads(completed.read_text())
            if saved.get("run_identity") == run_identity:
                results.append(saved)
                continue
        checkpoint = out / f"assignment_{trial + 1}_checkpoint.json"
        start = theta0[modes].copy()
        if checkpoint.exists():
            saved = json.loads(checkpoint.read_text())
            if saved.get("run_identity") == run_identity:
                start = np.asarray(saved["x"])
        best_trial_cost = np.inf
        print("assignment", trial + 1, "of", len(combinations), "ranks", selected, flush=True)

        def choose_ranks(eigens):
            ranks = dict(forced)
            for si, ix in enumerate(sectors):
                local = [j for j, (sector, _) in owner.items() if sector == si and j not in forced]
                if not local:
                    continue
                unavailable = {rank for j, rank in forced.items() if owner[j][0] == si}
                available = [k for k in range(len(ix)) if k not in unavailable]
                rows = [owner[j][1] for j in local]
                vectors = eigens[si][1]
                rr, cc = linear_sum_assignment(-(abs(vectors[np.ix_(rows, available)]) ** 2))
                ranks.update({local[row]: available[col] for row, col in zip(rr, cc)})
            return ranks

        def calculate(x):
            h, di, eigens = spectral(x)
            ranks = choose_ranks(eigens)
            energies = np.array([eigens[owner[j][0]][0][ranks[j]] for j in range(len(targets))])
            return A @ energies, di

        def objective(x):
            nonlocal best_trial_cost
            residual = whitener.apply(calculate(x)[0] - data)
            cost = float(residual @ residual)
            if cost < best_trial_cost:
                best_trial_cost = cost
                checkpoint.write_text(
                    json.dumps(
                        dict(
                            run_identity=run_identity,
                            x=np.asarray(x).tolist(),
                            cost=cost,
                            complete=False,
                        ),
                        indent=2,
                    )
                    + "\n"
                )
            return residual

        def jacobian(x):
            _, di, eigens = spectral(x)
            ranks = choose_ranks(eigens)
            level_j = np.empty((len(targets), len(modes)))
            for k in range(len(modes)):
                step = r.get("jacobian_step", 2e-5)
                for attempt in range(10):
                    d = np.zeros(len(modes))
                    d[k] = step
                    hp, dp, _ = spectral(x + d)
                    hm, dm, _ = spectral(x - d)
                    if (
                        dp["resonance_signature"]
                        == di["resonance_signature"]
                        == dm["resonance_signature"]
                    ):
                        break
                    step /= 2
                else:
                    raise ValueError(
                        "fitted point lies on a resonance-policy boundary; local Jacobian is undefined"
                    )
                derivative = (hp - hm) / (2 * step)
                for j, (si, _) in owner.items():
                    c = eigens[si][1][:, ranks[j]]
                    ix = sectors[si]
                    level_j[j, k] = float(c @ derivative[np.ix_(ix, ix)] @ c)
            return whitener.apply(A @ level_j)

        result = least_squares(
            objective,
            start,
            jac=jacobian,
            bounds=(
                -r.get("maximum_log_frequency_scale", 0.03),
                r.get("maximum_log_frequency_scale", 0.03),
            ),
            x_scale="jac",
            ftol=1e-10,
            xtol=1e-10,
            gtol=1e-6,
            max_nfev=r.get("max_nfev", 80),
        )
        pred, di = calculate(result.x)
        j = jacobian(result.x)
        cov, rank, singular = svd_covariance(j)
        sse = float(np.sum(result.fun**2))
        dof = len(data) - rank
        cov *= sse / dof
        std = np.sqrt(np.diag(cov))
        corr = cov / np.outer(std, std)
        _, _, eigens = spectral(result.x)
        ranks = choose_ranks(eigens)
        weights = {
            str(targets[t]): float(abs(eigens[si][1][row, ranks[t]]) ** 2)
            for t, (si, row) in owner.items()
        }
        fulltheta = full(result.x)
        entry = dict(
            assignment=trial + 1,
            run_identity=run_identity,
            normalized_gradient=float(
                np.max(abs(j.T @ (pred - data))) / (np.linalg.norm(j) * np.linalg.norm(pred - data))
            ),
            ranks={str(k): int(v) for k, v in ranks.items()},
            log_frequency_scales=fulltheta.tolist(),
            K_ii=np.exp(2 * fulltheta).tolist(),
            frequencies_before_cm=ev.freq.tolist(),
            frequencies_after_cm=(ev.freq * np.exp(fulltheta)).tolist(),
            weighted_sse=sse,
            rmse_cm=float(np.sqrt(sse / len(data))),
            rank=rank,
            singular_values=singular.tolist(),
            parameter_std_log_scale=std.tolist(),
            parameter_covariance=cov.tolist(),
            parameter_correlation=corr.tolist(),
            degrees_of_freedom=dof,
            optimality=float(result.optimality),
            success=bool(result.success),
            message=result.message,
            nfev=result.nfev,
            jacobian=j.tolist(),
            parent_weights=weights,
            diagnostics=di,
            observations=[
                dict(o, predicted_cm=float(p), residual_cm=float(p - o["value_cm"]))
                for o, p in zip(observations, pred)
            ],
        )
        results.append(entry)
        (out / f"assignment_{trial + 1}.json").write_text(json.dumps(entry, indent=2) + "\n")
        print(
            "result",
            trial + 1,
            "RMS",
            entry["rmse_cm"],
            "optimality",
            entry["optimality"],
            "rank",
            rank,
            "minimum parent",
            min(weights.values()),
            flush=True,
        )
    valid = [
        v
        for v in results
        if v["success"]
        and v["rank"] == len(modes)
        and v["normalized_gradient"] <= r.get("normalized_gradient_tolerance", 1e-5)
    ]
    if not valid:
        raise RuntimeError("no conditional assignment fit converged")
    best = min(valid, key=lambda v: v["weighted_sse"])
    theta = np.asarray(best["log_frequency_scales"])
    fitted = ev.native_field(theta)
    arrays = dict(np.load(r["source_field"]))
    arrays.update(f2=fitted.harmonic_sonic, f3=fitted.cubic_sonic, f4=fitted.quartic_sonic)
    freq, newm, *_ = _modalize_sonic_field(fitted)
    row, col = linear_sum_assignment(-abs(np.linalg.inv(ev.modes) @ newm))
    mode_map = np.empty(ev.n, int)
    mode_map[row] = col
    arrays["mass_normal_modes"] = arrays["coordinate_cartesian_jacobian"] @ newm
    np.savez_compressed(out / "dual_level_field.npz", **arrays)
    provenance = json.loads(Path(r["source_provenance"]).read_text())
    oldmap = np.asarray(provenance["mode_map_low_to_high_one_based"]) - 1
    provenance.update(
        mode_map_low_to_high_one_based=(mode_map[oldmap] + 1).tolist(),
        high_frequencies_cm=freq.tolist(),
        fit=dict(
            rule="K_iij=K_ii*sqrt(K_jj); all potential tensors scaled coherently, metric unchanged",
            independent_parameters=len(modes),
            log_frequency_scales=theta.tolist(),
            reference_field=str(r["source_field"]),
        ),
    )
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    assign = json.loads(Path(r["source_assignments"]).read_text())
    assign["modes_one_based"] = {
        k: int(mode_map[v - 1]) + 1 for k, v in assign["modes_one_based"].items()
    }
    (out / "assignments.json").write_text(json.dumps(assign, indent=2) + "\n")
    # Export the fixed target assignment to preserve its physical branch in the
    # subsequent production support expansion, including reordered normal modes.
    h, di, eigens = spectral(theta[modes])
    seed_columns = []
    for t, target in enumerate(targets):
        si, _ = owner[t]
        column = np.zeros(len(states))
        column[sectors[si]] = eigens[si][1][:, best["ranks"][str(t)]]
        seed_columns.append(
            dict(
                target=list(target),
                column=column.tolist(),
                energy_cm=float(eigens[si][0][best["ranks"][str(t)]]),
            )
        )
    (out / "assignment_seed.json").write_text(
        json.dumps(
            dict(
                states=[list(s) for s in states],
                mode_map_base_to_fitted_zero_based=mode_map.tolist(),
                targets=seed_columns,
            ),
            indent=2,
        )
        + "\n"
    )
    summary = dict(
        schema="matrix.trinity.conditional-pes-fit.v1",
        request=r,
        selected=best,
        alternatives=results,
        independent_parameters=len(modes),
        evaluations=evaluations,
        seconds=perf_counter() - started,
        uncertainty_scope="Conditional on assignment and fixed support; residual-variance scaled unit working weights; not experimental uncertainties.",
        status="conditional fit; production support qualification required",
    )
    (out / "fit_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        "selected",
        best["assignment"],
        "RMS",
        best["rmse_cm"],
        "seconds",
        summary["seconds"],
        flush=True,
    )


if __name__ == "__main__":
    with threadpool_limits(limits=2, user_api="blas"):
        main()
