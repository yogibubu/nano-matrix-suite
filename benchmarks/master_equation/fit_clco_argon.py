"""Fit the neutral ClCO–Ar interaction on the frozen training split."""
import argparse
import json
from pathlib import Path
import socket

import numpy as np
from scipy.optimize import least_squares

from matrix_zaff.dispersion_tail import ExpPEDispersionPair
from sample_clco_argon import BOHR_A, CM_PER_HARTREE, molecular_setup


def interaction(pairs, distances):
    return np.array([pair.energy_gradient(r)[0] for pair, r in zip(pairs, distances)]).sum()


def parameters(prior, values, family):
    if family == "global":
        depth, radius = np.repeat(values[:1], 3), np.repeat(values[1:], 3)
    else:
        depth = values[:3]
        radius = values[3:] if family == "element" else np.zeros(3)
    return tuple(
        ExpPEDispersionPair(pair.epsilon_hartree * np.exp(de),
                            pair.r_min_bohr * np.exp(dr))
        for pair, de, dr in zip(prior, depth, radius)
    )


def predict(pairs, distances):
    return np.array([interaction(pairs, row) for row in distances]) * CM_PER_HARTREE


def fit(prior, distances, targets, family):
    depth_count, radius_count = {"global": (1, 1), "depth": (3, 0), "element": (3, 3)}[family]
    scale = np.r_[np.full(depth_count, .25), np.full(radius_count, .035)]
    bound = np.r_[np.full(depth_count, .6), np.full(radius_count, .08)]
    # Energy residuals are in cm⁻¹; the prior regularizes weakly sampled pairs.
    def residual(values):
        model = parameters(prior, values, family)
        return np.r_[predict(model, distances) - targets, 12 * values / scale]
    result = least_squares(residual, np.zeros(len(scale)), bounds=(-bound, bound))
    if not result.success:
        raise RuntimeError(result.message)
    return parameters(prior, result.x, family)


def metrics(delta):
    return dict(mae_cm=float(np.mean(abs(delta))), rms_cm=float(np.sqrt(np.mean(delta**2))),
                maximum_cm=float(np.max(abs(delta))))


def run(selection, electronic):
    if electronic["host"] != "oracle.sns.it" or electronic["pending"] or electronic["parse_errors"]:
        raise ValueError("the complete, checked Oracle counterpoise campaign is required")
    results = {row["id"]: row["interaction_cm"] for row in electronic["points"]}
    training, holdout = (selection[key] for key in ("training", "holdout"))
    ids = {p["id"] for p in training + holdout}
    if len(training) != 16 or len(holdout) != 6 or len(ids) != 22 or set(results) != ids:
        raise ValueError("the frozen training and holdout identities must agree exactly")
    groups = {tuple(p["trajectory"]) for p in training}
    if groups & {tuple(p["trajectory"]) for p in holdout}:
        raise ValueError("training and holdout trajectory replicas overlap")

    def data(points):
        xyz = np.asarray([p["xyz_angstrom"] for p in points]) / BOHR_A
        distances = np.linalg.norm(xyz[:, :-1] - xyz[:, -1, None], axis=2)
        return distances, np.array([results[p["id"]] for p in points])

    x, y = data(training)
    prior = molecular_setup()[0].pairs
    cv = {"prior": metrics(predict(prior, x) - y)}
    for family in ("global", "depth", "element"):
        prediction = np.empty(len(y))
        for group in groups:
            test = np.array([tuple(p["trajectory"]) == group for p in training])
            fitted = fit(prior, x[~test], y[~test], family)
            prediction[test] = predict(fitted, x[test])
        cv[family] = metrics(prediction - y)
    chosen = min(cv, key=lambda family: cv[family]["rms_cm"])
    pairs = prior if chosen == "prior" else fit(prior, x, y, chosen)
    h, hy = data(holdout)
    predicted = predict(pairs, h)
    base = predict(prior, h)
    check = metrics(predicted - hy)
    base_check = metrics(base - hy)
    # Check for extra extrema in the radial functions before dynamics.
    for pair in pairs:
        grid = pair.r_min_bohr * np.geomspace(.25, 8, 1500)
        slopes = np.array([pair.energy_gradient(r)[1] for r in grid])
        if np.count_nonzero(np.diff(np.signbit(slopes))) != 1:
            raise ValueError("the fitted radial pair has an additional extremum")
    qualified = (check["rms_cm"] <= 35 and check["maximum_cm"] <= 65
                 and check["rms_cm"] <= base_check["rms_cm"])
    return dict(model=chosen, selection="leave-one-trajectory-out training RMS",
                training_cv=cv, training=metrics(predict(pairs, x) - y),
                holdout=check, prior_holdout=base_check, qualified=qualified,
                qualification=dict(max_rms_cm=35, max_abs_cm=65, improve_on_prior=True),
                pairs=[dict(epsilon_hartree=p.epsilon_hartree, r_min_bohr=p.r_min_bohr,
                            c6_hartree_bohr6=p.c6_hartree_bohr6) for p in pairs],
                excluded_points=[dict(id=p["id"], reference_cm=float(y), prediction_cm=float(v),
                                      prior_cm=float(b))
                                 for p, y, v, b in zip(holdout, hy, predicted, base)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection", type=Path)
    parser.add_argument("electronic", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if socket.getfqdn() != "oracle.sns.it":
        raise SystemExit("verified Oracle required for the collision benchmark")
    result = run(*(json.loads(path.read_text()) for path in (args.selection, args.electronic)))
    temporary = args.output.with_suffix(".partial")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
