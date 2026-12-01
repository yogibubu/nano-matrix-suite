#!/usr/bin/env python3
"""Describe the frozen DMTP 130/27 split without refitting or selecting a model."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
ROWS = ROOT / "tests/fixtures/lock/dmtp_g36_table_s5.csv"
ROLES = HERE.parent / "assigned_fit_residuals.csv"
SPLIT = HERE / "split_converged_fit.json"
ALL = HERE / "fit.json"
OUTPUT = HERE / "split_diagnosis.json"


def rms(values):
    return float(np.sqrt(np.mean(np.asarray(values, dtype=float) ** 2)))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    with ROWS.open(newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["included_in_published_fit"] == "true"]
    with ROLES.open(newline="") as handle:
        roles = [row for row in csv.DictReader(handle) if row["included_in_published_fit"] == "true"]
    if len(rows) != len(roles):
        raise ValueError("line and split counts differ")
    labels = (
        "upper_J", "upper_Ka", "upper_Kc", "lower_J", "lower_Ka", "lower_Kc", "torsional_species"
    )
    if any(tuple(a[k] for k in labels) != tuple(b[k] for k in labels) for a, b in zip(rows, roles)):
        raise ValueError("line and split order differ")
    split = json.loads(SPLIT.read_text())
    all_fit = json.loads(ALL.read_text())
    observed = np.array([float(row["observed_GHz"]) * 1000 for row in rows])
    xiam = np.array([float(row["XIAM_residual_kHz"]) for row in rows])
    hold = np.array([row["validation_role"] == "validation" for row in roles])
    native_split = (np.array(split["predictions_MHz"]) - observed) * 1000
    native_all = np.array(all_fit["predictions_MHz"]) * 1000 - observed * 1000
    if len(native_split) != len(rows) or len(native_all) != len(rows):
        raise ValueError("prediction count differs from line count")
    if int(hold.sum()) != 27:
        raise ValueError("expected frozen 130/27 split")

    groups = {}
    for i, row in enumerate(rows):
        if hold[i]:
            key = " ".join(row[k] for k in labels[:6])
            groups.setdefault(key, []).append(i)
    summary = []
    for label, indices in groups.items():
        summary.append({
            "rotational_transition": label,
            "components": len(indices),
            "LOCK_RMS_kHz": rms(native_split[indices]),
            "XIAM_RMS_kHz": rms(xiam[indices]),
            "LOCK_minus_XIAM_mean_square_kHz2": float(np.mean(native_split[indices] ** 2 - xiam[indices] ** 2)),
        })
    rng = np.random.default_rng(20261017)
    keys = list(groups)
    differences = np.empty(20000)
    for draw in range(len(differences)):
        indices = np.concatenate([groups[keys[i]] for i in rng.integers(len(keys), size=len(keys))])
        differences[draw] = rms(native_split[indices]) - rms(xiam[indices])

    report = {
        "schema": "matrix.lock.pi2_split_diagnosis.v1",
        "case": "2,5-dimethylthiophene, Table S5 of DOI 10.1039/C5CP03513A",
        "frozen_reference_commit": "6cdbdbc20",
        "input_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in (ROWS, ROLES, SPLIT, ALL)},
        "split": {"training_lines": int((~hold).sum()), "held_out_lines": int(hold.sum()), "held_out_rotational_groups": len(groups)},
        "converged_training_fit": {
            "optimizer_success": bool(split["optimizer"]["success"]),
            "training_RMS_kHz": rms(native_split[~hold]),
            "held_out_RMS_kHz": rms(native_split[hold]),
            "XIAM_held_out_RMS_kHz": rms(xiam[hold]),
            "LOCK_minus_XIAM_held_out_RMS_kHz": rms(native_split[hold]) - rms(xiam[hold]),
            "blocked_bootstrap_95_percent_descriptive_interval_kHz": np.percentile(differences, [2.5, 97.5]).tolist(),
        },
        "all_157_line_calibration": {
            "LOCK_RMS_kHz": rms(native_all),
            "XIAM_RMS_kHz": rms(xiam),
            "LOCK_XIAM_signed_residual_correlation": float(np.corrcoef(native_all, -xiam)[0, 1]),
            "LOCK_XIAM_prediction_difference_RMS_kHz": rms(native_all + xiam),
            "optimizer_success": bool(all_fit["optimizer"]["success"]),
        },
        "held_out_groups": summary,
        "interpretation": (
            "The published XIAM residuals come from a fit of all 157 lines, whereas LOCK's 27-line evaluation follows a 130-line fit. "
            "The eight held-out rotational groups have been examined repeatedly, so this split is no longer a pristine model-selection benchmark. "
            "The descriptive blocked bootstrap interval includes zero. These data do not identify a missing general operator; no operator or fit was selected using the 27 lines."
        ),
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{OUTPUT}: {report['converged_training_fit']['held_out_RMS_kHz']:.6f} kHz")


if __name__ == "__main__":
    main()
