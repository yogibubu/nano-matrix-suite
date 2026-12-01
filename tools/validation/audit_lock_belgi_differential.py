#!/usr/bin/env python3
"""Resolve the remaining LOCK/BELGI error by quantum-number regime.

The optional linear response is a diagnostic only.  It estimates how much of
the difference can be represented by the seven Watson sextic operators; it is
trained and scored on disjoint source-line subsets and never alters a LOCK
prediction or a published observation.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np


def _rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(values * values))) if len(values) else 0.0


def _state_features(row: dict[str, str], side: str) -> np.ndarray:
    J = float(row[f"J_{side}"])
    Ka = float(row[f"Ka_{side}"])
    Kc = float(row[f"Kc_{side}"])
    JJ = J * (J + 1.0)
    asymmetry = Ka * Ka - Kc * Kc
    # Diagonal symmetric-top limits of HJ, HJK, HKJ, HK followed by
    # independent A-reduction asymmetry proxies for h1, h2, and h3.
    return np.asarray(
        [
            JJ**3,
            JJ**2 * Ka**2,
            JJ * Ka**4,
            Ka**6,
            JJ**2 * asymmetry,
            JJ * (Ka**4 - Kc**4),
            Ka**6 - Kc**6,
        ]
    )


def _metrics(values: np.ndarray) -> dict[str, float | int]:
    return {
        "count": int(len(values)),
        "rms_MHz": _rms(values),
        "mean_MHz": float(np.mean(values)) if len(values) else 0.0,
        "maximum_absolute_MHz": float(np.max(np.abs(values))) if len(values) else 0.0,
        "p95_absolute_MHz": float(np.quantile(np.abs(values), 0.95)) if len(values) else 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit-report", type=Path, required=True)
    parser.add_argument("--lines", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    opener = gzip.open if args.fit_report.suffix == ".gz" else open
    with opener(args.fit_report, "rt", encoding="utf-8") as stream:
        fit = json.load(stream)
    with gzip.open(args.lines, "rt", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    comparisons = fit["comparisons"]
    if len(rows) != len(comparisons):
        raise ValueError("line list and fit report have different lengths")
    for row, item in zip(rows, comparisons, strict=True):
        if int(row["source_line"]) != int(item["source_line"]):
            raise ValueError("line list and fit report source lines are not aligned")

    residual = np.asarray(
        [float(item["calculated_MHz"]) - float(item["belgi_MHz"]) for item in comparisons]
    )
    response = np.stack(
        [_state_features(row, "upper") - _state_features(row, "lower") for row in rows]
    )
    source_lines = np.asarray([int(row["source_line"]) for row in rows])
    train = source_lines % 5 != 2
    holdout = ~train
    scales = np.maximum(np.linalg.norm(response[train], axis=0), 1.0)
    design = response / scales
    coefficients_scaled, *_ = np.linalg.lstsq(design[train], residual[train], rcond=1.0e-11)
    represented = design @ coefficients_scaled
    corrected = residual - represented

    j_groups = []
    maximum_j = np.asarray(
        [max(int(row["J_upper"]), int(row["J_lower"])) for row in rows]
    )
    for lower in range(0, 71, 10):
        upper = min(lower + 9, 70)
        selected = (maximum_j >= lower) & (maximum_j <= upper)
        j_groups.append({"J": [lower, upper], **_metrics(residual[selected])})

    categorical = {}
    for field in ("vt", "symmetry"):
        categorical[field] = {
            value: _metrics(residual[np.asarray([row[field] == value for row in rows])])
            for value in sorted({row[field] for row in rows})
        }

    worst = np.argsort(np.abs(residual))[-20:][::-1]
    payload = {
        "schema": "matrix.lock.ram_k_differential_audit.v1",
        "fit_report": str(args.fit_report),
        "line_list": str(args.lines),
        "raw": _metrics(residual),
        "by_J": j_groups,
        "by_quantum_regime": categorical,
        "sextic_response_diagnostic": {
            "operator_order": ["HJ", "HJK", "HKJ", "HK", "h1", "h2", "h3"],
            "fit_rule": "source_line modulo 5; residue two is blind holdout",
            "rank": int(np.linalg.matrix_rank(design[train])),
            "coefficients_MHz": (coefficients_scaled / scales).tolist(),
            "training_before": _metrics(residual[train]),
            "training_after": _metrics(corrected[train]),
            "holdout_before": _metrics(residual[holdout]),
            "holdout_after": _metrics(corrected[holdout]),
            "interpretation": (
                "diagnostic symmetric-top limits only; coefficients are not fitted LOCK constants"
            ),
        },
        "worst_lines": [
            {
                "source_line": int(rows[index]["source_line"]),
                "LOCK_minus_BELGI_MHz": float(residual[index]),
                "J_upper": int(rows[index]["J_upper"]),
                "Ka_upper": int(rows[index]["Ka_upper"]),
                "Kc_upper": int(rows[index]["Kc_upper"]),
                "vt": int(rows[index]["vt"]),
                "symmetry": rows[index]["symmetry"],
            }
            for index in worst
        ],
        "acceptance": {
            "all_17894_lines": len(rows) == 17_894,
            "reaches_J70": int(maximum_j.max()) == 70,
            "raw_below_3_kHz_RMS": _rms(residual) < 0.003,
            "sextic_holdout_improves": _rms(corrected[holdout]) < _rms(residual[holdout]),
            "BELGI_equivalence_below_0_1_kHz_RMS": _rms(residual) < 0.0001,
        },
    }
    payload["passed"] = all(
        value for key, value in payload["acceptance"].items() if key != "BELGI_equivalence_below_0_1_kHz_RMS"
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"LOCK/BELGI differential: {_rms(residual) * 1e3:.3f} kHz raw; "
        f"sextic holdout {_rms(corrected[holdout]) * 1e3:.3f} kHz; passed={payload['passed']}"
    )
    return int(args.check and not payload["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
