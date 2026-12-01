#!/usr/bin/env python3
"""Localize the remaining LOCK-RAM36 CH3SH frequency residuals."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples/lock/ch3sh_ram36_2019"


def _rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(values * values))) if len(values) else math.nan


def _summary(values: list[float]) -> dict[str, float | int]:
    array = np.asarray(values, dtype=float)
    return {
        "count": len(values),
        "mean_MHz": float(np.mean(array)),
        "rms_MHz": _rms(array),
        "maximum_absolute_MHz": float(np.max(np.abs(array))),
    }


def _summaries(groups: dict[str, list[float]]) -> dict[str, dict[str, float | int]]:
    return {
        key: _summary(values)
        for key, values in sorted(groups.items(), key=lambda item: item[0])
    }


def _torsional_state(symmetry: str, m: int) -> int:
    species = "A" if symmetry.startswith("A") else "E"
    return {
        ("A", 0): 0,
        ("A", -3): 1,
        ("A", 3): 2,
        ("E", 1): 0,
        ("E", -2): 1,
        ("E", 4): 2,
    }[(species, m)]


def _j_band(maximum_J: int) -> str:
    lower = 10 * (maximum_J // 10)
    upper = min(lower + 9, 61)
    return f"{lower:02d}-{upper:02d}"


def _portable_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return path.name


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fit-report", type=Path, default=EXAMPLE / "published_refit_report.json"
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "docs/reports/lock_ch3sh_ram36_residual_diagnostics_20261016.json",
    )
    args = parser.parse_args()

    fit_report = json.loads(args.fit_report.read_text())
    residuals = np.asarray(fit_report["fit"]["residuals_MHz"], dtype=float)
    j_max = int(fit_report["configuration"]["j_max"])
    grouped_rows: dict[str, list[dict[str, str]]] = {}
    with gzip.open(EXAMPLE / "components.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if max(int(row["J_upper"]), int(row["J_lower"])) <= j_max:
                grouped_rows.setdefault(row["frequency_id"], []).append(row)
    if len(grouped_rows) != len(residuals):
        raise RuntimeError(
            f"fit has {len(residuals)} frequencies but components define {len(grouped_rows)}"
        )

    categories: dict[str, dict[str, list[float]]] = {
        name: {}
        for name in (
            "dataset",
            "J_band",
            "symmetry",
            "torsional_transition",
            "maximum_Ka_band",
            "fit_partition",
        )
    }
    largest = []
    for index, ((frequency_id, rows), residual) in enumerate(
        zip(grouped_rows.items(), residuals, strict=True)
    ):
        datasets = {row["dataset"] for row in rows}
        symmetries = {
            "A" if row["symmetry_upper"].startswith("A") else "E" for row in rows
        }
        maximum_J = max(
            max(int(row["J_upper"]), int(row["J_lower"])) for row in rows
        )
        maximum_Ka = max(
            max(abs(int(row["Ka_upper"])), abs(int(row["Ka_lower"]))) for row in rows
        )
        torsional_pairs = {
            (
                _torsional_state(row["symmetry_lower"], int(row["m_lower"])),
                _torsional_state(row["symmetry_upper"], int(row["m_upper"])),
            )
            for row in rows
        }
        labels = {
            "dataset": "+".join(sorted(datasets)),
            "J_band": _j_band(maximum_J),
            "symmetry": "+".join(sorted(symmetries)),
            "torsional_transition": "+".join(
                f"{lower}->{upper}" for lower, upper in sorted(torsional_pairs)
            ),
            "maximum_Ka_band": (
                "00-05"
                if maximum_Ka <= 5
                else "06-10"
                if maximum_Ka <= 10
                else "11-15"
                if maximum_Ka <= 15
                else "16+"
            ),
            "fit_partition": "validation" if index % 5 == 0 else "training",
        }
        for category, label in labels.items():
            categories[category].setdefault(label, []).append(float(residual))
        largest.append(
            {
                "frequency_id": frequency_id,
                "component_count": len(rows),
                "residual_MHz": float(residual),
                "maximum_J": maximum_J,
                "maximum_Ka": maximum_Ka,
                "dataset": labels["dataset"],
                "symmetry": labels["symmetry"],
                "torsional_transition": labels["torsional_transition"],
            }
        )

    operator_order = None
    if args.checkpoint is not None:
        checkpoint = json.loads(args.checkpoint.read_text())
        jacobian = np.asarray(checkpoint["jacobian_scaled"], dtype=float)
        parameter_names = list(checkpoint["parameter_names"])
        if jacobian.shape != (len(residuals), len(parameter_names)):
            raise RuntimeError("checkpoint Jacobian is inconsistent with the fit report")
        parameter_payload = json.loads((EXAMPLE / "parameters_2019.json").read_text())
        orders = {
            item["name"]: int(item["order"]["total"])
            for item in parameter_payload["parameters"]
        }
        aliases = {"V3": "half_V_3", "V6": "half_V_6", "D_ab": "two_D_ab", "k4": "F_m"}
        training = np.asarray([index % 5 != 0 for index in range(len(residuals))])
        residual_training = residuals[training]
        entries = []
        for order in sorted({orders[aliases.get(name, name)] for name in parameter_names}):
            columns = [
                index
                for index, name in enumerate(parameter_names)
                if orders[aliases.get(name, name)] == order
            ]
            block = jacobian[training][:, columns]
            gradient = block.T @ residual_training / len(residual_training)
            step, *_ = np.linalg.lstsq(block, -residual_training, rcond=1.0e-9)
            projected = residual_training + block @ step
            entries.append(
                {
                    "operator_order": order,
                    "parameter_count": len(columns),
                    "scaled_gradient_norm_MHz2_per_frequency": float(
                        np.linalg.norm(gradient)
                    ),
                    "training_rms_before_MHz": _rms(residual_training),
                    "projected_training_rms_after_order_only_linear_step_MHz": _rms(
                        projected
                    ),
                    "projected_rms_reduction_MHz": _rms(residual_training)
                    - _rms(projected),
                }
            )
        operator_order = {
            "checkpoint": _portable_path(args.checkpoint),
            "accepted_steps_since_jacobian_refresh": int(
                checkpoint.get("accepted_since_refresh", 0)
            ),
            "note": (
                "Order-only reductions use the uncertainty-scaled checkpoint Jacobian "
                "and are local linear diagnostics; correlations between orders are retained "
                "only within each reported block."
            ),
            "by_total_operator_order": entries,
        }

    report = {
        "schema": "matrix.lock.ch3sh_ram36_residual_diagnostics.v1",
        "source_fit_report": _portable_path(args.fit_report),
        "frequency_count": len(residuals),
        "overall": _summary(residuals.tolist()),
        "by_category": {
            category: _summaries(groups) for category, groups in categories.items()
        },
        "largest_absolute_residuals": sorted(
            largest, key=lambda item: abs(item["residual_MHz"]), reverse=True
        )[:20],
        "operator_order_diagnostics": operator_order,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    worst_J = max(
        report["by_category"]["J_band"].items(), key=lambda item: item[1]["rms_MHz"]
    )
    print(
        f"LOCK CH3SH residual diagnostics: RMS {report['overall']['rms_MHz']:.6f} MHz; "
        f"worst J band {worst_J[0]} ({worst_J[1]['rms_MHz']:.6f} MHz)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
