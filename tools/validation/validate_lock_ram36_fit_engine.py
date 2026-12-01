#!/usr/bin/env python3
"""Qualify the general rank-screened RAM36 nonlinear fit engine."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "packages/matrix-rovib/src"))

from matrix_rovib import collapse_ram36_blends, fit_ram36_nonlinear  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    x = np.linspace(0.05, 1.2, 36)
    frequency_ids = tuple(f"line-{index // 2:02d}" for index in range(len(x)))
    weights = np.where(np.arange(len(x)) % 2, 2.0, 1.0)

    def components(values: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
        exponential = np.exp(values["b"] * x)
        predictions = values["a"] * exponential + (values["c"] + values["d"]) * x
        jacobian = np.column_stack(
            (exponential, values["a"] * x * exponential, x, x)
        )
        return predictions, jacobian

    true_components, _true_jacobian = components({"a": 2.0, "b": 0.3, "c": 0.5, "d": 0.25})
    observed, _unused, order = collapse_ram36_blends(
        true_components, frequency_ids, component_weights=weights
    )
    sigma = np.full(len(observed), 1.0e-4)
    training = np.asarray([index % 5 != 0 for index in range(len(observed))])

    def evaluator(values: dict[str, float], derivatives: bool):
        prediction, jacobian = components(values)
        collapsed, collapsed_jacobian, collapsed_order = collapse_ram36_blends(
            prediction,
            frequency_ids,
            component_weights=weights,
            component_jacobian=jacobian if derivatives else None,
        )
        if collapsed_order != order:
            raise RuntimeError("RAM36 blend order changed during fit")
        return collapsed, collapsed_jacobian

    checkpoint = args.out.with_suffix(".checkpoint.json")
    result = fit_ram36_nonlinear(
        {"a": 1.7, "b": 0.15, "c": 0.30, "d": 0.20},
        observed,
        sigma,
        evaluator,
        parameter_scales={"a": 0.5, "b": 0.2, "c": 0.5, "d": 0.5},
        parameter_bounds={name: (-2.0, 3.0) for name in ("a", "b", "c", "d")},
        training_mask=training,
        maximum_iterations=10,
        checkpoint=checkpoint,
    )
    resumed = fit_ram36_nonlinear(
        {"a": 1.7, "b": 0.15, "c": 0.30, "d": 0.20},
        observed,
        sigma,
        evaluator,
        parameter_scales={"a": 0.5, "b": 0.2, "c": 0.5, "d": 0.5},
        parameter_bounds={name: (-2.0, 3.0) for name in ("a", "b", "c", "d")},
        training_mask=training,
        maximum_iterations=1,
        checkpoint=checkpoint,
        resume=True,
    )
    checkpoint.unlink(missing_ok=True)
    restart_difference = float(
        np.max(
            np.abs(
                np.asarray(result["predictions_MHz"])
                - np.asarray(resumed["predictions_MHz"])
            )
        )
    )
    acceptance = {
        "blend_count_preserved": len(observed) == 18,
        "dependent_parameter_screened": result["rank"] == 3
        and len(result["rejected_parameters"]) == 1,
        "training_converged": result["training_rms_MHz"] < 1.0e-8,
        "blind_holdout_converged": result["validation_rms_MHz"] < 1.0e-8,
        "checkpoint_restart_exact": restart_difference < 1.0e-10,
    }
    payload = {
        "schema": "matrix.lock.ram36_fit_validation.v1",
        "fit": result,
        "restart_maximum_prediction_difference_MHz": restart_difference,
        "acceptance": acceptance,
        "passed": all(acceptance.values()),
    }
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"LOCK RAM36 fit engine: {sum(acceptance.values())}/{len(acceptance)} passed; "
        f"rank={result['rank']}/4"
    )
    return int(args.check and not payload["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
