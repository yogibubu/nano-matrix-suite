#!/usr/bin/env python3
"""Refine the highest-order LOCK terms against published RAM36 frequencies."""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import gzip
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import linear_sum_assignment


ROOT = Path(__file__).resolve().parent
REPOSITORY = ROOT.parents[2]
sys.path.insert(0, str(REPOSITORY / "packages/matrix-rovib/src"))
sys.path.insert(0, str(ROOT))

from evaluate_fixed import _extend_anchors, _metadata, _prediction_anchors, _state_id  # noqa: E402
from matrix_rovib import (  # noqa: E402
    RAM36OperatorParameter,
    RAMOneTopParameters,
    collapse_ram36_blends,
    fit_ram36_nonlinear,
    solve_ram_one_top_k_contracted,
    track_ram_states_by_overlap,
)


def _rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(values, dtype=float) ** 2)))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--j-max", type=int, default=10)
    parser.add_argument("--minimum-operator-order", type=int, default=999)
    parser.add_argument("--maximum-operator-order", type=int, default=999)
    parser.add_argument("--base-parameters", default="A,B,C,D_ab")
    parser.add_argument("--maximum-iterations", type=int, default=6)
    parser.add_argument("--trust-radius", type=float, default=5.0)
    parser.add_argument("--scale-multiplier", type=float, default=1.0)
    parser.add_argument("--jacobian-refresh-interval", type=int, default=3)
    parser.add_argument("--overlap-tracking-window-mhz", type=float, default=5.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--start-from-report", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "published_refit_report.json")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "published_refit_checkpoint.json")
    args = parser.parse_args()
    if args.scale_multiplier <= 0.0:
        raise ValueError("scale-multiplier must be positive")
    if args.overlap_tracking_window_mhz < 0.0:
        raise ValueError("overlap-tracking-window-mhz must be nonnegative")

    parameter_payload = json.loads((ROOT / "parameters_2019.json").read_text())
    model = parameter_payload["LOCK_model"]
    base = RAMOneTopParameters.from_cm1(**model["base_parameters_cm-1"])
    higher = tuple(
        RAM36OperatorParameter.from_dict(item) for item in model["higher_order_parameters"]
    )
    details = {item["name"]: item for item in parameter_payload["parameters"]}
    active_base = tuple(
        item.strip() for item in args.base_parameters.split(",") if item.strip()
    )
    allowed_base = {"A", "B", "C", "F", "rho", "V3", "V6", "D_ab", "k4"}
    if set(active_base) - allowed_base:
        raise ValueError(f"unsupported base parameters: {sorted(set(active_base) - allowed_base)}")
    active_higher = tuple(
        item.name
        for item in higher
        if int(details[item.name]["order"]["total"]) >= args.minimum_operator_order
        and int(details[item.name]["order"]["total"]) <= args.maximum_operator_order
    )
    active = active_base + active_higher
    initial = {name: float(getattr(base, name)) for name in active_base}
    initial.update(
        {item.name: item.value_MHz for item in higher if item.name in set(active_higher)}
    )
    if args.start_from_report is not None:
        starting_report = json.loads(args.start_from_report.read_text())
        starting_values = starting_report.get("fitted_parameters_MHz", {})
        initial.update(
            {name: float(starting_values[name]) for name in initial if name in starting_values}
        )

    base_sources = {
        "F": ("F", 1.0),
        "rho": ("rho", 1.0),
        "V3": ("half_V_3", 2.0),
        "V6": ("half_V_6", 2.0),
        "A": ("A", 1.0),
        "B": ("B", 1.0),
        "C": ("C", 1.0),
        "D_ab": ("two_D_ab", 0.5),
        "k4": ("F_m", 1.0),
    }

    def uncertainty_scale(name: str) -> float:
        source_name, multiplier = base_sources.get(name, (name, 1.0))
        source = details[source_name]
        uncertainty = float(source["uncertainty_cm-1"]) * abs(multiplier)
        if source["coefficient_units"] != "dimensionless":
            uncertainty *= 29_979.2458
        return max(uncertainty, 1.0e-12)

    scales = {
        name: args.scale_multiplier * uncertainty_scale(name) for name in initial
    }

    rows: list[dict[str, str]] = []
    metadata: dict[str, tuple[int, str, int, int, int]] = {}
    with gzip.open(ROOT / "components.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if max(int(row["J_upper"]), int(row["J_lower"])) > args.j_max:
                continue
            for side in ("lower", "upper"):
                values = (
                    row[f"symmetry_{side}"],
                    int(row[f"m_{side}"]),
                    int(row[f"J_{side}"]),
                    int(row[f"Ka_{side}"]),
                    int(row[f"Kc_{side}"]),
                )
                metadata[_state_id(*values)] = _metadata(*values)
            rows.append(row)
    anchors = _prediction_anchors(ROOT / "source/Predict.txt")
    _extend_anchors(rows, anchors)
    missing = sorted(set(metadata) - set(anchors))
    if missing:
        raise RuntimeError(f"{len(missing)} fitted states lack RAM36 term-value anchors")

    frequency_ids = [row["frequency_id"] for row in rows]
    published_components = np.asarray(
        [float(row["published_calculated_MHz"]) for row in rows]
    )
    observed, _unused, frequency_order = collapse_ram36_blends(
        published_components, frequency_ids
    )
    training = np.asarray(
        [index % 5 != 0 for index in range(len(frequency_order))], dtype=bool
    )
    sigma = np.ones(len(observed))
    active_derivatives = tuple(
        name if name in active_base else f"ram36:{name}" for name in active
    )

    evaluations = 0
    committed_solution = None
    committed_indices = None
    pending_key = None
    pending_solution = None
    pending_indices = None
    overlap_statistics = []

    def parameter_key(values: dict[str, float]) -> tuple[float, ...]:
        return tuple(float(values[name]) for name in active)

    def accept_tracking_reference(values: dict[str, float]) -> None:
        nonlocal committed_solution, committed_indices
        if pending_key != parameter_key(values):
            raise RuntimeError("accepted RAM36 point lacks a matching overlap snapshot")
        committed_solution = pending_solution
        committed_indices = dict(pending_indices)

    def evaluator(values: dict[str, float], derivatives: bool):
        nonlocal evaluations, committed_solution, committed_indices
        nonlocal pending_key, pending_solution, pending_indices
        evaluations += 1
        current_base = replace(
            base, **{name: values[name] for name in active_base}
        )
        current = tuple(
            item.with_value(values[item.name]) if item.name in values else item
            for item in higher
        )
        solution = solve_ram_one_top_k_contracted(
            current_base,
            j_values=range(args.j_max + 1),
            k_truncation=20,
            torsional_states_per_symmetry=15,
            levels_per_symmetry={J: 4 * (2 * J + 1) for J in range(args.j_max + 1)},
            workers=args.workers,
            compute_parameter_derivatives=derivatives,
            parameter_derivative_names=active_derivatives if derivatives else (),
            higher_order_parameters=current,
            return_state_vectors=args.overlap_tracking_window_mhz > 0.0,
            state_vector_energy_window_MHz=(
                args.overlap_tracking_window_mhz
                if args.overlap_tracking_window_mhz > 0.0
                else None
            ),
        )
        origin = next(
            level.energy_MHz
            for level in solution.blocks[0].levels
            if level.lam_symmetry == "A" and level.torsional_state == 0
        )
        indices: dict[str, int] = {}
        for J, symmetry in sorted({(value[0], value[1]) for value in metadata.values()}):
            states = [key for key, value in metadata.items() if value[:2] == (J, symmetry)]
            candidates = [
                level for level in solution.blocks[J].levels if level.lam_symmetry == symmetry
            ]
            cost = np.asarray(
                [
                    [abs(level.energy_MHz - (anchors[state_id] + origin)) for level in candidates]
                    for state_id in states
                ]
            )
            selected_rows, selected_columns = linear_sum_assignment(cost)
            if len(selected_rows) != len(states):
                raise RuntimeError(f"insufficient fitted levels for J={J}, {symmetry}")
            for row_index, column_index in zip(selected_rows, selected_columns, strict=True):
                indices[states[int(row_index)]] = candidates[int(column_index)].index

        if (
            args.overlap_tracking_window_mhz > 0.0
            and committed_solution is not None
            and committed_indices is not None
        ):
            reassigned = 0
            assigned_overlaps = []
            for J, symmetry in sorted({value[:2] for value in metadata.values()}):
                mapping = track_ram_states_by_overlap(
                    committed_solution, solution, J=J, symmetry=symmetry
                )
                overlap_map = dict(
                    zip(
                        mapping.reference_indices,
                        mapping.current_indices,
                        strict=True,
                    )
                )
                overlap_values = dict(
                    zip(
                        mapping.reference_indices,
                        mapping.squared_overlaps,
                        strict=True,
                    )
                )
                reference_levels = [
                    level
                    for level in committed_solution.blocks[J].levels
                    if level.lam_symmetry == symmetry
                ]
                current_levels = [
                    level
                    for level in solution.blocks[J].levels
                    if level.lam_symmetry == symmetry
                ]
                reference_local = {
                    level.index: local for local, level in enumerate(reference_levels)
                }
                for state_id, quantum in metadata.items():
                    if quantum[:2] != (J, symmetry):
                        continue
                    local = reference_local[committed_indices[state_id]]
                    if local not in overlap_map:
                        continue
                    tracked = current_levels[overlap_map[local]].index
                    reassigned += int(tracked != indices[state_id])
                    indices[state_id] = tracked
                    assigned_overlaps.append(overlap_values[local])
            overlap_statistics.append(
                {
                    "evaluation": evaluations,
                    "reassigned_states": reassigned,
                    "tracked_state_count": len(assigned_overlaps),
                    "minimum_squared_overlap": (
                        min(assigned_overlaps) if assigned_overlaps else 1.0
                    ),
                    "mean_squared_overlap": (
                        float(np.mean(assigned_overlaps)) if assigned_overlaps else 1.0
                    ),
                }
            )

        if committed_solution is None:
            committed_solution = solution
            committed_indices = dict(indices)
        pending_key = parameter_key(values)
        pending_solution = solution
        pending_indices = dict(indices)

        component_predictions = np.empty(len(rows))
        component_jacobian = np.empty((len(rows), len(active))) if derivatives else None
        for row_index, row in enumerate(rows):
            state_ids = {
                side: _state_id(
                    row[f"symmetry_{side}"],
                    int(row[f"m_{side}"]),
                    int(row[f"J_{side}"]),
                    int(row[f"Ka_{side}"]),
                    int(row[f"Kc_{side}"]),
                )
                for side in ("lower", "upper")
            }
            quantum = {side: metadata[state_ids[side]] for side in ("lower", "upper")}
            component_predictions[row_index] = (
                solution.blocks[quantum["upper"][0]].energies_MHz[indices[state_ids["upper"]]]
                - solution.blocks[quantum["lower"][0]].energies_MHz[indices[state_ids["lower"]]]
            )
            if component_jacobian is not None:
                for column, derivative_name in enumerate(active_derivatives):
                    component_jacobian[row_index, column] = (
                        solution.blocks[quantum["upper"][0]].parameter_derivatives_MHz[
                            derivative_name
                        ][indices[state_ids["upper"]]]
                        - solution.blocks[quantum["lower"][0]].parameter_derivatives_MHz[
                            derivative_name
                        ][indices[state_ids["lower"]]]
                    )
        collapsed, jacobian, order = collapse_ram36_blends(
            component_predictions,
            frequency_ids,
            component_jacobian=component_jacobian,
        )
        if order != frequency_order:
            raise RuntimeError("RAM36 frequency order changed during refinement")
        return collapsed, jacobian

    started = time.perf_counter()
    previous_metrics = None
    if args.resume and args.out.exists():
        previous_metrics = json.loads(args.out.read_text()).get("metrics")
    initial_predictions = None
    if previous_metrics is None:
        initial_predictions, _ = evaluator(initial, False)
    fit = fit_ram36_nonlinear(
        initial,
        observed,
        sigma,
        evaluator,
        parameter_scales=scales,
        training_mask=training,
        loss="linear",
        maximum_iterations=args.maximum_iterations,
        rank_rcond=1.0e-9,
        trust_radius=args.trust_radius,
        jacobian_refresh_interval=args.jacobian_refresh_interval,
        checkpoint=args.checkpoint,
        resume=args.resume,
        accepted_callback=accept_tracking_reference,
    )
    fitted_predictions = np.asarray(fit["predictions_MHz"], dtype=float)
    fitted_residual = fitted_predictions - observed
    if initial_predictions is not None:
        initial_residual = initial_predictions - observed
        initial_training_rms = _rms(initial_residual[training])
        initial_validation_rms = _rms(initial_residual[~training])
    else:
        initial_training_rms = float(previous_metrics["initial_training_rms_MHz"])
        initial_validation_rms = float(previous_metrics["initial_validation_rms_MHz"])
    metrics = {
        "component_count": len(rows),
        "frequency_count": len(observed),
        "active_parameter_count": len(active),
        "numerical_rank": fit["rank"],
        "evaluator_calls": evaluations,
        "initial_training_rms_MHz": initial_training_rms,
        "initial_validation_rms_MHz": initial_validation_rms,
        "fitted_training_rms_MHz": _rms(fitted_residual[training]),
        "fitted_validation_rms_MHz": _rms(fitted_residual[~training]),
        "maximum_absolute_fitted_residual_MHz": float(np.max(np.abs(fitted_residual))),
        "elapsed_seconds": time.perf_counter() - started,
        "overlap_reassigned_state_count": sum(
            item["reassigned_states"] for item in overlap_statistics
        ),
        "minimum_tracked_squared_overlap": min(
            (item["minimum_squared_overlap"] for item in overlap_statistics),
            default=1.0,
        ),
    }
    acceptance = {
        "full_column_rank": fit["rank"] == len(active),
        "training_improved": metrics["fitted_training_rms_MHz"]
        < metrics["initial_training_rms_MHz"],
        "validation_improved": metrics["fitted_validation_rms_MHz"]
        < metrics["initial_validation_rms_MHz"],
        "sub_MHz_validation": metrics["fitted_validation_rms_MHz"] < 1.0,
    }
    report = {
        "schema": "matrix.lock.ch3sh_ram36_published_refit.v1",
        "configuration": {
            "j_max": args.j_max,
            "minimum_operator_order": args.minimum_operator_order,
            "maximum_operator_order": args.maximum_operator_order,
            "base_parameters": list(active_base),
            "workers": args.workers,
            "training_rule": "frequency index modulo 5 nonzero",
            "trust_radius": args.trust_radius,
            "scale_multiplier": args.scale_multiplier,
            "jacobian_refresh_interval": args.jacobian_refresh_interval,
            "overlap_tracking_window_MHz": args.overlap_tracking_window_mhz,
            "resumed_from_checkpoint": args.resume,
            "start_from_report": (
                None if args.start_from_report is None else str(args.start_from_report)
            ),
            "parameter_scales": scales,
            "blend_weights": "equal because experimental component intensities are unavailable",
        },
        "metrics": metrics,
        "active_parameter_names": list(active),
        "initial_parameters_MHz": initial,
        "fitted_parameters_MHz": fit["parameters"],
        "fit": fit,
        "overlap_tracking": overlap_statistics,
        "acceptance": acceptance,
        "passed": all(acceptance.values()),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"CH3SH RAM36 published refit J<={args.j_max}: rank "
        f"{fit['rank']}/{len(active)}, validation "
        f"{metrics['initial_validation_rms_MHz']:.6f} -> "
        f"{metrics['fitted_validation_rms_MHz']:.6f} MHz; "
        f"{sum(acceptance.values())}/{len(acceptance)} gates passed"
    )
    return int(args.check and not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
