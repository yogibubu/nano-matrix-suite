#!/usr/bin/env python3
"""Evaluate the published CH3SH RAM36 model with LOCK at fixed parameters."""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import gzip
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import linear_sum_assignment


ROOT = Path(__file__).resolve().parent
REPOSITORY = ROOT.parents[2]
sys.path.insert(0, str(REPOSITORY / "packages/matrix-rovib/src"))

from matrix_rovib import (  # noqa: E402
    RAM36OperatorParameter,
    RAMOneTopParameters,
    solve_ram_one_top_k_contracted,
)
from matrix_rovib.ram import CM1_TO_MHZ  # noqa: E402


def _state_id(symmetry: str, m: int, J: int, Ka: int, Kc: int) -> str:
    return f"{symmetry}:{m}:{J}:{Ka}:{Kc}"


def _metadata(symmetry: str, m: int, J: int, Ka: int, Kc: int) -> tuple[int, str, int, int, int]:
    species = "A" if symmetry.startswith("A") else "E"
    vt = {("A", 0): 0, ("A", -3): 1, ("A", 3): 2, ("E", 1): 0, ("E", -2): 1, ("E", 4): 2}[(species, m)]
    return J, "A" if species == "A" else "E+", vt, abs(Ka), abs(Kc)


def _prediction_anchors(path: Path) -> dict[str, float]:
    anchors: dict[str, float] = {}
    for line in path.read_text().splitlines():
        try:
            upper_symmetry = line[0:2].strip()
            upper = [int(line[start:end]) for start, end in ((2, 5), (5, 9), (9, 13), (13, 17))]
            lower_symmetry = line[21:23].strip()
            lower = [int(line[start:end]) for start, end in ((23, 26), (26, 30), (30, 34), (34, 38))]
            frequency_MHz = float(line[38:52])
            lower_energy_MHz = float(line[60:72]) * CM1_TO_MHZ
        except ValueError:
            continue
        anchors[_state_id(lower_symmetry, *lower)] = lower_energy_MHz
        anchors[_state_id(upper_symmetry, *upper)] = lower_energy_MHz + frequency_MHz
    return anchors


def _rms(values: list[float]) -> float:
    array = np.asarray(values, dtype=float)
    return float(np.sqrt(np.mean(array * array))) if len(array) else math.nan


def _extend_anchors(rows: list[dict[str, str]], anchors: dict[str, float]) -> None:
    """Propagate RAM36 term values through the published transition network."""

    pending = list(rows)
    while pending:
        next_pending = []
        changed = False
        for row in pending:
            state_ids = {}
            for side in ("lower", "upper"):
                state_ids[side] = _state_id(
                    row[f"symmetry_{side}"],
                    int(row[f"m_{side}"]),
                    int(row[f"J_{side}"]),
                    int(row[f"Ka_{side}"]),
                    int(row[f"Kc_{side}"]),
                )
            frequency = float(row["published_calculated_MHz"])
            if state_ids["lower"] in anchors and state_ids["upper"] not in anchors:
                anchors[state_ids["upper"]] = anchors[state_ids["lower"]] + frequency
                changed = True
            elif state_ids["upper"] in anchors and state_ids["lower"] not in anchors:
                anchors[state_ids["lower"]] = anchors[state_ids["upper"]] - frequency
                changed = True
            elif state_ids["lower"] not in anchors and state_ids["upper"] not in anchors:
                next_pending.append(row)
        if not changed:
            break
        pending = next_pending


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--j-max", type=int, default=2)
    parser.add_argument("--k-truncation", type=int, default=20)
    parser.add_argument("--torsional-states-per-symmetry", type=int, default=15)
    parser.add_argument("--retained-torsional-states", type=int, default=5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--maximum-operator-order", type=int)
    parser.add_argument("--parameter-overrides", type=Path)
    parser.add_argument(
        "--axis-signs",
        default="",
        help="comma-separated RAM coordinate axes to reverse: b,c,alpha",
    )
    parser.add_argument("--out", type=Path, default=ROOT / "fixed_parameter_report.json")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    parameter_payload = json.loads((ROOT / "parameters_2019.json").read_text())
    model = parameter_payload["LOCK_model"]
    base = RAMOneTopParameters.from_cm1(**model["base_parameters_cm-1"])
    order_by_name = {
        item["name"]: int(item["order"]["total"])
        for item in parameter_payload["parameters"]
    }
    higher = tuple(
        RAM36OperatorParameter.from_dict(item)
        for item in model["higher_order_parameters"]
        if args.maximum_operator_order is None
        or order_by_name[item["name"]] <= args.maximum_operator_order
    )
    if args.parameter_overrides is not None:
        override_payload = json.loads(args.parameter_overrides.read_text())
        overrides = override_payload.get("fitted_parameters_MHz", override_payload)
        base_updates = {
            name: float(overrides[name])
            for name in RAMOneTopParameters.__dataclass_fields__
            if name in overrides
        }
        base = replace(base, **base_updates)
        higher = tuple(
            item.with_value(float(overrides[item.name]))
            if item.name in overrides
            else item
            for item in higher
        )
    reversed_axes = {item.strip() for item in args.axis_signs.split(",") if item.strip()}
    if reversed_axes - {"b", "c", "alpha"}:
        raise ValueError("axis-signs entries must be b, c, or alpha")
    if reversed_axes:
        base = replace(
            base,
            D_ab=-base.D_ab if "b" in reversed_axes else base.D_ab,
            rho=-base.rho if "alpha" in reversed_axes else base.rho,
        )
        transformed = []
        for parameter in higher:
            signs = {
                (-1 if "b" in reversed_axes and contribution.p % 2 else 1)
                * (-1 if "c" in reversed_axes and contribution.q % 2 else 1)
                * (
                    -1
                    if "alpha" in reversed_axes
                    and (contribution.r + contribution.t) % 2
                    else 1
                )
                for contribution in parameter.contributions
            }
            if len(signs) != 1:
                raise RuntimeError(f"axis reversal splits parameter {parameter.name}")
            transformed.append(parameter.with_value(parameter.value_MHz * signs.pop()))
        higher = tuple(transformed)
    rows = []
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
    missing_anchors = sorted(set(metadata) - set(anchors))
    started = time.perf_counter()
    retained_by_J = {
        J: args.retained_torsional_states * (2 * J + 1)
        for J in range(args.j_max + 1)
    }
    solution = solve_ram_one_top_k_contracted(
        base,
        j_values=range(args.j_max + 1),
        k_truncation=args.k_truncation,
        torsional_states_per_symmetry=args.torsional_states_per_symmetry,
        levels_per_symmetry=retained_by_J,
        workers=args.workers,
        higher_order_parameters=higher,
    )
    origin = next(
        level.energy_MHz
        for level in solution.blocks[0].levels
        if level.lam_symmetry == "A" and level.torsional_state == 0
    )
    indices: dict[str, int] = {}
    assignment_errors = []
    groups = sorted({(value[0], value[1]) for value in metadata.values()})
    for J, symmetry in groups:
        states = [key for key, value in metadata.items() if value[:2] == (J, symmetry)]
        candidates = [
            level for level in solution.blocks[J].levels if level.lam_symmetry == symmetry
        ]
        cost = np.empty((len(states), len(candidates)))
        for row_index, state_id in enumerate(states):
            target = anchors[state_id] + origin
            quantum = metadata[state_id]
            for column_index, level in enumerate(candidates):
                label_penalty = 1.0e-3 * (
                    (level.torsional_state != quantum[2])
                    + (level.Ka != quantum[3])
                    + (level.Kc != quantum[4])
                )
                cost[row_index, column_index] = abs(level.energy_MHz - target) + label_penalty
        selected_rows, selected_columns = linear_sum_assignment(cost)
        if len(selected_rows) != len(states):
            raise RuntimeError(f"insufficient LOCK levels for J={J}, symmetry={symmetry}")
        for row_index, column_index in zip(selected_rows, selected_columns, strict=True):
            state_id = states[int(row_index)]
            level = candidates[int(column_index)]
            indices[state_id] = level.index
            assignment_errors.append(float(cost[row_index, column_index]))

    differences: dict[str, list[float]] = {"MW": [], "FIR": []}
    unblended: dict[str, list[float]] = {"MW": [], "FIR": []}
    blend_values: dict[str, list[tuple[float, float]]] = {}
    component_diagnostics = []
    for row in rows:
        state_ids = {}
        for side in ("lower", "upper"):
            values = (
                row[f"symmetry_{side}"],
                int(row[f"m_{side}"]),
                int(row[f"J_{side}"]),
                int(row[f"Ka_{side}"]),
                int(row[f"Kc_{side}"]),
            )
            state_ids[side] = _state_id(*values)
        lower_quantum, upper_quantum = metadata[state_ids["lower"]], metadata[state_ids["upper"]]
        calculated = (
            solution.blocks[upper_quantum[0]].energies_MHz[indices[state_ids["upper"]]]
            - solution.blocks[lower_quantum[0]].energies_MHz[indices[state_ids["lower"]]]
        )
        published = float(row["published_calculated_MHz"])
        dataset = row["dataset"]
        residual = calculated - published
        differences[dataset].append(residual)
        component_diagnostics.append(
            {
                "dataset": dataset,
                "frequency_id": row["frequency_id"],
                "lower_state_id": state_ids["lower"],
                "upper_state_id": state_ids["upper"],
                "lock_minus_RAM36_MHz": residual,
            }
        )
        if int(row["component_count"]) == 1:
            unblended[dataset].append(calculated - published)
        blend_values.setdefault(row["frequency_id"], []).append((calculated, published))

    equal_blend_differences = [
        sum(calculated for calculated, _published in values) / len(values)
        - sum(published for _calculated, published in values) / len(values)
        for values in blend_values.values()
    ]
    metrics = {
        "component_count": len(rows),
        "state_count": len(metadata),
        "parameter_count": 9 + len(higher),
        "maximum_assignment_energy_error_MHz": max(assignment_errors),
        "MW_component_lock_minus_RAM36_rms_MHz": _rms(differences["MW"]),
        "FIR_component_lock_minus_RAM36_rms_MHz": _rms(differences["FIR"]),
        "MW_unblended_lock_minus_RAM36_rms_MHz": _rms(unblended["MW"]),
        "FIR_unblended_lock_minus_RAM36_rms_MHz": _rms(unblended["FIR"]),
        "equal_weight_blend_lock_minus_RAM36_rms_MHz": _rms(equal_blend_differences),
        "hermiticity_error_MHz": solution.hermiticity_error_MHz,
        "elapsed_seconds": time.perf_counter() - started,
    }
    acceptance = {
        "all_states_anchored": not missing_anchors,
        "all_states_assigned": len(indices) == len(metadata),
        "all_124_parameters_loaded": metrics["parameter_count"] == 124,
        "hermitian": solution.hermiticity_error_MHz < 1.0e-7,
        "within_public_frequency_precision": max(
            metrics["MW_unblended_lock_minus_RAM36_rms_MHz"],
            metrics["FIR_unblended_lock_minus_RAM36_rms_MHz"],
        )
        < 0.35,
    }
    payload = {
        "schema": "matrix.lock.ch3sh_ram36_fixed_parameter.v1",
        "configuration": {
            "j_max": args.j_max,
            "k_truncation": args.k_truncation,
            "torsional_states_per_symmetry": args.torsional_states_per_symmetry,
            "retained_levels_per_symmetry": retained_by_J,
            "retained_torsional_states": args.retained_torsional_states,
            "workers": args.workers,
            "maximum_operator_order": args.maximum_operator_order,
            "reversed_coordinate_axes": sorted(reversed_axes),
            "parameter_overrides": (
                None if args.parameter_overrides is None else str(args.parameter_overrides)
            ),
        },
        "metrics": metrics,
        "missing_anchor_state_ids": missing_anchors,
        "largest_component_differences": sorted(
            component_diagnostics,
            key=lambda item: abs(item["lock_minus_RAM36_MHz"]),
            reverse=True,
        )[:10],
        "acceptance": acceptance,
        "passed": all(acceptance.values()),
    }
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"CH3SH fixed RAM36 J<={args.j_max}: {len(rows)} components, "
        f"MW={metrics['MW_unblended_lock_minus_RAM36_rms_MHz']:.6f} MHz, "
        f"FIR={metrics['FIR_unblended_lock_minus_RAM36_rms_MHz']:.6f} MHz; "
        f"{sum(acceptance.values())}/{len(acceptance)} gates passed"
    )
    return int(args.check and not payload["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
