#!/usr/bin/env python3
"""Validate persistent CH3SH RAM state identity across parameter updates."""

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


ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples/lock/ch3sh_ram36_2019"
sys.path.insert(0, str(ROOT / "packages/matrix-rovib/src"))
sys.path.insert(0, str(EXAMPLE))

from evaluate_fixed import _extend_anchors, _metadata, _prediction_anchors, _state_id  # noqa: E402
from matrix_rovib import (  # noqa: E402
    RAM36OperatorParameter,
    RAMOneTopParameters,
    solve_ram_one_top_k_contracted,
    track_ram_states_by_overlap,
)


def _rms(values: list[float]) -> float:
    array = np.asarray(values, dtype=float)
    return float(np.sqrt(np.mean(array * array)))


def _assign_by_term_values(solution, states, metadata, anchors, origin):
    indices = {}
    for J, symmetry in sorted({metadata[state][:2] for state in states}):
        selected_states = [state for state in states if metadata[state][:2] == (J, symmetry)]
        candidates = [
            level for level in solution.blocks[J].levels if level.lam_symmetry == symmetry
        ]
        cost = np.asarray(
            [
                [abs(level.energy_MHz - (anchors[state] + origin)) for level in candidates]
                for state in selected_states
            ]
        )
        rows, columns = linear_sum_assignment(cost)
        for row, column in zip(rows, columns, strict=True):
            indices[selected_states[int(row)]] = candidates[int(column)].index
    return indices


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--j-values", default="37,38,39")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--energy-window-mhz", type=float, default=5.0)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "docs/reports/lock_ch3sh_overlap_tracking_20261016.json",
    )
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    target_J = tuple(sorted({int(value) for value in args.j_values.split(",")}))
    solve_J = (0, *target_J)

    parameter_payload = json.loads((EXAMPLE / "parameters_2019.json").read_text())
    model = parameter_payload["LOCK_model"]
    reference_base = RAMOneTopParameters.from_cm1(**model["base_parameters_cm-1"])
    reference_higher = tuple(
        RAM36OperatorParameter.from_dict(item) for item in model["higher_order_parameters"]
    )
    fitted = json.loads((EXAMPLE / "published_refit_report.json").read_text())[
        "fitted_parameters_MHz"
    ]
    current_base = replace(
        reference_base,
        **{
            name: float(fitted[name])
            for name in RAMOneTopParameters.__dataclass_fields__
            if name in fitted
        },
    )
    current_higher = tuple(
        item.with_value(float(fitted.get(item.name, item.value_MHz)))
        for item in reference_higher
    )

    rows = []
    all_rows = []
    metadata = {}
    with gzip.open(EXAMPLE / "components.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if max(int(row["J_upper"]), int(row["J_lower"])) <= 61:
                all_rows.append(row)
            if int(row["J_upper"]) not in target_J or int(row["J_lower"]) not in target_J:
                continue
            rows.append(row)
            for side in ("lower", "upper"):
                values = (
                    row[f"symmetry_{side}"],
                    int(row[f"m_{side}"]),
                    int(row[f"J_{side}"]),
                    int(row[f"Ka_{side}"]),
                    int(row[f"Kc_{side}"]),
                )
                metadata[_state_id(*values)] = _metadata(*values)
    anchors = _prediction_anchors(EXAMPLE / "source/Predict.txt")
    _extend_anchors(all_rows, anchors)
    retained = {J: 5 * (2 * J + 1) for J in solve_J}
    common = dict(
        j_values=solve_J,
        k_truncation=20,
        torsional_states_per_symmetry=15,
        levels_per_symmetry=retained,
        workers=args.workers,
        return_state_vectors=True,
    )
    started = time.perf_counter()
    solve_ram_one_top_k_contracted(
        reference_base,
        higher_order_parameters=reference_higher,
        **{**common, "return_state_vectors": False},
    )
    energy_only_reference_seconds = time.perf_counter() - started
    common["state_vector_energy_window_MHz"] = args.energy_window_mhz
    # Recompute the reference with the same selective-vector policy used by a fit.
    started = time.perf_counter()
    reference = solve_ram_one_top_k_contracted(
        reference_base, higher_order_parameters=reference_higher, **common
    )
    selective_reference_seconds = time.perf_counter() - started
    started = time.perf_counter()
    current = solve_ram_one_top_k_contracted(
        current_base, higher_order_parameters=current_higher, **common
    )
    current_seconds = time.perf_counter() - started
    reference_origin = next(
        level.energy_MHz
        for level in reference.blocks[0].levels
        if level.lam_symmetry == "A" and level.torsional_state == 0
    )
    current_origin = next(
        level.energy_MHz
        for level in current.blocks[0].levels
        if level.lam_symmetry == "A" and level.torsional_state == 0
    )
    states = list(metadata)
    reference_indices = _assign_by_term_values(
        reference, states, metadata, anchors, reference_origin
    )
    energy_indices = _assign_by_term_values(current, states, metadata, anchors, current_origin)
    tracked_indices = dict(energy_indices)
    overlap_blocks = []
    for J, symmetry in sorted({metadata[state][:2] for state in states}):
        mapping = track_ram_states_by_overlap(reference, current, J=J, symmetry=symmetry)
        reference_levels = [
            level for level in reference.blocks[J].levels if level.lam_symmetry == symmetry
        ]
        current_levels = [
            level for level in current.blocks[J].levels if level.lam_symmetry == symmetry
        ]
        global_map = {
            reference_levels[left].index: current_levels[right].index
            for left, right in zip(
                mapping.reference_indices, mapping.current_indices, strict=True
            )
        }
        for state in states:
            if metadata[state][:2] == (J, symmetry):
                if reference_indices[state] in global_map:
                    tracked_indices[state] = global_map[reference_indices[state]]
        overlap_blocks.append(
            {
                "J": J,
                "symmetry": symmetry,
                "state_count": len(mapping.squared_overlaps),
                "minimum_squared_overlap": mapping.minimum_squared_overlap,
                "mean_squared_overlap": mapping.mean_squared_overlap,
            }
        )

    residuals = {"energy_anchor": [], "overlap": []}
    differing_states = sum(
        tracked_indices[state] != energy_indices[state] for state in states
    )
    for row in rows:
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
        published = float(row["published_calculated_MHz"])
        for method, indices in (
            ("energy_anchor", energy_indices),
            ("overlap", tracked_indices),
        ):
            upper_J = int(row["J_upper"])
            lower_J = int(row["J_lower"])
            calculated = (
                current.blocks[upper_J].energies_MHz[indices[state_ids["upper"]]]
                - current.blocks[lower_J].energies_MHz[indices[state_ids["lower"]]]
            )
            residuals[method].append(calculated - published)
    metrics = {
        "transition_count": len(rows),
        "state_count": len(states),
        "differing_state_assignments": differing_states,
        "energy_anchor_rms_MHz": _rms(residuals["energy_anchor"]),
        "overlap_rms_MHz": _rms(residuals["overlap"]),
        "energy_anchor_maximum_absolute_MHz": float(
            np.max(np.abs(residuals["energy_anchor"]))
        ),
        "overlap_maximum_absolute_MHz": float(np.max(np.abs(residuals["overlap"]))),
        "minimum_squared_overlap": min(
            item["minimum_squared_overlap"] for item in overlap_blocks
        ),
        "mean_squared_overlap": float(
            np.mean([item["mean_squared_overlap"] for item in overlap_blocks])
        ),
        "energy_only_reference_seconds": energy_only_reference_seconds,
        "selective_reference_seconds": selective_reference_seconds,
        "selective_current_seconds": current_seconds,
        "stored_state_vector_count": sum(
            vectors.shape[1]
            for solution in (reference, current)
            for block in solution.blocks.values()
            for vectors in block.state_vectors_by_symmetry.values()
        ),
        "stored_state_vector_bytes": sum(
            vectors.nbytes
            for solution in (reference, current)
            for block in solution.blocks.values()
            for vectors in block.state_vectors_by_symmetry.values()
        ),
    }
    full_vector_bytes = 2 * sum(
        2 * (41 * (2 * J + 1)) * retained[J] * np.dtype(complex).itemsize
        for J in solve_J
    )
    metrics["full_state_vector_bytes_estimate"] = full_vector_bytes
    metrics["state_vector_storage_reduction_fraction"] = (
        1.0 - metrics["stored_state_vector_bytes"] / full_vector_bytes
    )
    metrics["selective_tracking_time_overhead_fraction"] = (
        selective_reference_seconds / energy_only_reference_seconds - 1.0
    )
    acceptance = {
        "transitions_covered": metrics["transition_count"] > 0,
        "mean_overlap_is_stable": metrics["mean_squared_overlap"] > 0.95,
        "overlap_assignment_is_spectroscopic": metrics["overlap_rms_MHz"] < 1.0,
    }
    payload = {
        "schema": "matrix.lock.ch3sh_overlap_tracking.v1",
        "configuration": {
            "J_values": target_J,
            "workers": args.workers,
            "energy_window_MHz": args.energy_window_mhz,
        },
        "metrics": metrics,
        "overlap_blocks": overlap_blocks,
        "acceptance": acceptance,
        "passed": all(acceptance.values()),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        "CH3SH overlap tracking: anchor/overlap RMS "
        f"{metrics['energy_anchor_rms_MHz']:.6f}/{metrics['overlap_rms_MHz']:.6f} MHz, "
        f"mean overlap {metrics['mean_squared_overlap']:.6f}; "
        f"{sum(acceptance.values())}/{len(acceptance)} gates passed"
    )
    return int(args.check and not payload["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
