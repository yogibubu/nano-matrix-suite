#!/usr/bin/env python3
"""Cross-molecule overlap-tracking validation on the public 2-methylfuran set."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples/lock/belgi_2mf_global"
sys.path.insert(0, str(ROOT / "packages/matrix-rovib/src"))
sys.path.insert(0, str(EXAMPLE))

from matrix_rovib import (  # noqa: E402
    assign_lam_reference_states,
    solve_ram_one_top_k_contracted,
    track_ram_states_by_overlap,
)
from refine_k import _reference_states, _rows, _starting_parameters, _state_id  # noqa: E402


def _rms(values: list[float]) -> float:
    array = np.asarray(values, dtype=float)
    return float(np.sqrt(np.mean(array * array)))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--j-values", default="68,69,70")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--energy-window-mhz", type=float, default=20.0)
    parser.add_argument(
        "--reference-report",
        type=Path,
        default=ROOT / "docs/reports/lock_belgi_2mf_ram_k_global_fit_observed_20261015.json.gz",
    )
    parser.add_argument(
        "--fit-report",
        type=Path,
        default=ROOT / "docs/reports/lock_belgi_2mf_unregularized_convergence_20261016.json.gz",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "docs/reports/lock_2mf_overlap_tracking_20261016.json",
    )
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    target_J = tuple(sorted({int(value) for value in args.j_values.split(",")}))
    reference_payload = json.loads((EXAMPLE / "belgi_s1.json").read_text())
    reference_parameters, _ = _starting_parameters(reference_payload, args.reference_report)
    current_parameters, _ = _starting_parameters(reference_payload, args.fit_report)
    all_rows = _rows(EXAMPLE / "lines.csv.gz", 70)
    rows = [
        row
        for row in all_rows
        if int(row["J_upper"]) in target_J and int(row["J_lower"]) in target_J
    ]
    selectors, _network = _reference_states(all_rows)
    selectors = tuple(selector for selector in selectors if selector.J in target_J)
    retained = {J: 3 * (2 * J + 1) for J in target_J}
    common = dict(
        j_values=target_J,
        k_truncation=10,
        torsional_states_per_symmetry=9,
        levels_per_symmetry=retained,
        workers=args.workers,
        return_state_vectors=True,
        state_vector_energy_window_MHz=args.energy_window_mhz,
    )
    reference = solve_ram_one_top_k_contracted(reference_parameters, **common)
    current = solve_ram_one_top_k_contracted(current_parameters, **common)
    resolved_reference, _ = assign_lam_reference_states(reference, selectors)
    resolved_current, _ = assign_lam_reference_states(current, selectors)
    reference_indices = {
        selector.state_id: selector.reference_index for selector in resolved_reference
    }
    energy_indices = {
        selector.state_id: selector.reference_index for selector in resolved_current
    }
    tracked_indices = dict(energy_indices)
    blocks = []
    for J in target_J:
        for symmetry in ("A", "E+"):
            mapping = track_ram_states_by_overlap(
                reference, current, J=J, symmetry=symmetry
            )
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
            for selector in resolved_reference:
                if selector.J == J and selector.lam_symmetry == symmetry:
                    if reference_indices[selector.state_id] in global_map:
                        tracked_indices[selector.state_id] = global_map[
                            reference_indices[selector.state_id]
                        ]
            blocks.append(
                {
                    "J": J,
                    "symmetry": symmetry,
                    "minimum_squared_overlap": mapping.minimum_squared_overlap,
                    "mean_squared_overlap": mapping.mean_squared_overlap,
                }
            )

    residuals = {"term_value": [], "overlap": []}
    for row in rows:
        target = float(row["observed_MHz"]) - float(row["observed_minus_belgi_MHz"])
        for name, indices in (("term_value", energy_indices), ("overlap", tracked_indices)):
            calculated = (
                current.blocks[int(row["J_upper"])].energies_MHz[
                    indices[_state_id(row, "upper")]
                ]
                - current.blocks[int(row["J_lower"])].energies_MHz[
                    indices[_state_id(row, "lower")]
                ]
            )
            residuals[name].append(calculated - target)
    metrics = {
        "transition_count": len(rows),
        "state_count": len(resolved_reference),
        "differing_state_assignments": sum(
            tracked_indices[state] != energy_indices[state] for state in tracked_indices
        ),
        "term_value_rms_MHz": _rms(residuals["term_value"]),
        "overlap_rms_MHz": _rms(residuals["overlap"]),
        "term_value_maximum_absolute_MHz": float(
            np.max(np.abs(residuals["term_value"]))
        ),
        "overlap_maximum_absolute_MHz": float(np.max(np.abs(residuals["overlap"]))),
        "minimum_squared_overlap": min(item["minimum_squared_overlap"] for item in blocks),
        "mean_squared_overlap": float(
            np.mean([item["mean_squared_overlap"] for item in blocks])
        ),
    }
    acceptance = {
        "high_J_transitions_covered": metrics["transition_count"] > 0,
        "mean_overlap_is_stable": metrics["mean_squared_overlap"] > 0.95,
        "overlap_tracking_has_sub_MHz_rms": metrics["overlap_rms_MHz"] < 1.0,
    }
    payload = {
        "schema": "matrix.lock.2mf_overlap_tracking.v1",
        "source_reference_report": args.reference_report.name,
        "source_fit_report": args.fit_report.name,
        "configuration": {
            "J_values": target_J,
            "workers": args.workers,
            "energy_window_MHz": args.energy_window_mhz,
        },
        "metrics": metrics,
        "overlap_blocks": blocks,
        "acceptance": acceptance,
        "passed": all(acceptance.values()),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        "2-methylfuran overlap tracking: term/overlap RMS "
        f"{metrics['term_value_rms_MHz']:.6f}/{metrics['overlap_rms_MHz']:.6f} MHz, "
        f"mean overlap {metrics['mean_squared_overlap']:.6f}; "
        f"{sum(acceptance.values())}/{len(acceptance)} gates passed"
    )
    return int(args.check and not payload["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
