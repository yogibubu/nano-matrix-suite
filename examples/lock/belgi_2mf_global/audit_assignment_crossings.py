#!/usr/bin/env python3
"""Re-evaluate LOCK/BELGI parity after general avoided-crossing assignment."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import time

import numpy as np

from matrix_rovib import assign_lam_reference_states, solve_ram_one_top_k_contracted

from refine_k import (
    _reference_states,
    _rows,
    _starting_parameters,
    _state_id,
    _transition_refined_assignments,
)


def _load(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit-report", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    directory = Path(__file__).resolve().parent
    reference = json.loads((directory / "belgi_s1.json").read_text())
    fit = _load(args.fit_report)
    parameters, _ = _starting_parameters(reference, args.fit_report)
    rows = _rows(directory / "lines.csv.gz", 70)
    selectors, _network = _reference_states(rows)
    belgi = np.asarray(
        [float(row["observed_MHz"]) - float(row["observed_minus_belgi_MHz"]) for row in rows]
    )
    started = time.perf_counter()
    solution = solve_ram_one_top_k_contracted(
        parameters,
        j_values=range(71),
        k_truncation=int(fit["configuration"]["k_truncation"]),
        torsional_states_per_symmetry=int(
            fit["configuration"]["torsional_states_per_symmetry"]
        ),
        levels_per_symmetry=int(fit["configuration"]["retained_levels_per_symmetry"]),
        workers=args.workers,
    )
    resolved, initial_assignments = assign_lam_reference_states(solution, selectors)
    initial_indices = {item.state_id: item.reference_index for item in resolved}
    indices, assignments, assignment_rms = _transition_refined_assignments(
        solution, rows, selectors, initial_indices, belgi
    )
    calculated = np.fromiter(
        (
            solution.blocks[int(row["J_upper"])].energies_MHz[
                indices[_state_id(row, "upper")]
            ]
            - solution.blocks[int(row["J_lower"])].energies_MHz[
                indices[_state_id(row, "lower")]
            ]
            for row in rows
        ),
        dtype=float,
        count=len(rows),
    )
    residual = calculated - belgi
    prior = float(fit["metrics"]["lock_minus_belgi_rms_MHz"])
    rms = float(np.sqrt(np.mean(residual * residual)))
    worst = np.argsort(np.abs(residual))[-10:][::-1]
    payload = {
        "schema": "matrix.lock.ram_k_assignment_audit.v1",
        "fit_report": str(args.fit_report),
        "configuration": {
            "line_count": len(rows),
            "j_max": 70,
            "workers": args.workers,
            "k_truncation": solution.k_truncation,
            "torsional_states_per_symmetry": solution.torsional_states_per_symmetry,
            "elapsed_seconds": time.perf_counter() - started,
        },
        "metrics": {
            "previous_lock_minus_belgi_rms_MHz": prior,
            "lock_minus_belgi_rms_MHz": rms,
            "improvement_factor": prior / rms,
            "maximum_absolute_MHz": float(np.max(np.abs(residual))),
            "assignment_objective_rms_MHz": assignment_rms,
            "initial_assignment_count": len(initial_assignments),
            "refined_assignment_count": len(assignments),
        },
        "worst_lines": [
            {
                "source_line": int(rows[index]["source_line"]),
                "calculated_minus_belgi_MHz": float(residual[index]),
                "J_upper": int(rows[index]["J_upper"]),
                "Ka_upper": int(rows[index]["Ka_upper"]),
                "Kc_upper": int(rows[index]["Kc_upper"]),
                "symmetry": rows[index]["symmetry"],
                "vt": int(rows[index]["vt"]),
            }
            for index in worst
        ],
        "accepted": bool(rms < prior and np.max(np.abs(residual)) < 0.05),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"BELGI assignment audit: {prior:.6f} -> {rms:.6f} MHz "
        f"({prior / rms:.2f}x), max={np.max(np.abs(residual)):.6f} MHz, "
        f"accepted={payload['accepted']}"
    )
    if args.check and not payload["accepted"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
