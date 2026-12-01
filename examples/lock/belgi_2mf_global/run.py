#!/usr/bin/env python3
"""Compare LOCK RAM energies with the published BELGI 2-methylfuran fit."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from matrix_rovib import (
    LAMLevelSelector,
    RAMOneTopParameters,
    assign_lam_reference_states,
    ram_one_top_surface,
    solve_lam_rotation,
    solve_ram_one_top_k_contracted,
    solve_transition_term_values,
)


CM1_TO_MHZ = 29_979.2458


def _rows(path: Path, j_max: int) -> list[dict[str, str]]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        return [
            row
            for row in csv.DictReader(stream)
            if max(int(row["J_upper"]), int(row["J_lower"])) <= j_max
        ]


def _selector(row: dict[str, str], side: str) -> tuple[str, int, int, int]:
    symmetry = "A" if row["symmetry"] == "A" else "E+"
    return (
        symmetry,
        int(row["vt"]),
        int(row[f"Ka_{side}"]),
        int(row[f"Kc_{side}"]),
    )


def _state_id(row: dict[str, str], side: str) -> str:
    symmetry, vt, Ka, Kc = _selector(row, side)
    return f"J={row[f'J_{side}']};sym={symmetry};vt={vt};Ka={Ka};Kc={Kc}"


def _persistent_assignments(rows, solution):
    transitions = []
    anchors = {}
    metadata = {}
    for row in rows:
        lower_id, upper_id = _state_id(row, "lower"), _state_id(row, "upper")
        observed = float(row["observed_MHz"])
        belgi = observed - float(row["observed_minus_belgi_MHz"])
        transitions.append(
            {
                "lower_id": lower_id,
                "upper_id": upper_id,
                "frequency_MHz": belgi,
                "uncertainty_MHz": 0.001,
            }
        )
        anchors.setdefault(
            lower_id,
            {
                "state_id": lower_id,
                "energy_MHz": float(row["lower_energy_cm-1"]) * CM1_TO_MHZ,
                "uncertainty_MHz": CM1_TO_MHZ * 1.0e-4,
            },
        )
        for side, state_id in (("lower", lower_id), ("upper", upper_id)):
            symmetry, vt, Ka, Kc = _selector(row, side)
            state = (int(row[f"J_{side}"]), symmetry, vt, Ka, Kc)
            if state_id in metadata and metadata[state_id] != state:
                raise ValueError(f"inconsistent published identity {state_id}")
            metadata[state_id] = state
    network = solve_transition_term_values(transitions, anchors.values())
    selectors = tuple(
        LAMLevelSelector(
            J=quantum[0],
            Ka=quantum[3],
            Kc=quantum[4],
            torsional_state=quantum[2],
            lam_symmetry=quantum[1],
            state_id=state_id,
            reference_energy_MHz=network.energies_MHz[state_id],
        )
        for state_id, quantum in sorted(metadata.items())
    )
    resolved, diagnostics = assign_lam_reference_states(solution, selectors)
    return (
        {selector.state_id: selector.reference_index for selector in resolved},
        network,
        diagnostics,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--parameter-file",
        type=Path,
        help="RAM JSON input; defaults to the published BELGI Table S1 constants",
    )
    parser.add_argument("--j-max", type=int, default=8)
    parser.add_argument("--grid-size", type=int, default=96)
    parser.add_argument("--lam-states", type=int, default=21)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--assembly-backend", choices=("python", "compiled"), default="python")
    parser.add_argument("--assignment", choices=("persistent", "labels"), default="persistent")
    parser.add_argument("--contraction", choices=("dvr", "ram-k"), default="dvr")
    parser.add_argument("--k-truncation", type=int, default=10)
    parser.add_argument("--torsional-states-per-symmetry", type=int, default=9)
    parser.add_argument(
        "--tracking-steps",
        type=int,
        default=0,
        help="adiabatic coupling increments used to preserve contracted state identities",
    )
    parser.add_argument(
        "--levels-per-symmetry",
        type=int,
        default=0,
        help="retained second-step levels; 0 keeps three torsional manifolds",
    )
    args = parser.parse_args()
    if args.j_max < 0 or args.workers < 1 or args.tracking_steps < 0:
        raise ValueError("j-max and tracking-steps must be nonnegative and workers positive")

    directory = Path(__file__).resolve().parent
    parameter_file = args.parameter_file or directory / "belgi_s1.json"
    reference = json.loads(parameter_file.read_text(encoding="utf-8"))
    parameters = RAMOneTopParameters.from_cm1(**reference["parameters"])
    surface = ram_one_top_surface(
        parameters,
        grid_size=args.grid_size,
        metadata={"source": "Bruckhuisen et al. Table S1"},
    )
    rows = _rows(directory / "lines.csv.gz", args.j_max)
    j_values = sorted({int(row[key]) for row in rows for key in ("J_upper", "J_lower")})
    started = time.perf_counter()
    retained_levels = None
    if args.contraction == "ram-k":
        retained_levels = args.levels_per_symmetry or 3 * (2 * args.j_max + 1)
        solution = solve_ram_one_top_k_contracted(
            parameters,
            j_values=j_values,
            k_truncation=args.k_truncation,
            torsional_states_per_symmetry=args.torsional_states_per_symmetry,
            levels_per_symmetry=retained_levels,
            workers=args.workers,
            tracking_steps=args.tracking_steps,
        )
    else:
        solution = solve_lam_rotation(
            surface,
            j_values=j_values,
            lam_state_count=args.lam_states,
            assembly_backend=args.assembly_backend,
            diagonalizer_backend="scipy",
            workers=args.workers,
        )
    elapsed = time.perf_counter() - started
    levels = {
        J: {
            (level.lam_symmetry, level.torsional_state, level.Ka, level.Kc): level.energy_MHz
            for level in block.levels
        }
        for J, block in solution.blocks.items()
    }
    state_indices = {}
    network = None
    assignment_diagnostics = ()
    if args.assignment == "persistent":
        state_indices, network, assignment_diagnostics = _persistent_assignments(rows, solution)
    comparisons = []
    missing = []
    for row in rows:
        try:
            if args.assignment == "persistent":
                lower_index = state_indices[_state_id(row, "lower")]
                upper_index = state_indices[_state_id(row, "upper")]
                predicted = (
                    solution.blocks[int(row["J_upper"])].energies_MHz[upper_index]
                    - solution.blocks[int(row["J_lower"])].energies_MHz[lower_index]
                )
            else:
                lower_key, upper_key = _selector(row, "lower"), _selector(row, "upper")
                predicted = (
                    levels[int(row["J_upper"])][upper_key] - levels[int(row["J_lower"])][lower_key]
                )
        except KeyError:
            missing.append(
                {
                    "source_line": int(row["source_line"]),
                    "lower": _state_id(row, "lower"),
                    "upper": _state_id(row, "upper"),
                }
            )
            continue
        observed = float(row["observed_MHz"])
        observed_minus_belgi = float(row["observed_minus_belgi_MHz"])
        belgi = observed - observed_minus_belgi
        comparisons.append(
            {
                "source_line": int(row["source_line"]),
                "J_upper": int(row["J_upper"]),
                "J_lower": int(row["J_lower"]),
                "lock_MHz": predicted,
                "belgi_MHz": belgi,
                "observed_MHz": observed,
                "lock_minus_belgi_MHz": predicted - belgi,
                "lock_minus_observed_MHz": predicted - observed,
            }
        )
    lock_belgi = np.asarray([row["lock_minus_belgi_MHz"] for row in comparisons])
    lock_observed = np.asarray([row["lock_minus_observed_MHz"] for row in comparisons])
    belgi_observed = np.asarray([row["belgi_MHz"] - row["observed_MHz"] for row in comparisons])

    def rms(values: np.ndarray) -> float:
        return float(np.sqrt(np.mean(values * values))) if len(values) else math.inf

    low_j_comparisons = [item for item in comparisons if max(item["J_upper"], item["J_lower"]) <= 8]
    low_j_residuals = np.asarray([item["lock_minus_belgi_MHz"] for item in low_j_comparisons])
    low_j_passed = (
        len(low_j_comparisons) == 95
        and rms(low_j_residuals) < reference["fit"]["total_standard_deviation_kHz"] / 1000.0
        and solution.hermiticity_error_MHz < 1.0e-7
    )
    full_equivalence = (
        args.j_max >= 70
        and len(comparisons) == reference["fit"]["total_line_count"]
        and rms(lock_observed) <= reference["fit"]["total_standard_deviation_kHz"] / 1000.0
    )
    report = {
        "schema": "matrix.lock.belgi_reproduction_report.v1",
        "molecule": reference["molecule"],
        "source": reference["source"],
        "configuration": {
            "j_max": args.j_max,
            "parameter_file": str(parameter_file),
            "grid_size": args.grid_size,
            "lam_states": args.lam_states,
            "workers": args.workers,
            "assembly_backend": args.assembly_backend,
            "assignment": args.assignment,
            "contraction": args.contraction,
            "k_truncation": args.k_truncation,
            "torsional_states_per_symmetry": args.torsional_states_per_symmetry,
            "levels_per_symmetry": retained_levels,
            "tracking_steps": args.tracking_steps,
            "native_acceleration": getattr(solution, "native_acceleration", False),
            "source_anomalies": reference["source_anomalies"],
        },
        "coverage": {
            "selected_rows": len(rows),
            "predicted_rows": len(comparisons),
            "missing_rows": missing,
            "published_total_rows": reference["fit"]["total_line_count"],
            "persistent_states": len(state_indices),
        },
        "metrics": {
            "lock_minus_belgi_rms_MHz": rms(lock_belgi),
            "lock_minus_belgi_maximum_MHz": float(np.max(np.abs(lock_belgi))),
            "low_j_lock_minus_belgi_rms_MHz": rms(low_j_residuals),
            "lock_minus_observed_rms_MHz": rms(lock_observed),
            "belgi_minus_observed_rms_MHz": rms(belgi_observed),
            "hermiticity_error_MHz": solution.hermiticity_error_MHz,
            "elapsed_seconds": elapsed,
            "term_network_weighted_rms": None if network is None else network.weighted_rms,
            "term_network_transition_rms_MHz": None
            if network is None
            else rms(np.asarray(network.transition_residuals_MHz)),
            "reference_assignment_rms_MHz": None
            if not assignment_diagnostics
            else rms(np.asarray([item["energy_mismatch_MHz"] for item in assignment_diagnostics])),
            "reference_assignment_maximum_MHz": None
            if not assignment_diagnostics
            else float(
                np.max(np.abs([item["energy_mismatch_MHz"] for item in assignment_diagnostics]))
            ),
        },
        "acceptance": {
            "ram_low_j_gate_passed": low_j_passed,
            "full_belgi_equivalence_passed": full_equivalence,
        },
        "comparisons": comparisons,
        "state_assignments": assignment_diagnostics,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        f"BELGI reference: {len(comparisons)}/{len(rows)} lines, "
        f"LOCK-BELGI RMS={rms(lock_belgi):.6f} MHz, "
        f"LOCK-observed RMS={rms(lock_observed):.6f} MHz, "
        f"low-J={low_j_passed}, full={full_equivalence}"
    )
    return 0 if low_j_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
