#!/usr/bin/env python3
"""Qualify CALPGM tensors independently of any molecule-specific table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from matrix_rovib import (
    CALPGMOperatorCode,
    assign_calpgm_aggregate_eigenvectors,
    angular_momentum_operators,
    build_calpgm_aggregate_state_registry,
    build_calpgm_native_fit_observations,
    collapse_calpgm_native_blends,
    calpgm_spin_rotational_projection,
    read_calpgm_aggregate_map,
    read_calpgm_assigned_lines,
    read_calpgm_parameters,
    qualify_calpgm_native_reproduction,
    solve_calpgm_native,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LINES = ROOT / "tests/fixtures/lock/ch3o_2025_spfit.lin"
DEFAULT_FIT = ROOT / "tests/fixtures/lock/ch3o_2025_spfit.fit"
DEFAULT_PARAMETERS = ROOT / "tests/fixtures/lock/ch3o_2025_spfit.par"


def _code(projection_type: int, replacements: int) -> CALPGMOperatorCode:
    return CALPGMOperatorCode(
        identifier=10_000_000_000 + 100 * projection_type + replacements,
        fourier_flag=0,
        spin_2=2 if replacements == 2 else 0,
        spin_1=1 if replacements else 0,
        n_dot_s_power=0,
        projection_type=projection_type,
        k_square_power=0,
        n_square_power=0,
        vibrational_upper=0,
        vibrational_lower=0,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lines", type=Path, default=DEFAULT_LINES)
    parser.add_argument("--fit", type=Path, default=DEFAULT_FIT)
    parser.add_argument("--parameters", type=Path, default=DEFAULT_PARAMETERS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    momenta = angular_momentum_operators(2)
    systems = ((1,), (2,), (1, 2), (3, 2, 1))
    rows = []
    failures = []
    for spin_twice in systems:
        for projection_type in range(80):
            base = _code(projection_type, 0)
            replacement_counts = [0]
            if projection_type == 0 or base.projection_rank >= 1:
                replacement_counts.append(1)
            if projection_type == 0 or base.projection_rank >= 2:
                replacement_counts.append(2)
            for replacements in replacement_counts:
                if replacements == 2 and len(spin_twice) < 2:
                    continue
                code = _code(projection_type, replacements)
                try:
                    matrix = calpgm_spin_rotational_projection(
                        code, momenta, spin_twice
                    )
                    error = float(
                        np.max(np.abs(matrix - matrix.conj().T), initial=0.0)
                    )
                    finite = bool(np.all(np.isfinite(matrix)))
                    if error >= 2.0e-12 or not finite:
                        failures.append(
                            [list(spin_twice), projection_type, replacements]
                        )
                    rows.append(
                        {
                            "spin_twice": list(spin_twice),
                            "projection_type": projection_type,
                            "spin_replacements": replacements,
                            "dimension": int(matrix.shape[0]),
                            "hermiticity_error": error,
                            "finite": finite,
                        }
                    )
                except Exception as exc:  # report every unsupported tensor
                    failures.append(
                        [list(spin_twice), projection_type, replacements, str(exc)]
                    )

    lines = read_calpgm_assigned_lines(args.lines)
    aggregate_map = read_calpgm_aggregate_map(args.fit)
    physical = [line for line in lines if line["frequency_MHz"] != 0.0]
    states = build_calpgm_aggregate_state_registry(lines, aggregate_map)
    counters: dict[int, int] = {}
    mock_assignments = []
    for key in states:
        block = key[-1]
        level = counters.get(block, 0)
        counters[block] = level + 1
        mock_assignments.append({
            "state_key": list(key), "block": block,
            "eigenvector_index": level, "projection": 1.0,
        })
    bridged = build_calpgm_native_fit_observations(lines, mock_assignments)
    sample_labels = [dict(states[key]) for key in list(states)[:4]]
    theta = 0.23
    sample_vectors = np.asarray([
        [0.0, np.cos(theta), -np.sin(theta), 0.0],
        [0.0, np.sin(theta), np.cos(theta), 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    projection_assignments = assign_calpgm_aggregate_eigenvectors(
        sample_vectors, sample_labels, minimum_overlap=0.5
    )
    maximum_f = max(key[-1] for key in states)
    native = solve_calpgm_native(
        read_calpgm_parameters(args.parameters),
        F_values=range(maximum_f + 1), aggregate_map=aggregate_map,
        levels_per_block=None, matrix_free_threshold=2048,
    )
    assignments = []
    level_energies = {}
    for solved in native.blocks:
        compiled = native.compiled_blocks[solved.J]
        assignments.extend(assign_calpgm_aggregate_eigenvectors(
            solved.vectors, compiled.coupled_block.basis_labels, block=solved.J
        ))
        level_energies.update({
            (solved.J, level): float(energy)
            for level, energy in enumerate(solved.energies_MHz)
        })
    individual_observations = build_calpgm_native_fit_observations(lines, assignments)
    blended_observations = collapse_calpgm_native_blends(individual_observations)
    individual_qualification = qualify_calpgm_native_reproduction(
        individual_observations, level_energies, rms_limit_MHz=0.20
    )
    blended_qualification = qualify_calpgm_native_reproduction(
        blended_observations, level_energies, rms_limit_MHz=0.11
    )
    payload = {
        "schema": "matrix.lock.calpgm_general_qualification.v1",
        "synthetic_spin_systems": [list(value) for value in systems],
        "projection_types_covered": sorted(
            {row["projection_type"] for row in rows}
        ),
        "matrix_cases": len(rows),
        "maximum_hermiticity_error": max(
            (row["hermiticity_error"] for row in rows), default=0.0
        ),
        "failures": failures,
        "assigned_line_inventory": {
            "source": str(args.lines.relative_to(ROOT)),
            "aggregate_map_source": str(args.fit.relative_to(ROOT)),
            "records": len(lines),
            "physical_transitions": len(physical),
            "unique_aggregate_states": len(states),
            "aggregate_map_states": aggregate_map["unique_state_count"],
            "quantum_numbers": ["N", "K", "v", "nn", "F"],
            "native_level_index_fit_available": True,
            "aggregate_nn_F_assignment_qualified": (
                len(bridged) == len(physical)
                and len(projection_assignments) == len(sample_labels)
            ),
            "native_fit_observations_built": len(bridged),
            "native_970_frequency_reproduction_qualified": bool(
                blended_qualification["native_reproduction_qualified"]
            ),
            "unresolved_feature_count": len(blended_observations),
            "individual_component_metrics": individual_qualification,
            "spfit_blended_feature_metrics": blended_qualification,
        },
        "native_coupled_solver": {
            "basis": "reduced coupled-F with Wigner contractions",
            "F_min": 0,
            "F_max": maximum_f,
            "symmetry_partition": "CALPGM GETMASK/GETQQ",
            "unresolved_blends": "SPFIT normalized component weights",
        },
    }
    payload["passed"] = bool(
        not failures
        and payload["projection_types_covered"] == list(range(80))
        and payload["assigned_line_inventory"]["aggregate_nn_F_assignment_qualified"]
        and payload["assigned_line_inventory"]["native_970_frequency_reproduction_qualified"]
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"CALPGM general tensors: {len(rows)} cases, "
        f"TYP={len(payload['projection_types_covered'])}/80, "
        f"lines={len(physical)}, failures={len(failures)}"
    )
    return int(args.check and not payload["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
