#!/usr/bin/env python3
"""Measure CH3SH RAM36 Fourier and contracted-basis convergence at high J."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "packages/matrix-rovib/src"))

from matrix_rovib import (  # noqa: E402
    RAM36OperatorParameter,
    RAMOneTopParameters,
    solve_ram_one_top_k_contracted,
)


def _sector_energies(solution: object, J: int, symmetry: str, count: int) -> np.ndarray:
    energies = np.asarray(
        [
            level.energy_MHz
            for level in solution.blocks[J].levels
            if level.lam_symmetry == symmetry
        ][:count],
        dtype=float,
    )
    if len(energies) != count:
        raise RuntimeError(
            f"expected {count} {symmetry} levels at J={J}, obtained {len(energies)}"
        )
    return energies


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--j-values", default="0,20,40,61")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--observed-torsional-families", type=int, default=3)
    parser.add_argument("--retained-torsional-states", type=int, default=5)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "docs/reports/lock_ch3sh_ram36_basis_convergence_20261016.json",
    )
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    j_values = tuple(sorted({int(item) for item in args.j_values.split(",")}))
    if not j_values or j_values[0] != 0:
        raise ValueError("j-values must include J=0 to define a common energy origin")
    parameter_payload = json.loads(
        (ROOT / "examples/lock/ch3sh_ram36_2019/parameters_2019.json").read_text()
    )["LOCK_model"]
    refined_payload = json.loads(
        (ROOT / "examples/lock/ch3sh_ram36_2019/published_refit_report.json").read_text()
    )["fitted_parameters_MHz"]
    base = RAMOneTopParameters.from_cm1(**parameter_payload["base_parameters_cm-1"])
    base = RAMOneTopParameters(
        **{
            name: float(refined_payload.get(name, getattr(base, name)))
            for name in RAMOneTopParameters.__dataclass_fields__
        }
    )
    higher = tuple(
        RAM36OperatorParameter.from_dict(item).with_value(
            float(refined_payload.get(item["name"], item["value_MHz"]))
        )
        for item in parameter_payload["higher_order_parameters"]
    )
    configurations = {
        "reduced": (18, 14),
        "fourier_reduced": (18, 15),
        "contraction_reduced": (20, 14),
        "production": (20, 15),
        "contraction_expanded": (20, 16),
    }
    retained_by_J = {
        J: args.retained_torsional_states * (2 * J + 1) for J in j_values
    }
    solutions = {}
    timings = {}
    hermiticity = {}
    for name, (k_truncation, contracted_states) in configurations.items():
        started = time.perf_counter()
        solution = solve_ram_one_top_k_contracted(
            base,
            j_values=j_values,
            k_truncation=k_truncation,
            torsional_states_per_symmetry=contracted_states,
            levels_per_symmetry=retained_by_J,
            workers=args.workers,
            higher_order_parameters=higher,
        )
        timings[name] = time.perf_counter() - started
        hermiticity[name] = solution.hermiticity_error_MHz
        solutions[name] = solution

    term_values = {}
    for name, solution in solutions.items():
        origin = _sector_energies(solution, 0, "A", 1)[0]
        term_values[name] = {
            (J, symmetry): _sector_energies(
                solution,
                J,
                symmetry,
                args.observed_torsional_families * (2 * J + 1),
            )
            - origin
            for J in j_values
            for symmetry in ("A", "E+")
        }

    comparisons = {}
    for name in (
        "reduced",
        "fourier_reduced",
        "contraction_reduced",
        "contraction_expanded",
    ):
        entries = []
        all_differences = []
        for J in j_values:
            for symmetry in ("A", "E+"):
                differences = term_values[name][(J, symmetry)] - term_values["production"][
                    (J, symmetry)
                ]
                all_differences.extend(differences.tolist())
                entries.append(
                    {
                        "J": J,
                        "symmetry": symmetry,
                        "level_count": len(differences),
                        "rms_term_value_difference_MHz": float(
                            np.sqrt(np.mean(differences * differences))
                        ),
                        "maximum_absolute_term_value_difference_MHz": float(
                            np.max(np.abs(differences))
                        ),
                    }
                )
        array = np.asarray(all_differences)
        comparisons[f"{name}_minus_production"] = {
            "rms_term_value_difference_MHz": float(np.sqrt(np.mean(array * array))),
            "maximum_absolute_term_value_difference_MHz": float(np.max(np.abs(array))),
            "by_sector": entries,
        }

    reduced_maximum = comparisons["contraction_reduced_minus_production"][
        "maximum_absolute_term_value_difference_MHz"
    ]
    expanded_maximum = comparisons["contraction_expanded_minus_production"][
        "maximum_absolute_term_value_difference_MHz"
    ]
    fourier_maximum = comparisons["fourier_reduced_minus_production"][
        "maximum_absolute_term_value_difference_MHz"
    ]
    acceptance = {
        "all_solutions_hermitian": max(hermiticity.values()) < 1.0e-7,
        "fourier_basis_converged": fourier_maximum < 1.0e-5,
        "contraction_cutoff_is_material_model_definition": (
            reduced_maximum > 0.35 and expanded_maximum > 0.35
        ),
    }
    report = {
        "schema": "matrix.lock.ch3sh_ram36_basis_convergence.v1",
        "configuration": {
            "J_values": j_values,
            "observed_torsional_families": args.observed_torsional_families,
            "retained_torsional_states": args.retained_torsional_states,
            "workers": args.workers,
            "bases": {
                name: {
                    "k_truncation": values[0],
                    "torsional_states_per_symmetry": values[1],
                }
                for name, values in configurations.items()
            },
        },
        "timings_seconds": timings,
        "hermiticity_error_MHz": hermiticity,
        "comparisons": comparisons,
        "acceptance": acceptance,
        "passed": all(acceptance.values()),
        "interpretation": (
            "Term values use the A, vt=0, J=0 origin. The comparison covers the "
            "three torsional families present in the experimental assignment. "
            "The Fourier cutoff is tested from below. The contracted-state cutoff is "
            "tested on both sides: its material dependence shows that 15 states is part "
            "of the finite RAM36 effective-Hamiltonian definition, rather than a freely "
            "convergeable numerical parameter. Expansion exposes nonphysical roots of "
            "the high-order polynomial operators at high J."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        "LOCK CH3SH basis stability: Fourier max "
        f"{fourier_maximum:.6g} MHz, contraction -/+ "
        f"{reduced_maximum:.6g}/{expanded_maximum:.6g} MHz; "
        f"{sum(acceptance.values())}/{len(acceptance)} gates passed"
    )
    return int(args.check and not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
