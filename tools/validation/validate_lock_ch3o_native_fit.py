#!/usr/bin/env python3
"""Validate general native CALPGM fitting on the 970-component CH3O set."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import time

from matrix_rovib import (
    assign_calpgm_aggregate_eigenvectors,
    build_calpgm_native_fit_observations,
    collapse_calpgm_native_blends,
    fit_calpgm_native,
    read_calpgm_aggregate_map,
    read_calpgm_assigned_lines,
    read_calpgm_parameters,
    solve_calpgm_native,
)


ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests/fixtures/lock"


def _spfit_final_errors(path: Path) -> dict[str, float]:
    pattern = re.compile(
        r"^\s*\d+\s+-?\d+\s+(\S+)\s+"
        r"[-+]?\d+(?:\.\d+)?\(\s*(\d+)\)(?:E([-+]?\d+))?"
    )
    errors: dict[str, float] = {}
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = pattern.match(raw)
        if match is None:
            continue
        label, digits, exponent = match.groups()
        mantissa = raw.split(label, 1)[1].split("(", 1)[0].strip()
        decimal_places = len(mantissa.split(".", 1)[1]) if "." in mantissa else 0
        errors[label] = int(digits) * 10.0 ** (int(exponent or 0) - decimal_places)
    return errors


def _observations(model, aggregate_map, lines):
    maximum_f = max(
        int(side["F"])
        for line in lines
        for side in (line["upper"], line["lower"])
        if line["frequency_MHz"] != 0.0
    )
    solved = solve_calpgm_native(
        model,
        F_values=range(maximum_f + 1),
        aggregate_map=aggregate_map,
        levels_per_block=None,
        workers=4,
        blas_threads=1,
        matrix_free_threshold=2048,
    )
    assignments = []
    for block in solved.blocks:
        coupled = solved.compiled_blocks[block.J].coupled_block
        assignments.extend(assign_calpgm_aggregate_eigenvectors(
            block.vectors, coupled.basis_labels, block=block.J
        ))
    components = build_calpgm_native_fit_observations(lines, assignments)
    return components, collapse_calpgm_native_blends(components)


def _run(model, aggregate_map, observations, variables, errors, *, qm: bool):
    defaults = {str(row["label"]): float(row["value"]) for row in model["parameters"]}
    scales = {
        name: max(errors.get(name, 0.0), abs(defaults[name]) * 1.0e-11, 1.0e-12)
        for name in variables
    }
    amplitude = 0.20 if qm else 0.10
    initial = {
        name: defaults[name] + (1.0 if index % 2 == 0 else -1.0) * amplitude * scales[name]
        for index, name in enumerate(variables)
    }
    request = {
        "schema": "matrix.lock.calpgm_native_fit.v1",
        "variables": variables,
        "scales": scales,
        "initial_parameters": initial,
        "observations": observations,
        "loss": "linear",
        "maximum_evaluations": 16,
        "function_tolerance": 1.0e-8,
        "step_tolerance": 1.0e-8,
        "gradient_tolerance": 1.0e-8,
        "workers": 4,
        "blas_threads": 1,
        "matrix_free_threshold": 2048,
        "relative_rank_tolerance": 1.0e-10,
    }
    if qm:
        parameters = [
            {
                "path": f"calpgm.parameters.{name}",
                "name": name,
                "value": initial[name],
                "sigma": 25.0 * scales[name],
                "fit": True,
                "use_as_prior": False,
            }
            for name in variables
        ]
        request["qm_seed"] = {
            "schema": "matrix.lock.qm_seed.v1",
            "method": "general synthetic QM uncertainty envelope",
            "parameters": parameters,
            "predicates": [
                {
                    "name": f"qm:{name}",
                    "path_pattern": f"calpgm.parameters.{name}",
                    "sigma": 25.0 * scales[name],
                }
                for name in variables
            ],
        }
    started = time.perf_counter()
    result = fit_calpgm_native(model, request, aggregate_map=aggregate_map)
    result["wall_seconds"] = time.perf_counter() - started
    result["start_offset_in_spfit_sigma"] = amplitude
    return result


def _statistical_comparison(result, reference, errors):
    rows = []
    for name in result["variables"]:
        sigma = float(errors.get(name, 0.0))
        delta = float(result["parameters"][name] - reference[name])
        rows.append({
            "parameter": name,
            "LOCK": float(result["parameters"][name]),
            "SPFIT": float(reference[name]),
            "LOCK_standard_error": result["parameter_standard_errors"][name],
            "SPFIT_standard_error": sigma,
            "LOCK_minus_SPFIT": delta,
            "difference_in_SPFIT_sigma": delta / sigma if sigma > 0.0 else None,
        })
    strongest = []
    for i, left in enumerate(result["variables"]):
        for j in range(i):
            strongest.append({
                "left": left,
                "right": result["variables"][j],
                "correlation": float(result["correlation"][i][j]),
            })
    strongest.sort(key=lambda row: abs(row["correlation"]), reverse=True)
    finite_z = [
        abs(row["difference_in_SPFIT_sigma"])
        for row in rows if row["difference_in_SPFIT_sigma"] is not None
    ]
    return {
        "parameters": rows,
        "maximum_absolute_difference_in_SPFIT_sigma": max(finite_z, default=0.0),
        "strongest_correlations": strongest[:10],
        "rank": result["identifiability"]["rank"],
        "augmented_rank": result["identifiability"]["augmented_rank"],
        "weak_parameter_combinations": result["identifiability"]["weak_parameter_combinations"],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    par = FIXTURES / "ch3o_2025_spfit.par"
    fit = FIXTURES / "ch3o_2025_spfit.fit"
    lin = FIXTURES / "ch3o_2025_spfit.lin"
    model = read_calpgm_parameters(par)
    aggregate_map = read_calpgm_aggregate_map(fit)
    lines = read_calpgm_assigned_lines(lin)
    components, observations = _observations(model, aggregate_map, lines)
    ratio = {
        str(row["label"])
        for row in model["parameters"]
        if bool(row.get("ratio_constrained", False))
    }
    variables = [
        str(row["label"])
        for row in model["parameters"]
        if str(row["label"]) not in ratio
        and abs(float(row.get("uncertainty_or_constraint", 1.0e35))) >= 1.0e20
    ]
    errors = _spfit_final_errors(fit)
    reference = {
        str(row["label"]): float(row["value"]) for row in model["parameters"]
    }
    experimental = _run(
        model, aggregate_map, observations, variables, errors, qm=False
    )
    qm_seeded = _run(model, aggregate_map, observations, variables, errors, qm=True)
    payload = {
        "schema": "matrix.lock.ch3o_native_fit_validation.v1",
        "source": {
            "par": str(par.relative_to(ROOT)),
            "fit": str(fit.relative_to(ROOT)),
            "lin": str(lin.relative_to(ROOT)),
        },
        "component_count": len(components),
        "unresolved_observation_count": len(observations),
        "variable_count": len(variables),
        "ratio_constrained_parameters": sorted(ratio),
        "spfit_rms_MHz": 0.097572,
        "perturbed_experimental_fit": experimental,
        "qm_predicate_fit": qm_seeded,
        "statistical_comparison": {
            "perturbed_experimental_fit": _statistical_comparison(
                experimental, reference, errors
            ),
            "qm_predicate_fit": _statistical_comparison(
                qm_seeded, reference, errors
            ),
            "multiple_start_parameter_rms_in_SPFIT_sigma": math.sqrt(
                sum(
                    ((experimental["parameters"][name]
                      - qm_seeded["parameters"][name]) / errors[name]) ** 2
                    for name in variables if errors.get(name, 0.0) > 0.0
                ) / sum(errors.get(name, 0.0) > 0.0 for name in variables)
            ),
        },
    }
    payload["passed"] = bool(
        len(components) == 970
        and len(observations) == 629
        and experimental["status"] == "converged"
        and qm_seeded["status"] == "converged"
        and experimental["rms_residual_MHz"] < 0.11
        and qm_seeded["rms_residual_MHz"] < 0.11
        and experimental["identifiability"]["rank"] >= len(variables) - 1
        and qm_seeded["identifiability"]["augmented_rank"] == len(variables)
        and qm_seeded["predicate_count"] == len(variables)
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"CH3O native fit: {len(components)} components/{len(observations)} features, "
        f"RMS={experimental['rms_residual_MHz']:.6f}/{qm_seeded['rms_residual_MHz']:.6f} MHz, "
        f"passed={payload['passed']}"
    )
    return int(args.check and not payload["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
