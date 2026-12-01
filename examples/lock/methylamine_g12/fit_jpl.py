#!/usr/bin/env python3
"""Run the native LOCK fit of the public JPL methylamine line set."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from matrix_rovib import (
    assign_calpgm_aggregate_eigenvectors,
    calpgm_wang_transform,
    collapse_calpgm_native_blends,
    fit_calpgm_native,
    read_calpgm_assigned_lines_auto,
    read_calpgm_parameters,
    solve_calpgm_native,
)
from matrix_rovib.calpgm_native import calpgm_vibrational_l_values


CM_TO_MHZ = 29979.2458
HERE = Path(__file__).resolve().parent


def _source_fingerprints(paths):
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in paths
    }


def _prepared_observations(model, lines, catalog_path, source_paths, cache_path):
    fingerprints = _source_fingerprints(source_paths)
    if cache_path.is_file():
        saved = json.loads(cache_path.read_text(encoding="utf-8"))
        if (
            saved.get("schema") == "matrix.lock.prepared_assignments.v1"
            and saved.get("source_sha256") == fingerprints
        ):
            return saved["observations"], saved["assignment"], True
    observations, assignment = _reference_assignments(
        model, lines, _catalog(catalog_path)
    )
    cache_path.write_text(
        json.dumps({
            "schema": "matrix.lock.prepared_assignments.v1",
            "source_sha256": fingerprints,
            "observations": observations,
            "assignment": assignment,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    return observations, assignment, False


def _catalog(path: Path):
    transitions = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            frequency = float(raw[:13])
            lower_energy = float(raw[31:41]) * CM_TO_MHZ
            upper = tuple(int(raw[55 + offset:57 + offset]) for offset in range(0, 6, 2))
            lower = tuple(int(raw[67 + offset:69 + offset]) for offset in range(0, 6, 2))
        except (ValueError, IndexError):
            continue
        transitions.append({
            "upper": upper,
            "lower": lower,
            "frequency_MHz": frequency,
            "upper_energy_MHz": lower_energy + frequency,
            "lower_energy_MHz": lower_energy,
        })
    if not transitions:
        raise ValueError(f"no JPL catalog transitions in {path}")
    return transitions


def _parameter_keys(parameters):
    counts = {}
    result = []
    for index, parameter in enumerate(parameters):
        base = str(parameter.get("label") or abs(int(parameter["identifier"]))).strip()
        count = counts.get(base, 0)
        counts[base] = count + 1
        result.append(base if count == 0 else f"{base}@{abs(int(parameter['identifier']))}:{index}")
    return tuple(result)


def _reference_assignments(model, lines, catalog):
    state_count = abs(int(model["options"][0]["nvib"]))
    blocks = sorted({value for row in lines for value in (row["upper"]["q0"], row["lower"]["q0"])})
    solved = solve_calpgm_native(
        model, J_values=blocks, levels_per_block=None, workers=4,
        blas_threads=1, matrix_free_threshold=2048,
    )
    energies = {block.J: block.energies_MHz for block in solved.blocks}
    l_values = calpgm_vibrational_l_values(model["options"], state_count)
    candidates = defaultdict(list)
    projection = []
    for block in solved.blocks:
        signed_k, wang = calpgm_wang_transform(block.J)
        coefficients = np.kron(np.eye(state_count), wang).conj().T @ block.vectors
        labels = [
            {
                "N": block.J,
                # CALPGM prints E-symmetry states with positive K.  The two
                # Wang branches consequently share one nominal catalog label.
                "K": abs(k) if l_values[vibration] else k,
                "v": vibration,
                "nn": 0,
                "F": block.J,
            }
            for vibration in range(state_count)
            for k in signed_k
        ]
        assigned = assign_calpgm_aggregate_eigenvectors(
            coefficients, labels, block=block.J, allow_duplicate_labels=True
        )
        for item in assigned:
            candidates[tuple(item["state_key"][:3])].append(item["eigenvector_index"])
            projection.append(float(item["projection"]))

    catalog_by_labels = defaultdict(list)
    state_energy_errors = []
    for row in catalog:
        upper_levels = candidates.get(row["upper"], ())
        lower_levels = candidates.get(row["lower"], ())
        if not upper_levels or not lower_levels:
            continue
        upper_level = min(
            upper_levels,
            key=lambda level: abs(energies[row["upper"][0]][level] - row["upper_energy_MHz"]),
        )
        lower_level = min(
            lower_levels,
            key=lambda level: abs(energies[row["lower"][0]][level] - row["lower_energy_MHz"]),
        )
        state_energy_errors.extend((
            abs(energies[row["upper"][0]][upper_level] - row["upper_energy_MHz"]),
            abs(energies[row["lower"][0]][lower_level] - row["lower_energy_MHz"]),
        ))
        catalog_by_labels[(row["upper"], row["lower"])].append(
            (row["frequency_MHz"], upper_level, lower_level)
        )

    components = []
    catalog_selected = 0
    ambiguity_selected = 0
    for row in lines:
        upper = tuple(row["upper"][f"q{index}"] for index in range(3))
        lower = tuple(row["lower"][f"q{index}"] for index in range(3))
        catalog_candidates = catalog_by_labels.get((upper, lower), ())
        if catalog_candidates:
            _frequency, upper_level, lower_level = min(
                catalog_candidates,
                key=lambda item: abs(item[0] - row["frequency_MHz"]),
            )
            catalog_selected += 1
        else:
            pairs = [
                (upper_level, lower_level)
                for upper_level in candidates.get(upper, ())
                for lower_level in candidates.get(lower, ())
            ]
            if not pairs:
                raise KeyError(f"no native candidates for transition {upper} <- {lower}")
            upper_level, lower_level = min(
                pairs,
                key=lambda pair: abs(
                    energies[upper[0]][pair[0]] - energies[lower[0]][pair[1]]
                    - row["frequency_MHz"]
                ),
            )
            ambiguity_selected += 1
        components.append({
            "label": row["label"],
            "upper": {"F": upper[0], "level": int(upper_level)},
            "lower": {"F": lower[0], "level": int(lower_level)},
            "upper_state_key": [*upper, 0, upper[0]],
            "lower_state_key": [*lower, 0, lower[0]],
            "frequency_MHz": float(row["frequency_MHz"]),
            "uncertainty_MHz": float(row["uncertainty_MHz"]),
            "blend_weight": 1.0 if row.get("weight") is None else float(row["weight"]),
        })
    diagnostics = {
        "catalog_selected_components": catalog_selected,
        "ambiguity_selected_components": ambiguity_selected,
        "minimum_projection": min(projection),
        "median_projection": float(np.median(projection)),
        "catalog_state_energy_error_MHz": {
            "median": float(np.median(state_energy_errors)),
            "p99": float(np.quantile(state_energy_errors, 0.99)),
            "maximum": max(state_energy_errors),
        },
    }
    return collapse_calpgm_native_blends(components), diagnostics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=HERE / "jpl_native_fit.json")
    parser.add_argument("--checkpoint", type=Path, default=HERE / "jpl_native_fit.checkpoint.json")
    parser.add_argument(
        "--preparation-cache",
        type=Path,
        default=HERE / "jpl_native_fit.prepared.json",
    )
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--maximum-evaluations", type=int, default=12)
    args = parser.parse_args()

    model = read_calpgm_parameters(args.source_dir / "c031008.par")
    lines = read_calpgm_assigned_lines_auto(args.source_dir / "c031008.lin")
    source_paths = tuple(
        args.source_dir / name for name in ("c031008.par", "c031008.lin", "c031008.cat")
    )
    observations, assignment, reused_preparation = _prepared_observations(
        model,
        lines,
        args.source_dir / "c031008.cat",
        source_paths,
        args.preparation_cache,
    )
    if args.prepare_only:
        print(
            f"prepared {len(observations)} observations "
            f"(cache_reused={reused_preparation})"
        )
        return 0
    keys = _parameter_keys(model["parameters"])
    variables = [
        key for key, row in zip(keys, model["parameters"], strict=True)
        if not row.get("ratio_constrained")
        and abs(float(row.get("uncertainty_or_constraint", 0.0))) >= 1.0e20
    ]
    defaults = {
        key: float(row["value"])
        for key, row in zip(keys, model["parameters"], strict=True)
    }
    scales = {
        name: max(abs(defaults[name]) * 1.0e-4, 1.0e-10)
        for name in variables
    }
    request = {
        "schema": "matrix.lock.calpgm_native_fit.v1",
        "variables": variables,
        "scales": scales,
        "observations": observations,
        "loss": "linear",
        "maximum_evaluations": args.maximum_evaluations,
        "function_tolerance": 1.0e-9,
        "step_tolerance": 1.0e-9,
        "gradient_tolerance": 1.0e-9,
        "relative_rank_tolerance": 1.0e-10,
        "tracking_buffer": 4,
        "workers": 4,
        "blas_threads": 1,
        "matrix_free_threshold": 2048,
    }
    started = time.perf_counter()
    result = fit_calpgm_native(model, request, checkpoint=args.checkpoint)
    payload = {
        "schema": "matrix.lock.methylamine_native_fit.v1",
        "source": "JPL species 31008 assigned experimental transitions",
        "assignment": assignment,
        "reused_preparation": reused_preparation,
        "component_count": len(lines),
        "observation_count": len(observations),
        "fit": result,
        "wall_seconds": time.perf_counter() - started,
    }
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"methylamine native fit: status={result['status']} "
        f"rms={result['rms_residual_MHz']:.6g} MHz "
        f"nrms={result['normalized_rms']:.6g} evaluations={result['evaluations']}"
    )
    return 0 if result["status"] == "converged" else 1


if __name__ == "__main__":
    raise SystemExit(main())
