"""Fit pure two-mode increments after subtracting lower-order surfaces."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from matrix_gf import fit_reduced_interaction_path_surface


CM_PER_HARTREE = 219474.6313705


def coordinate_key(values) -> tuple[float, ...]:
    return tuple(round(float(value), 12) for value in values)


def sample_energy_lookup(plan: dict, record: dict) -> dict[tuple[int, int, tuple[float, ...]], float]:
    energies = np.asarray(record["energies_hartree"], dtype=float)
    if energies.shape != (len(plan["samples"]),):
        raise ValueError("electronic energies do not match their sampling plan")
    return {
        (int(sample.get("component", 0)), int(sample["path_index"]),
         coordinate_key(sample["dimensionless_transverse_coordinates"])): (
             np.nan if energy is None else float(energy)
         )
        for sample, energy in zip(plan["samples"], energies, strict=True)
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--energies", type=Path, required=True)
    parser.add_argument("--anchor-plan", type=Path, required=True)
    parser.add_argument("--anchor-energies", type=Path, required=True)
    parser.add_argument("--one-mode-plan", type=Path, nargs="+", required=True)
    parser.add_argument("--one-mode-energies", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--maximum-degree", type=int, default=4)
    args = parser.parse_args()

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    record = json.loads(args.energies.read_text(encoding="utf-8"))
    anchor_plan = json.loads(args.anchor_plan.read_text(encoding="utf-8"))
    anchor_record = json.loads(args.anchor_energies.read_text(encoding="utf-8"))
    if len(args.one_mode_plan) != len(args.one_mode_energies):
        raise ValueError("one-mode plans and energy records must be paired")
    one_mode_records = [
        (
            json.loads(plan_path.read_text(encoding="utf-8")),
            json.loads(energy_path.read_text(encoding="utf-8")),
        )
        for plan_path, energy_path in zip(
            args.one_mode_plan, args.one_mode_energies, strict=True,
        )
    ]
    if plan.get("schema") != "matrix.lock.nmode_interaction_sampling.v1":
        raise ValueError("unsupported n-mode interaction sampling schema")

    pair_lookup = sample_energy_lookup(plan, record)
    anchor_lookup = sample_energy_lookup(anchor_plan, anchor_record)
    anchor_modes = anchor_plan["selected_transverse_modes_one_based"]
    one_mode_sources = {}
    for one_mode_plan, one_mode_record in one_mode_records:
        lookup = sample_energy_lookup(one_mode_plan, one_mode_record)
        for item in one_mode_plan["components"]:
            mode = int(item["transverse_mode_one_based"])
            if mode in one_mode_sources:
                raise ValueError(f"duplicate one-mode lower-order source for mode {mode}")
            one_mode_sources[mode] = (lookup, int(item["component"]))
    path = np.asarray(plan["path_coordinates_sqrt_amu_angstrom"], dtype=float)
    fitted_components = []
    maximum_origin_mismatch = 0.0

    def lower_order_energy(mode: int, path_index: int, coordinate: float) -> float:
        if mode in anchor_modes:
            values = [0.0] * len(anchor_modes)
            values[anchor_modes.index(mode)] = coordinate
            key = (0, path_index, coordinate_key(values))
            if key in anchor_lookup:
                return anchor_lookup[key]
        if mode in one_mode_sources:
            lookup, component_index = one_mode_sources[mode]
            return lookup[
                (component_index, path_index, (round(coordinate, 12),))
            ]
        raise ValueError(f"lower-order plans do not contain mode {mode}")

    for component in plan["components"]:
        component_index = int(component["component"])
        first_mode, second_mode = component["active_transverse_modes_one_based"]
        samples = [
            sample for sample in plan["samples"]
            if int(sample["component"]) == component_index
        ]
        points_per_path = len(samples) // len(path)
        points = np.asarray([
            sample["dimensionless_transverse_coordinates"]
            for sample in samples[:points_per_path]
        ], dtype=float)
        interactions = np.empty((len(path), points_per_path))
        for path_index in range(len(path)):
            origin_anchor = lower_order_energy(first_mode, path_index, 0.0)
            origin_partner = lower_order_energy(second_mode, path_index, 0.0)
            maximum_origin_mismatch = max(
                maximum_origin_mismatch, abs(origin_anchor - origin_partner),
            )
            origin = 0.5 * (origin_anchor + origin_partner)
            for point_index, point in enumerate(points):
                pair_energy = pair_lookup[
                    (component_index, path_index, coordinate_key(point))
                ]
                anchor_energy = lower_order_energy(
                    first_mode, path_index, float(point[0]),
                )
                partner_energy = lower_order_energy(
                    second_mode, path_index, float(point[1]),
                )
                interactions[path_index, point_index] = (
                    pair_energy - anchor_energy - partner_energy + origin
                ) * CM_PER_HARTREE
        if maximum_origin_mismatch * CM_PER_HARTREE > 1.0e-4:
            raise ValueError("lower-order electronic origins are inconsistent")
        surface = fit_reduced_interaction_path_surface(
            path, points, interactions,
            np.asarray(component["active_transverse_modes_one_based"], dtype=int) - 1,
            coordinate_symmetry=np.asarray(component["coordinate_symmetry"], dtype=int),
            maximum_degree=args.maximum_degree,
        )
        fitted_components.append(surface.to_dict())
    result = {
        "schema": "matrix.lock.nmode_interaction_path_surface.v1",
        "sampling_schema": plan["schema"],
        "energy_schema": record["schema"],
        "electronic_model": record["electronic_model"],
        "components": fitted_components,
        "missing_electronic_points_completed_by_surface_fit": int(sum(
            value is None for value in record["energies_hartree"]
        )),
        "maximum_lower_order_origin_mismatch_cm-1": (
            maximum_origin_mismatch * CM_PER_HARTREE
        ),
        "maximum_fit_rms_cm-1": max(
            float(np.max(item["fit_rms_cm-1"])) for item in fitted_components
        ),
        "maximum_fit_error_cm-1": max(
            float(np.max(item["fit_maximum_error_cm-1"]))
            for item in fitted_components
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "pairs_one_based": [item["active_transverse_modes_one_based"]
                            for item in fitted_components],
        "maximum_fit_rms_cm-1": result["maximum_fit_rms_cm-1"],
        "maximum_fit_error_cm-1": result["maximum_fit_error_cm-1"],
        "maximum_lower_order_origin_mismatch_cm-1": (
            result["maximum_lower_order_origin_mismatch_cm-1"]
        ),
    }, indent=2))


if __name__ == "__main__":
    main()
