"""Fit additional one-mode components of a reduced LOCK surface."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from matrix_gf import fit_reduced_anharmonic_path_surface


CM_PER_HARTREE = 219474.6313705


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--energies", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--maximum-degree", type=int, default=4)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    energy_record = json.loads(args.energies.read_text(encoding="utf-8"))
    path = np.asarray(plan["path_coordinates_sqrt_amu_angstrom"], dtype=float)
    energies = np.asarray(energy_record["energies_hartree"], dtype=float)
    if energies.shape != (len(plan["samples"]),):
        raise ValueError("electronic energies do not match the n-mode plan")

    fitted_components = []
    for component in plan["components"]:
        indices = [
            index for index, sample in enumerate(plan["samples"])
            if sample["component"] == component["component"]
        ]
        samples = [plan["samples"][index] for index in indices]
        points_per_path = len(samples) // len(path)
        points = np.asarray([
            sample["dimensionless_transverse_coordinates"]
            for sample in samples[:points_per_path]
        ], dtype=float)
        surface = fit_reduced_anharmonic_path_surface(
            path,
            points,
            energies[indices].reshape(len(path), points_per_path) * CM_PER_HARTREE,
            np.asarray(component["frequencies_cm-1"], dtype=float)[:, None],
            [component["transverse_mode_one_based"] - 1],
            coordinate_symmetry=np.asarray(component["coordinate_symmetry"], dtype=int),
            maximum_degree=args.maximum_degree,
        )
        fitted_components.append(surface.to_dict())
    result = {
        "schema": "matrix.lock.nmode_path_surface.v1",
        "sampling_schema": plan["schema"],
        "energy_schema": energy_record["schema"],
        "electronic_model": energy_record["electronic_model"],
        "components": fitted_components,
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
        "modes": [
            item["active_transverse_modes_one_based"][0]
            for item in fitted_components
        ],
        "maximum_fit_rms_cm-1": result["maximum_fit_rms_cm-1"],
        "maximum_fit_error_cm-1": result["maximum_fit_error_cm-1"],
    }, indent=2))


if __name__ == "__main__":
    main()
