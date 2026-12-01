"""Fit a symmetry-adapted reduced transverse surface for LOCK."""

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
    samples = plan["samples"]
    points_per_path = len(samples) // len(path)
    points = np.asarray([
        item["dimensionless_transverse_coordinates"]
        for item in samples[:points_per_path]
    ], dtype=float)
    for index, item in enumerate(samples):
        expected = points[index % points_per_path]
        if not np.allclose(
            item["dimensionless_transverse_coordinates"], expected,
            atol=1.0e-12, rtol=0.0,
        ):
            raise ValueError("transverse sampling order differs between path images")
    energies = np.asarray(energy_record["energies_hartree"], dtype=float)
    if energies.shape != (len(samples),):
        raise ValueError("electronic energies do not match the sampling plan")
    surface = fit_reduced_anharmonic_path_surface(
        path,
        points,
        energies.reshape(len(path), points_per_path) * CM_PER_HARTREE,
        np.asarray(plan["frequencies_cm-1"], dtype=float),
        np.asarray(plan["selected_transverse_modes_one_based"], dtype=int) - 1,
        coordinate_symmetry=np.asarray(plan["coordinate_symmetry"], dtype=int),
        maximum_degree=args.maximum_degree,
    )
    result = surface.to_dict()
    result.update({
        "sampling_schema": plan["schema"],
        "energy_schema": energy_record["schema"],
        "electronic_model": energy_record["electronic_model"],
        "maximum_fit_rms_cm-1": float(np.max(surface.fit_rms_cm)),
        "maximum_fit_error_cm-1": float(np.max(surface.fit_maximum_error_cm)),
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "maximum_fit_rms_cm-1": result["maximum_fit_rms_cm-1"],
        "maximum_fit_error_cm-1": result["maximum_fit_error_cm-1"],
    }, indent=2))


if __name__ == "__main__":
    main()
