#!/usr/bin/env python3
"""Reproject saved Cartesian ring-scan points onto the current CHARM contract."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
for package_source in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(package_source))

from matrix_architect import (  # noqa: E402
    build_zaff_anharmonic_plan,
    build_zaff_local_sonic_definition,
    ring_puckering_charts_from_anharmonic_model,
)
from matrix_smith import evaluate_gic_values  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scan_directory", nargs="+", type=Path)
    parser.add_argument("--ring-index", type=int, default=0)
    return parser


def main() -> int:
    args = _parser().parse_args()
    updated_points = 0
    for directory in (path.resolve() for path in args.scan_directory):
        manifest_path = directory / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        source = Path(str(manifest["source_xyzin"])).resolve()
        definition, audit = build_zaff_local_sonic_definition(
            source, ring_puckering_model="charm"
        )
        reference = np.asarray(definition.reference_coordinates_angstrom, dtype=float)
        plan = build_zaff_anharmonic_plan(definition, reference)
        charts = ring_puckering_charts_from_anharmonic_model(plan)
        if args.ring_index < 0 or args.ring_index >= len(charts):
            raise ValueError("ring index is outside the available CHARM charts")
        chart = charts[args.ring_index]
        indices = np.asarray(chart.source_coordinate_indices, dtype=int)

        for record in manifest["points"]:
            request_path = directory / str(record["request"])
            request = json.loads(request_path.read_text(encoding="utf-8"))
            coordinates = np.asarray(request["coordinates_angstrom"], dtype=float)
            values = np.asarray(
                evaluate_gic_values(definition, coordinates_angstrom=coordinates),
                dtype=float,
            )[indices]
            readable = chart.readable_coordinates(values)
            constraints = [
                {
                    "basis": "SONIC_LOCAL_CHARM",
                    "coordinate_index": int(index),
                    "coordinate_identifier": str(name),
                    "target_value": float(value),
                    "unit": "angstrom",
                }
                for index, name, value in zip(
                    chart.source_coordinate_indices,
                    chart.source_coordinate_names,
                    values,
                    strict=True,
                )
            ]
            request["constraints"] = constraints
            request_path.write_text(
                json.dumps(request, indent=2) + "\n",
                encoding="utf-8",
            )

            record.update(
                {
                    "purpose": "CHARM_CARTESIAN_QM_LANDMARK",
                    "amplitude": float(readable["amplitude"]),
                    "azimuth_radian": float(readable["azimuth_radian"]),
                    "azimuth_degree": float(readable["azimuth_degree"]),
                    "polar_radian": readable.get("polar_radian"),
                    "polar_degree": readable.get("polar_degree"),
                    "target_native_components": values.tolist(),
                    "achieved_native_components": values.tolist(),
                    "residual_norm": 0.0,
                    "coordinate_chart": "CHARM",
                    "component_unit": "angstrom",
                }
            )
            updated_points += 1

        manifest["ring_puckering_model"] = "CHARM"
        manifest["ring_component_unit"] = "angstrom"
        manifest["ring_definition_audit"] = dict(audit)
        manifest_path.write_text(
            json.dumps(manifest, indent=2) + "\n",
            encoding="utf-8",
        )
    print(
        json.dumps(
            {
                "scan_directories": len(args.scan_directory),
                "updated_points": updated_points,
                "ring_puckering_model": "CHARM",
                "ring_component_unit": "angstrom",
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
