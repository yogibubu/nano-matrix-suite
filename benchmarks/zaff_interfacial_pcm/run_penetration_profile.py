"""Frozen single-site result for the Gaussian interfacial image kernel."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from matrix_zaff import InterfacialPCMReactionField, PlanarDielectricInterface


HEIGHTS_BOHR = (0.02, 0.05, 0.10, 0.25, 0.50, 1.0, 2.0, 4.0, 8.0)


def run() -> dict[str, object]:
    width_bohr = 1.25
    dielectric = 12.0
    charge_e = 1.0
    field = InterfacialPCMReactionField(
        PlanarDielectricInterface(
            origin_bohr=np.zeros(3),
            normal=np.asarray((0.0, 0.0, 1.0)),
            substrate_dielectric=dielectric,
        ),
        gaussian_widths_bohr=width_bohr,
    )
    factor = field.interface.image_factor
    rows: list[dict[str, float]] = []
    for height in HEIGHTS_BOHR:
        coordinates = np.asarray(((0.0, 0.0, height),))
        gaussian = field.reaction_energy(coordinates, np.asarray((charge_e,)))
        point = 0.5 * factor * charge_e**2 / (2.0 * height)
        rows.append(
            {
                "height_bohr": height,
                "gaussian_energy_hartree": gaussian,
                "point_energy_hartree": point,
                "gaussian_to_point_ratio": gaussian / point,
            }
        )
    contact_limit = 0.5 * factor * charge_e**2 / (
        width_bohr * math.sqrt(math.pi)
    )
    return {
        "schema": "matrix.zaff.interfacial_penetration_profile.v1",
        "substrate_dielectric": dielectric,
        "charge_e": charge_e,
        "gaussian_width_bohr": width_bohr,
        "analytic_contact_limit_hartree": contact_limit,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "benchmarks/zaff_interfacial_pcm/penetration_profile_results.json"
        ),
    )
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(run(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
