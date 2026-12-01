#!/usr/bin/env python3
"""Compare naphthalene MP2 energy curvatures with the analytic Hessian."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from matrix_chem import read_xyzin_geometry
from matrix_gaussian import hessian_input_from_gaussian_log
from matrix_gf import gf_from_hessian_input_and_gic_definition
from matrix_gf.internal import BOHR_TO_ANGSTROM
from matrix_smith import read_gic_definition_from_xyzin


def main() -> None:
    root = Path(
        "one-link-jobs/naphthalene-mp2-sonic-curvature-clean"
    ).resolve()
    xyzin = root / "outputs/naphthalene-mp2-current.xyzin"
    run_name = sys.argv[1] if len(sys.argv) > 1 else "final-symmetry-reduced-diagonal"
    numerical_payload = json.loads((root / "runs" / run_name / "sonic-hessian-gf.json").read_text())
    numerical = np.asarray(
        numerical_payload["force_constants_hartree_per_sonic_unit2"], dtype=float
    )
    hessian_input = hessian_input_from_gaussian_log(
        root / "reference/naphthalene-mp2-analytic-frequency.log"
    )
    definition = read_gic_definition_from_xyzin(xyzin)
    geometry = read_xyzin_geometry(xyzin)
    analytic_gf = gf_from_hessian_input_and_gic_definition(
        hessian_input,
        definition,
        coordinates_angstrom=geometry.coordinates_angstrom,
        block_by_irrep=True,
    )
    # MATRIX-GF currently stores internal force constants in the Cartesian-
    # Angstrom convention. Direct energy curvatures are Hartree per declared
    # SONIC unit squared, so the Cartesian Hessian transformation requires the
    # explicit Angstrom-to-bohr factor on both sides.
    analytic = np.asarray(analytic_gf.force_constants, dtype=float) / BOHR_TO_ANGSTROM**2
    rows = []
    for index, gic in enumerate(definition.gics):
        numerical_value = float(numerical[index, index])
        analytic_value = float(analytic[index, index])
        error = numerical_value - analytic_value
        rows.append(
            {
                "index": index + 1,
                "name": str(gic.name or gic.identifier),
                "family": str(gic.family),
                "irrep": str(gic.irrep),
                "numerical": numerical_value,
                "analytic": analytic_value,
                "error": error,
                "relative_error": error / analytic_value if analytic_value else None,
            }
        )
    for row in rows:
        print(
            f"{row['index']:2d} {row['name']:14s} {row['family']:18s} "
            f"{row['irrep']:4s} num={row['numerical']: .8f} "
            f"ana={row['analytic']: .8f} rel={row['relative_error']: .2%}"
        )
    groups = {
        "all": rows,
        "out_of_plane": [
            row
            for row in rows
            if "OUT_OF_PLANE" in row["family"].upper()
            or "PUCKER" in row["family"].upper()
        ],
        "other": [
            row
            for row in rows
            if "OUT_OF_PLANE" not in row["family"].upper()
            and "PUCKER" not in row["family"].upper()
        ],
    }
    statistics = {}
    for label, subset in groups.items():
        relative = np.asarray([abs(row["relative_error"]) for row in subset])
        absolute = np.asarray([abs(row["error"]) for row in subset])
        statistics[label] = {
            "count": len(subset),
            "mean_absolute_relative_error": float(relative.mean()),
            "maximum_absolute_relative_error": float(relative.max()),
            "mean_absolute_error": float(absolute.mean()),
            "maximum_absolute_error": float(absolute.max()),
        }
        print(label, statistics[label])
    report = {
        "schema": "matrix.naphthalene.sonic_curvature_comparison.v1",
        "analytic_conversion": (
            "GF internal Hessian multiplied by angstrom_to_bohr^2 to match "
            "direct energy curvature in declared SONIC units"
        ),
        "statistics": statistics,
        "rows": rows,
    }
    (root / "reports" / f"{run_name}-curvature-comparison.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
