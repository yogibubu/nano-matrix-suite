#!/usr/bin/env python3
"""Audit realized SONIC displacements in the naphthalene Hessian campaign."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from matrix_smith import evaluate_gic_values, read_gic_definition_from_xyzin


def main() -> None:
    root = Path("one-link-jobs/naphthalene-mp2-sonic-curvature-clean").resolve()
    run = root / "runs/final-symmetry-reduced-diagonal"
    definition = read_gic_definition_from_xyzin(root / "outputs/naphthalene-mp2-current.xyzin")
    plan = json.loads((run / "sonic-hessian-plan.json").read_text())
    records = []
    values = []
    for index, point in enumerate(plan["points"]):
        record = json.loads(
            (run / "evaluation-service/points" / f"eval_{index:05d}.json").read_text()
        )
        coordinates = np.asarray(record["backend_coordinates_angstrom"], dtype=float)
        values.append(np.asarray(evaluate_gic_values(definition, coordinates_angstrom=coordinates)))
        records.append(record)
    center = values[0]
    rows = []
    for index, (point, value) in enumerate(zip(plan["points"][1:], values[1:], strict=True), 1):
        target = np.asarray(point["displacement"], dtype=float)
        delta = value - center
        active = int(point["active_coordinates"][0])
        intended = float(target[active])
        realized = float(delta[active])
        leakage = np.delete(delta - target, active)
        row = {
            "point": point["key"],
            "coordinate": definition.gics[active].name,
            "family": definition.gics[active].family,
            "irrep": definition.gics[active].irrep,
            "intended": intended,
            "realized": realized,
            "realized_over_intended": realized / intended,
            "maximum_other_coordinate_residual": float(np.max(np.abs(leakage))),
        }
        rows.append(row)
        print(
            f"{row['point']:12s} {row['coordinate']:14s} "
            f"target={intended:+.8f} realized={realized:+.8f} "
            f"ratio={row['realized_over_intended']:+.6f} "
            f"leak={row['maximum_other_coordinate_residual']:.3e}"
        )
    summary = {
        "maximum_target_relative_error": float(
            max(abs(row["realized_over_intended"] - 1.0) for row in rows)
        ),
        "maximum_other_coordinate_residual": float(
            max(row["maximum_other_coordinate_residual"] for row in rows)
        ),
    }
    print(summary)
    (root / "reports/final-hessian-realization-audit.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
