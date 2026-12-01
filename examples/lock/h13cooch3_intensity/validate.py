#!/usr/bin/env python3
"""Validate LOCK line strengths against the public H13COOCH3 archive."""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "packages" / "matrix-rovib" / "src"))

from matrix_rovib.erham import ERHAMModel, ERHAMPeriodicMotion  # noqa: E402
from matrix_rovib.erham_fit import ERHAMObservation  # noqa: E402
from matrix_rovib.erham_observables import (  # noqa: E402
    ERHAMIntensityModel,
    erham_transition_line_strengths,
)

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "source" / "vizier_table3.dat.gz"


def _state(field: str) -> tuple[int, int, int, int, str]:
    tokens = field.split()
    return (
        int(tokens[0]), int(tokens[1]), int(tokens[2]), int(tokens[3]),
        tokens[4] if len(tokens) == 5 else "",
    )


def observations() -> tuple[tuple[ERHAMObservation, ...], np.ndarray]:
    selected = []
    strengths = []
    with gzip.open(SOURCE, "rt", encoding="utf-8") as stream:
        for line in stream:
            try:
                upper = _state(line[7:28])
                lower = _state(line[30:51])
                strength = float(line[86:93])
            except (ValueError, IndexError):
                continue
            # A-species ground-torsion lines have explicit +/- parity.  The
            # J<=12 window is fixed before comparison and avoids clustered
            # labels, while retaining P/Q/R and a/b-type transitions.
            if not (
                upper[0] == lower[0] == 0
                and upper[4] and lower[4]
                and upper[1] <= 12
                and line[111:112] != "B"
            ):
                continue
            selected.append(ERHAMObservation(
                "A",
                (upper[1], abs(upper[2]), upper[3]),
                (lower[1], abs(lower[2]), lower[3]),
                0.0,
                1.0,
            ))
            strengths.append(strength)
    return tuple(selected), np.asarray(strengths, dtype=float)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "docs" / "reports" / "lock_h13cooch3_intensity_20261018.json",
    )
    args = parser.parse_args()
    rows, reference = observations()
    model = ERHAMModel(
        motions=(ERHAMPeriodicMotion(0.084131896, 0.0),),
        species={"A": (0,)},
        rotational_MHz=(19741.205, 6898.138, 5275.51060),
    )
    calculated = erham_transition_line_strengths(
        model, rows, ERHAMIntensityModel(300.0, (1.648, 0.706, 0.0))
    )
    ratio = calculated / reference
    scale = float(np.median(ratio))
    relative = calculated / scale / reference - 1.0
    log_correlation = float(np.corrcoef(np.log(reference), np.log(calculated))[0, 1])
    payload = {
        "schema": "matrix.lock.erham-intensity-qualification.v1",
        "system": "H13COOCH3, vt=0 A species",
        "source": {
            "catalog": "VizieR J/ApJS/190/315 table3",
            "doi": "10.1088/0067-0049/190/2/315",
            "raw_sha256": "98eb3a81ec492ae4b59d64efa46c365365f71ee984f2078b396de26aee57b079",
        },
        "selection": "explicit unblended A-species states, vt=0, J<=12",
        "lines": len(rows),
        "dipole_D": {"a": 1.648, "b": 0.706, "c": 0.0},
        "statistics": {
            "log_strength_pearson_r": log_correlation,
            "median_LOCK_to_reference_ratio": scale,
            "median_absolute_relative_difference_after_scale": float(np.median(np.abs(relative))),
            "percentile_95_absolute_relative_difference_after_scale": float(np.percentile(np.abs(relative), 95)),
        },
        "interpretation": (
            "The median scale is reported as a convention diagnostic, not fitted. "
            "Residual high-K differences measure the rigid PAS control against the full RAM wavefunctions."
        ),
        "status": "qualified" if log_correlation >= 0.99 and abs(scale - 1.0) <= 0.02 else "not qualified",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0 if payload["status"] == "qualified" else 1


if __name__ == "__main__":
    raise SystemExit(main())
