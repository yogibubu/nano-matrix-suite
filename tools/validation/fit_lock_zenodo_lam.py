#!/usr/bin/env python3
"""Recover LAM surface scales from the archived Rotational_Tunneling spectrum."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
for source in (ROOT / "packages").glob("*/src"):
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from matrix_rovib import fit_lam_assigned_spectrum, solve_lam_rotation  # noqa: E402
from validate_lock_zenodo import _surface  # noqa: E402


DEFAULT_FIXTURE = ROOT / "tests/fixtures/lock/zenodo_23365308_reference.json"
DEFAULT_OUTPUT = ROOT / "docs/reports/lock_zenodo_lam_fit_20261015.json"
MODEL_NAME = "methyl/P+F_rel"


def _selector(row, suffix, solved):
    J = int(row[f"J{suffix}"])
    symmetry = str(row[f"tors_sym_{suffix}"])
    Ka, Kc = int(row[f"Ka_{suffix}"]), int(row[f"Kc_{suffix}"])
    torsional_state = int(row[f"vt_{suffix}"])
    sector_index = int(row[f"alpha_{suffix}"])
    matches = [
        level
        for level in solved.blocks[J].levels
        if level.lam_symmetry == symmetry
        and level.Ka == Ka
        and level.Kc == Kc
        and level.torsional_state == torsional_state
        and level.sector_index == sector_index
    ]
    if len(matches) != 1:
        raise ValueError(f"archived LAM selector matched {len(matches)} levels")
    return {
        "J": J,
        "Ka": Ka,
        "Kc": Kc,
        "torsional_state": torsional_state,
        "lam_symmetry": symmetry,
        "reference_index": matches[0].index,
    }


def build_fit(fixture_path: Path = DEFAULT_FIXTURE):
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    model = fixture["models"][MODEL_NAME]
    surface = _surface(model, fixture["reference"]["doi"])
    lam_states = int(model["torsional_symmetry_order"]) * int(model["contracted_states_per_sector"])
    solved = solve_lam_rotation(
        surface,
        j_values=range(int(fixture["conditions"]["J_max"]) + 1),
        lam_state_count=lam_states,
        assembly_backend="compiled",
        diagonalizer_backend="scipy",
    )
    observations = []
    for index, row in enumerate(model["reference"]["transitions"]):
        if float(row["Intensity"]) < 1.0e-8:
            continue
        observations.append(
            {
                "label": f"{MODEL_NAME}-{index + 1}",
                "frequency_MHz": float(row["Frequency (MHz)"]),
                "uncertainty_MHz": 0.001,
                "lower": _selector(row, "l", solved),
                "upper": _selector(row, "u", solved),
            }
        )
    request = {
        "schema": "matrix.lock.lam_spectral_fit.v1",
        "lam_states": lam_states,
        "variables": [
            {
                "name": "potential_scale",
                "path": "potential.scale",
                "initial": 0.9,
                "scale": 0.1,
                "lower": 0.5,
                "upper": 1.5,
            },
            {
                "name": "F_scale",
                "path": "F.scale",
                "initial": 1.1,
                "scale": 0.1,
                "lower": 0.5,
                "upper": 1.5,
            },
            {
                "name": "rho_scale",
                "path": "rho.scale",
                "initial": 0.9,
                "scale": 0.1,
                "lower": 0.5,
                "upper": 1.5,
            },
            {
                "name": "R_scale",
                "path": "R.scale",
                "initial": 1.1,
                "scale": 0.1,
                "lower": 0.5,
                "upper": 1.5,
            },
        ],
        "observations": observations,
        "options": {
            "tracking": "overlap",
            "assembly_backend": "compiled",
            "diagonalizer_backend": "scipy",
            "max_nfev": 100,
        },
    }
    result = fit_lam_assigned_spectrum(surface, request).to_dict()
    result["validation"] = {
        "reference_doi": fixture["reference"]["doi"],
        "model": MODEL_NAME,
        "observation_policy": "all archived transitions with intensity >= 1e-8",
        "data_kind": "published repository theoretical predictions",
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = build_fit(args.fixture)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report["metrics"], indent=2))
    print(f"status: {report['status']}")
    recovered = max(abs(item["value"] - 1.0) for item in report["variables"])
    return int(args.check and (report["status"] != "converged" or recovered > 1.0e-5))


if __name__ == "__main__":
    raise SystemExit(main())
