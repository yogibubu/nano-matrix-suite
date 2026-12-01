#!/usr/bin/env python3
"""Rank physically local ZAFF K_iijj support from a normal-QFF projection."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
for package_source in sorted((ROOT / "packages").glob("*/src")):
    sys.path.insert(0, str(package_source))

from matrix_architect import ZaffSonicTaylorRuntime, load_force_field  # noqa: E402
from matrix_gaussian import read_gaussian_reduced_normal_qff  # noqa: E402
from matrix_vpt2_vci import (  # noqa: E402
    QuarticForceField,
    analyze_xh_bend_iijj_support,
    normal_mode_internal_ped,
    zaff_normal_mode_chemical_characters,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--xyzin", type=Path, required=True)
    parser.add_argument("--zaff", type=Path, required=True)
    parser.add_argument("--normal-qff", type=Path, required=True)
    parser.add_argument("--gaussian-log", type=Path)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    args = parser.parse_args()

    payload = json.loads(args.normal_qff.read_text(encoding="utf-8"))
    frequencies = np.asarray(payload["harmonic_frequencies_cm-1"], dtype=float)
    quartic = {
        tuple(int(index) for index in term["indices_zero_based"]): float(term["value_cm-1"])
        for term in payload["semidiagonal_quartic_terms"]
    }
    displacement = np.asarray(
        payload["cartesian_displacement_bohr_per_dimensionless"], dtype=float
    )
    force_field = load_force_field(args.zaff)
    runtime = ZaffSonicTaylorRuntime(force_field, args.xyzin)
    ped = normal_mode_internal_ped(
        runtime.quadratic,
        runtime.reference_b_matrix_per_angstrom,
        displacement,
    )
    characters = zaff_normal_mode_chemical_characters(
        atoms=force_field.atoms,
        definition=runtime.definition,
        ped=ped,
        frequencies_cm=frequencies,
    )
    reference = None
    if args.gaussian_log is not None:
        reference = read_gaussian_reduced_normal_qff(args.gaussian_log).quartic_cm
    report = analyze_xh_bend_iijj_support(
        QuarticForceField(frequencies, {}, quartic),
        characters,
        reference_quartic_cm=reference,
    )
    report["sources"] = {
        "xyzin": str(args.xyzin),
        "zaff": str(args.zaff),
        "normal_qff": str(args.normal_qff),
        "reference": None if args.gaussian_log is None else str(args.gaussian_log),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    rows = report["ranked_iijj_pairs"]
    columns = sorted({key for row in rows for key in row})
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value) if isinstance(value, (list, dict)) else value
                    for key, value in row.items()
                }
            )
    print(json.dumps(report["summary"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
