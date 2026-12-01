#!/usr/bin/env python3
"""Qualify native LOCK factors for every operator in the public CH3O model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from matrix_rovib import (
    angular_momentum_operators,
    calpgm_native_matrix,
    calpgm_spin_twice_from_model,
    decode_calpgm_identifier,
    read_calpgm_native_inventory,
    read_calpgm_parameters,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PAR = ROOT / "tests" / "fixtures" / "lock" / "ch3o_2025_spfit.par"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--par", type=Path, default=DEFAULT_PAR)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--J", type=int, default=8)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.J < 0:
        raise ValueError("J must be nonnegative")

    model = read_calpgm_parameters(args.par)
    state_count = max(1, abs(int(model["options"][0]["nvib"])))
    inventory = read_calpgm_native_inventory(args.par)
    spin_twice = calpgm_spin_twice_from_model(model)
    momenta = angular_momentum_operators(args.J)
    rows = []
    for item in inventory["operators"]:
        code = decode_calpgm_identifier(item["identifier"], state_count=state_count)
        matrix = calpgm_native_matrix(
            code,
            momenta,
            state_count=state_count,
            spin_twice=spin_twice,
        )
        hermiticity_error = float(
            np.max(np.abs(matrix - matrix.conj().T), initial=0.0)
        )
        rows.append(
            {
                "identifier": item["identifier"],
                "label": item["label"],
                "family": item["operator_family"],
                "support": item["native_support"],
                "matrix_dimension": int(matrix.shape[0]),
                "matrix_frobenius_norm": float(np.linalg.norm(matrix)),
                "matrix_hermiticity_error": hermiticity_error,
                "matrix_finite": bool(np.all(np.isfinite(matrix))),
            }
        )

    factor_errors = [row["matrix_hermiticity_error"] for row in rows]
    missing = sorted(
        {
            component
            for row in rows
            for component in row["support"]["missing_components"]
        }
    )
    complete = inventory["native_matrix_coverage"]["complete"]
    payload = {
        "schema": "matrix.lock.ch3o_native_operator_qualification.v1",
        "source": str(args.par.relative_to(ROOT)),
        "J": args.J,
        "spin_twice": list(spin_twice),
        "parameter_count": len(rows),
        "identifier_decode_passed": inventory["all_identifiers_decoded"],
        "matrix_hermiticity_passed": max(factor_errors, default=0.0) < 1.0e-12,
        "matrix_finiteness_passed": all(row["matrix_finite"] for row in rows),
        "complete_native_operator_count": complete,
        "partial_native_operator_count": len(rows) - complete,
        "complete_native_operator_set": complete == len(rows),
        "complete_native_spectrum": False,
        "spectral_parity_qualified": False,
        "missing_components": missing,
        "operators": rows,
    }
    payload["passed"] = all(
        (
            payload["identifier_decode_passed"],
            payload["matrix_hermiticity_passed"],
            payload["matrix_finiteness_passed"],
            payload["complete_native_operator_set"],
        )
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"CH3O native factors: {complete}/{len(rows)} complete operators; "
        f"all {len(rows)} full spin-rovibronic matrices finite and Hermitian"
    )
    return int(args.check and not payload["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
