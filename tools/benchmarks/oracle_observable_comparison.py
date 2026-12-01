#!/usr/bin/env python3
"""Compare CM5/Mayer with ORACLE's geometry-only observable level."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from matrix_chem import compare_qm_and_geometric_observables
from matrix_chem.topology.elements import atomic_number
from matrix_gaussian import read_gaussian_log_geometry, read_gaussian_topology


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    geometry = read_gaussian_log_geometry(args.log)
    electronic = read_gaussian_topology(args.log)
    result = compare_qm_and_geometric_observables(
        geometry.coordinates_angstrom,
        tuple(atomic_number(atom) for atom in geometry.atoms),
        cm5_charges={index - 1: value for index, value in electronic.cm5_charges.items()},
        mayer_bond_orders={
            (left - 1, right - 1): value
            for (left, right), value in electronic.mayer_bond_orders.items()
        },
    )
    payload = result.to_dict()
    payload["source_file"] = args.log.name
    payload["source_sha256"] = hashlib.sha256(args.log.read_bytes()).hexdigest()
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
        print(args.output)
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
