#!/usr/bin/env python3
"""Normalize known L2 conformers to the canonical amino-acid atom contract."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data" / "lcb26"

# New-order -> old-order.  The canonical contract is the order used by the
# corresponding I/C5 seed in the dedicated fragment libraries.
MAPPINGS = {
    "glycine_IIn": (2, 5, 3, 4, 1, 6, 7, 0, 8, 9),
    "alanine_II": (7, 2, 0, 3, 4, 5, 1, 6, 8, 9, 10, 11, 12),
}


def reorder_record(name: str, mapping: tuple[int, ...]) -> None:
    record_path = BASE / "enriched" / "PCS2" / f"{name}.cm5_mayer.json"
    geometry_path = BASE / "geometries" / "PCS2" / f"{name}.xyz"
    record = json.loads(record_path.read_text())
    if record.get("atom_order_normalization", {}).get("schema") == "matrix.l2.atom-order-normalization.v1":
        print(name, "already normalized")
        return
    old_atoms = list(record["atoms"])
    old_coordinates = record["coordinates_angstrom"]
    record["atoms"] = [old_atoms[i] for i in mapping]
    record["coordinates_angstrom"] = [old_coordinates[i] for i in mapping]
    for key in ("cm5_charges_e", "cm5_raw_e", "hirshfeld_charges_e", "spin_populations"):
        value = record.get(key)
        if isinstance(value, list):
            record[key] = [value[i] for i in mapping]
        elif isinstance(value, dict):
            record[key] = {str(j + 1): value.get(str(i + 1), value.get(i + 1)) for j, i in enumerate(mapping)}
    inverse = {old + 1: new + 1 for new, old in enumerate(mapping)}
    for key in ("mayer_bond_orders",):
        value = record.get(key)
        if isinstance(value, dict):
            rewritten = {}
            for pair, order in value.items():
                left, right = (int(part) for part in pair.split("-"))
                new_pair = sorted((inverse[left], inverse[right]))
                rewritten[f"{new_pair[0]}-{new_pair[1]}"] = order
            record[key] = rewritten
    components = record.get("mayer_bond_components")
    if isinstance(components, list) and components and isinstance(components[0], dict):
        for item in components:
            item["atoms"] = [inverse[int(item["atoms"][0])], inverse[int(item["atoms"][1])]]
    for key in ("mayer_bond_order_matrix", "mayer_matrix"):
        value = record.get(key)
        if isinstance(value, list):
            matrix = np.asarray(value, dtype=float)
            if matrix.shape == (len(mapping), len(mapping)):
                record[key] = matrix[np.ix_(mapping, mapping)].tolist()
    record["atom_order_normalization"] = {
        "schema": "matrix.l2.atom-order-normalization.v1",
        "original_order": old_atoms,
        "new_order": record["atoms"],
        "new_to_old_zero_based": list(mapping),
    }
    record_path.write_text(json.dumps(record, indent=2) + "\n")

    lines = geometry_path.read_text().splitlines()
    count = int(lines[0])
    atom_lines = lines[2 : 2 + count]
    reordered = [atom_lines[i] for i in mapping]
    geometry_path.write_text("\n".join([lines[0], lines[1], *reordered, *lines[2 + count :]]) + "\n")
    digest = hashlib.sha256(geometry_path.read_bytes()).hexdigest()
    print(name, "atoms", len(old_atoms), "geometry_sha256", digest)


for record_name, mapping in MAPPINGS.items():
    reorder_record(record_name, mapping)
