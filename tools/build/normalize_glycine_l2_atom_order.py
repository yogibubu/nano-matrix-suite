"""Normalize the glycine-II L2 record and geometry to their canonical atom order."""

from __future__ import annotations

from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MAPPING = (2, 5, 3, 4, 1, 6, 7, 0, 8, 9)
ELEMENTS = ("C", "O", "O", "H", "C", "H", "H", "N", "H", "H")


def main() -> int:
    base = ROOT / "data/lcb26"
    record_path = base / "enriched/PCS2/glycine_IIn.cm5_mayer.json"
    geometry_path = base / "geometries/PCS2/glycine_IIn.xyz"
    record = json.loads(record_path.read_text())
    record["atoms"] = list(ELEMENTS)
    record["coordinates_angstrom"] = [record["coordinates_angstrom"][i] for i in MAPPING]
    for key in ("cm5_charges_e", "cm5_raw_e", "hirshfeld_charges_e", "spin_populations"):
        value = record.get(key)
        if isinstance(value, list):
            record[key] = [value[i] for i in MAPPING]
        elif isinstance(value, dict):
            record[key] = {
                str(j + 1): value.get(str(i + 1), value.get(i + 1))
                for j, i in enumerate(MAPPING)
            }
    for key in ("mayer_bond_orders", "mayer_bond_components"):
        value = record.get(key)
        if value is None:
            continue
        if (
            key == "mayer_bond_components"
            and isinstance(value, list)
            and value
            and isinstance(value[0], dict)
        ):
            inverse = {old + 1: new + 1 for new, old in enumerate(MAPPING)}
            for item in value:
                item["atoms"] = [
                    inverse[int(item["atoms"][0])],
                    inverse[int(item["atoms"][1])],
                ]
            record[key] = value
            continue
        matrix = np.asarray(value, dtype=float)
        if matrix.shape == (10, 10):
            record[key] = matrix[np.ix_(MAPPING, MAPPING)].tolist()
    record_path.write_text(json.dumps(record, indent=2) + "\n")
    lines = geometry_path.read_text().splitlines()
    count = int(lines[0])
    atoms = lines[2 : 2 + count]
    geometry_path.write_text(
        "\n".join(
            [lines[0], lines[1], *(atoms[i] for i in MAPPING), *lines[2 + count :]]
        )
        + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
