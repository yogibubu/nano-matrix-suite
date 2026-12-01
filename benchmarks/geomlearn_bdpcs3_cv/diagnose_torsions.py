"""Diagnose source-to-realized torsion drift without changing the fitted model."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from matrix_chem.primitive_coordinates import dihedral
from matrix_geomlearn.data import read_xyz
from matrix_geomlearn.postprocess import realize_internal_coordinates
from matrix_geomlearn.train import load_model, predict, read_dataset


ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "data/lcb26/models/xtb_pcs2_bdpcs3_synthon_v1/model.pt"
DATASET = ROOT / "data/lcb26/models/xtb_pcs2_bdpcs3_synthon_v1/dataset.pt"


def torsions(record: dict) -> list[tuple[int, int, int, int]]:
    neighbors = [set() for _ in record["symbols"]]
    for i, j in record["bonds"]:
        neighbors[i].add(j)
        neighbors[j].add(i)
    quartets = set()
    for j, k in record["bonds"]:
        for i in neighbors[j] - {k}:
            for ell in neighbors[k] - {j}:
                if len({i, j, k, ell}) < 4:
                    continue
                if any(record["symbols"][atom] == "H" for atom in (i, j, k, ell)):
                    continue
                q = (i, j, k, ell)
                quartets.add(min(q, q[::-1]))
    return sorted(quartets)


def angular_distance(a: float, b: float) -> float:
    return abs((a - b + np.pi) % (2 * np.pi) - np.pi)


def main() -> None:
    model = load_model(MODEL)
    records = read_dataset(DATASET)
    rows = []
    for record in records:
        if record["reference_level"] != "BDPCS3":
            continue
        source = np.asarray(record["coordinates"], dtype=float)
        stem = record["name"].removeprefix("BDPCS3:")
        _, target = read_xyz(ROOT / "data/lcb26/geometries/BDPCS3" / f"{stem}.xyz")
        prediction = predict(model, record)
        corrected, _ = realize_internal_coordinates(
            source, record["bonds"],
            np.asarray([item["corrected_A"] for item in prediction["bonds"]]),
            record["angles"],
            np.asarray([item["corrected_deg"] for item in prediction["angles"]]),
        )
        for atoms in torsions(record):
            try:
                s, t, c = (dihedral(*atoms, xyz) for xyz in (source, target, corrected))
            except (ValueError, FloatingPointError):
                continue
            if not np.isfinite((s, t, c)).all():
                continue
            rows.append({
                "name": record["name"], "atoms": [int(atom) for atom in atoms],
                "source_to_target_deg": float(np.rad2deg(angular_distance(s, t))),
                "corrected_to_target_deg": float(np.rad2deg(angular_distance(c, t))),
                "source_to_corrected_deg": float(np.rad2deg(angular_distance(s, c))),
            })
    result = {
        "note": "Diagnostic only: the current full-data model has seen these targets; not out-of-fold evidence",
        "torsion_count": len(rows),
        "source_to_target_mae_deg": float(np.mean([r["source_to_target_deg"] for r in rows])),
        "corrected_to_target_mae_deg": float(np.mean([r["corrected_to_target_deg"] for r in rows])),
        "source_to_corrected_mae_deg": float(np.mean([r["source_to_corrected_deg"] for r in rows])),
        "torsions_worsened": sum(r["corrected_to_target_deg"] > r["source_to_target_deg"] for r in rows),
        "rows": rows,
    }
    output = Path(__file__).with_name("torsion_diagnostic.json")
    output.write_text(json.dumps(result, indent=2) + "\n")
    print({key: value for key, value in result.items() if key != "rows"})


if __name__ == "__main__":
    main()
