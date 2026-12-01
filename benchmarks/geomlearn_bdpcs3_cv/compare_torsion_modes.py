"""Choose learned or source-preserved torsions on validation, never test."""

from __future__ import annotations

import argparse
import json
from matrix_geomlearn.higher_order_train import enrich_dataset
from matrix_geomlearn.train import load_model, read_dataset

from run import DATASET, OUTPUT, ROOT, make_folds, score, summarize


def compare(model, records: list[dict], validation: list[int]) -> dict:
    ids = [i for i in validation if records[i]["reference_level"] == "BDPCS3"]
    if not ids:
        raise ValueError("No BDPCS3 validation records")
    choices = {}
    for mode in ("predicted", "preserve"):
        choices[mode] = summarize([score(model, records[i], torsion_mode=mode) for i in ids])
    winner = min(choices, key=lambda name: choices[name]["heavy_atom_corrected_rmsd_mean_A"])
    return {"BDPCS3_validation_count": len(ids), "choices": choices, "selected_mode": winner}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, required=True)
    args = parser.parse_args()
    records = enrich_dataset(read_dataset(DATASET), ROOT)
    splits = make_folds(records, 3, 20261012)
    if not 1 <= args.fold <= 3:
        raise ValueError("Fold must be 1, 2 or 3")
    model = load_model(OUTPUT / f"higher_order_fold_{args.fold}.pt")
    result = compare(model, records, splits[args.fold - 1]["validation"])
    output = OUTPUT / f"torsion_mode_fold_{args.fold}.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
