"""Grouped BDPCS3 CV for explicit 1-2/1-3/1-4 and torsion readout."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from matrix_geomlearn.higher_order_train import enrich_dataset, fit_higher_order, save_model
from matrix_geomlearn.train import read_dataset

from run import DATASET, OUTPUT, ROOT, make_folds, score, summarize


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=180)
    parser.add_argument("--patience", type=int, default=35)
    parser.add_argument("--seed", type=int, default=20261012)
    parser.add_argument("--limit-folds", type=int, default=None)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    records = enrich_dataset(read_dataset(DATASET), ROOT)
    folds = make_folds(records, args.folds, args.seed)
    baseline = json.loads((OUTPUT / "report.json").read_text())
    if (baseline["dataset_sha256"] != hashlib.sha256(DATASET.read_bytes()).hexdigest()
            or baseline["fold_count"] != args.folds or baseline["seed"] != args.seed):
        raise ValueError("Baseline does not use the same dataset or folds")
    report_path = OUTPUT / "report_higher_order.json"
    rows, fold_reports = [], []
    if report_path.is_file():
        previous = json.loads(report_path.read_text())
        if (previous.get("dataset_sha256") != baseline["dataset_sha256"]
                or previous.get("fold_count") != args.folds
                or previous.get("seed") != args.seed
                or previous.get("epochs_limit") != args.epochs
                or previous.get("patience") != args.patience):
            raise ValueError("Existing higher-order report uses different settings")
        rows = previous["rows"]
        fold_reports = previous["folds"]
        if previous["completed_folds"] != len(fold_reports):
            raise ValueError("Incomplete saved fold metadata")
        for item in fold_reports:
            if hashlib.sha256(Path(item["model"]).read_bytes()).hexdigest() != item["model_sha256"]:
                raise ValueError("Saved fold checkpoint changed")
    for fold, split in enumerate(folds):
        if fold < len(fold_reports):
            continue
        if args.limit_folds is not None and fold >= args.limit_folds:
            break
        test_names = [records[i]["name"] for i in split["test"]]
        if test_names != baseline["folds"][fold]["test_names"]:
            raise ValueError("Higher-order and baseline tests differ")
        print(f"higher-order fold {fold + 1}/{args.folds}: train={len(split['train'])} "
              f"validation={len(split['validation'])} test={len(split['test'])}", flush=True)
        model, training = fit_higher_order(
            records, split, seed=7 + fold, epochs=args.epochs, patience=args.patience)
        model_path = OUTPUT / f"higher_order_fold_{fold + 1}.pt"
        save_model(model, model_path)
        test_rows = [score(model, records[i]) for i in split["test"]
                     if records[i]["reference_level"] == "BDPCS3"]
        rows.extend(test_rows)
        fold_reports.append({
            "fold": fold, "training": training,
            "model": str(model_path),
            "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
            "test_names": test_names, "summary": summarize(test_rows),
        })
        result = {
            "schema": "matrix.geomlearn.bdpcs3_higher_order_cv.v1",
            "dataset_sha256": baseline["dataset_sha256"],
            "reference": "LCB26 BDPCS3-legacy; no experimental data",
            "architecture": "width=96 depth=3; explicit graph distances 1-2/1-3/1-4 and periodic torsion head",
            "fold_count": args.folds, "completed_folds": len(fold_reports),
            "epochs_limit": args.epochs, "patience": args.patience, "seed": args.seed,
            "folds": fold_reports, "overall": summarize(rows),
            "hbond_candidate_subset": summarize([row for row in rows if row["hbond_candidates"] > 0]),
            "no_hbond_candidate_subset": summarize([row for row in rows if row["hbond_candidates"] == 0]),
            "rows": rows,
        }
        report_path.write_text(json.dumps(result, indent=2) + "\n")
        print(f"higher-order fold {fold + 1}: {len(test_rows)} BDPCS3; "
              f"heavy RMSD {fold_reports[-1]['summary']['heavy_atom_source_rmsd_mean_A']:.5f} -> "
              f"{fold_reports[-1]['summary']['heavy_atom_corrected_rmsd_mean_A']:.5f} A", flush=True)
    print(json.dumps({"completed_folds": len(fold_reports), "overall": summarize(rows)}, indent=2))


if __name__ == "__main__":
    main()
