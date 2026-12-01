"""Group-held-out BDPCS3 geometry validation of the fixed geomlearn architecture.

The reference is BDPCS3, never experimental rotational constants.  Every
BDPCS3 scaffold is scored once by a model trained without that scaffold.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from matrix_chem import kabsch_align
from matrix_geomlearn.data import angle_degrees, read_xyz
from matrix_geomlearn.postprocess import realize_internal_coordinates
from matrix_geomlearn.train import _run, predict, read_dataset


ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "data/lcb26/models/xtb_pcs2_bdpcs3_synthon_v1/dataset.pt"
OUTPUT = Path(__file__).resolve().parent


def make_folds(records: list[dict], count: int, seed: int) -> list[dict[str, list[int]]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for i, record in enumerate(records):
        groups[record["scaffold"]].append(i)
    bd_keys = [key for key, ids in groups.items()
               if any(records[i]["reference_level"] == "BDPCS3" for i in ids)]
    if len(bd_keys) < count:
        raise ValueError("Too few BDPCS3 scaffold groups")
    rng = np.random.default_rng(seed)
    rng.shuffle(bd_keys)
    bd_keys.sort(key=lambda key: -sum(records[i]["reference_level"] == "BDPCS3"
                                      for i in groups[key]))
    fold_groups: list[list[str]] = [[] for _ in range(count)]
    fold_load = [0] * count
    for key in bd_keys:
        destination = min(range(count), key=lambda fold: (fold_load[fold], fold))
        fold_groups[destination].append(key)
        fold_load[destination] += sum(records[i]["reference_level"] == "BDPCS3"
                                      for i in groups[key])
    folds = []
    for fold, test_keys in enumerate(fold_groups):
        test_set = set(test_keys)
        available = [key for key in groups if key not in test_set]
        np.random.default_rng(seed + fold + 1).shuffle(available)
        val_keys = set()
        val_size = 0
        target_size = max(1, round(0.11 * sum(len(groups[key]) for key in available)))
        for key in available:
            if val_size >= target_size:
                break
            val_keys.add(key)
            val_size += len(groups[key])
        split = {
            "train": [i for key in available if key not in val_keys for i in groups[key]],
            "validation": [i for key in available if key in val_keys for i in groups[key]],
            "test": [i for key in test_keys for i in groups[key]],
        }
        if any(not part for part in split.values()):
            raise ValueError("Empty cross-validation partition")
        for left in split:
            for right in split:
                if left != right and ({records[i]["scaffold"] for i in split[left]}
                                      & {records[i]["scaffold"] for i in split[right]}):
                    raise AssertionError("Scaffold leakage")
        folds.append(split)
    bd_test = [i for split in folds for i in split["test"]
               if records[i]["reference_level"] == "BDPCS3"]
    bd_all = [i for i, record in enumerate(records) if record["reference_level"] == "BDPCS3"]
    if sorted(bd_test) != bd_all:
        raise AssertionError("BDPCS3 records must appear exactly once in held-out folds")
    return folds


def _rmsd(x: np.ndarray, reference: np.ndarray, mask: np.ndarray) -> float:
    aligned = kabsch_align(x, reference)
    return float(np.sqrt(np.mean(np.sum((aligned[mask] - reference[mask]) ** 2, axis=1))))


def score(model: torch.nn.Module, record: dict, *, torsion_mode: str = "predicted") -> dict:
    stem = record["name"].removeprefix("BDPCS3:")
    reference_path = ROOT / "data/lcb26/geometries/BDPCS3" / f"{stem}.xyz"
    if hashlib.sha256(reference_path.read_bytes()).hexdigest() != record["target_sha256"]:
        raise ValueError(f"BDPCS3 reference changed: {record['name']}")
    symbols, target = read_xyz(reference_path)
    if symbols != record["symbols"]:
        raise ValueError(f"Atom order changed: {record['name']}")
    source = np.asarray(record["coordinates"], dtype=float)
    estimate = predict(model, record)
    lengths = np.asarray([item["corrected_A"] for item in estimate["bonds"]])
    degrees = np.asarray([item["corrected_deg"] for item in estimate["angles"]])
    if torsion_mode == "predicted":
        torsion_targets = np.asarray([item["corrected_radians"] for item in estimate.get("torsions", [])])
    elif torsion_mode == "preserve":
        torsion_targets = np.asarray(record["torsion_source"])
    else:
        raise ValueError(f"Unknown torsion mode: {torsion_mode}")
    corrected, realization = realize_internal_coordinates(
        source, record["bonds"], lengths, record["angles"], degrees,
        torsions=record.get("torsions"), torsion_radians=torsion_targets)
    bonds = np.asarray(record["bonds"])
    angles = np.asarray(record["angles"])
    corrected_bonds = np.linalg.norm(corrected[bonds[:, 0]] - corrected[bonds[:, 1]], axis=1)
    corrected_angles = np.asarray([angle_degrees(corrected, *ijk) for ijk in angles])
    heavy = np.asarray([symbol != "H" for symbol in symbols])
    return {
        "name": record["name"], "scaffold": record["scaffold"],
        "atom_count": len(symbols), "hbond_candidates": record["hbond_count"],
        "realization": realization,
        "bond_source_absolute_A": np.abs(record["bond_source"] - record["bond_target"]).tolist(),
        "bond_corrected_absolute_A": np.abs(corrected_bonds - record["bond_target"]).tolist(),
        "angle_source_absolute_deg": np.abs(record["angle_source"] - record["angle_target"]).tolist(),
        "angle_corrected_absolute_deg": np.abs(corrected_angles - record["angle_target"]).tolist(),
        "all_atom_source_rmsd_A": _rmsd(source, target, np.ones(len(symbols), dtype=bool)),
        "all_atom_corrected_rmsd_A": _rmsd(corrected, target, np.ones(len(symbols), dtype=bool)),
        "heavy_atom_source_rmsd_A": _rmsd(source, target, heavy),
        "heavy_atom_corrected_rmsd_A": _rmsd(corrected, target, heavy),
    }


def summarize(rows: list[dict]) -> dict:
    answer = {"molecules": len(rows), "scaffolds": len({row["scaffold"] for row in rows})}
    for kind in ("bond", "angle"):
        unit = "A" if kind == "bond" else "deg"
        for stage in ("source", "corrected"):
            values = np.asarray([value for row in rows
                                 for value in row[f"{kind}_{stage}_absolute_{unit}"]])
            answer[f"{kind}_{stage}_mae_{unit}"] = float(np.mean(values)) if len(values) else None
            answer[f"{kind}_{stage}_count"] = int(len(values))
    for kind in ("all_atom", "heavy_atom"):
        for stage in ("source", "corrected"):
            answer[f"{kind}_{stage}_rmsd_mean_A"] = float(np.mean([
                row[f"{kind}_{stage}_rmsd_A"] for row in rows])) if rows else None
        answer[f"{kind}_improved_molecules"] = sum(
            row[f"{kind}_corrected_rmsd_A"] < row[f"{kind}_source_rmsd_A"] for row in rows)
    return answer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=180)
    parser.add_argument("--patience", type=int, default=35)
    parser.add_argument("--seed", type=int, default=20261012)
    parser.add_argument("--limit-folds", type=int, default=None)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    records = read_dataset(DATASET)
    splits = make_folds(records, args.folds, args.seed)
    rows = []
    fold_reports = []
    for fold, split in enumerate(splits):
        if args.limit_folds is not None and fold >= args.limit_folds:
            break
        print(f"fold {fold + 1}/{args.folds}: train={len(split['train'])} "
              f"validation={len(split['validation'])} test={len(split['test'])}", flush=True)
        model, training = _run(records, split, 96, 3, 7 + fold,
                               epochs=args.epochs, patience=args.patience,
                               batch_size=16, focus_bonds=True)
        test_rows = [score(model, records[i]) for i in split["test"]
                     if records[i]["reference_level"] == "BDPCS3"]
        rows.extend(test_rows)
        fold_reports.append({
            "fold": fold, "training": {key: value for key, value in training.items()
                                     if key != "validation"},
            "train_names": [records[i]["name"] for i in split["train"]],
            "validation_names": [records[i]["name"] for i in split["validation"]],
            "test_names": [records[i]["name"] for i in split["test"]],
            "summary": summarize(test_rows),
        })
        print(f"fold {fold + 1}: {len(test_rows)} BDPCS3; "
              f"bonds {fold_reports[-1]['summary']['bond_source_mae_A']:.5f} -> "
              f"{fold_reports[-1]['summary']['bond_corrected_mae_A']:.5f} A", flush=True)
        report = {
            "schema": "matrix.geomlearn.bdpcs3_group_cv.v1",
            "dataset_sha256": hashlib.sha256(DATASET.read_bytes()).hexdigest(),
            "reference": "LCB26 BDPCS3-legacy; no experimental data",
            "architecture": "fixed width=96 depth=3 focus_bonds=True; no fold-level architecture search",
            "fold_count": args.folds, "epochs_limit": args.epochs,
            "patience": args.patience, "seed": args.seed,
            "completed_folds": len(fold_reports), "folds": fold_reports,
            "overall": summarize(rows),
            "hbond_candidate_subset": summarize([r for r in rows if r["hbond_candidates"] > 0]),
            "no_hbond_candidate_subset": summarize([r for r in rows if r["hbond_candidates"] == 0]),
            "rows": rows,
        }
        (OUTPUT / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items()
                      if key in ("completed_folds", "overall", "hbond_candidate_subset")}, indent=2))


if __name__ == "__main__":
    main()
