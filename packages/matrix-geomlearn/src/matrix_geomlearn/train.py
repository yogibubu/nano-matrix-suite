"""Reproducible model selection and held-out assessment."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import EDGE_FIELDS, NODE_FIELDS, split_scaffolds
from .learning import TrainingConfig, fit_supervised, set_reproducible_seed
from .model import SynthonGeometryNetwork, collate

DATA_SCHEMA = "matrix.geomlearn.lcb26.v2"
MODEL_SCHEMA = "matrix.geomlearn.model.v5"


def write_dataset(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"schema": DATA_SCHEMA, "records": records}, path)


def read_dataset(path: Path) -> list[dict]:
    data = torch.load(path, map_location="cpu", weights_only=False)
    if data.get("schema") != DATA_SCHEMA:
        raise ValueError("incompatible geometry-learning dataset")
    return data["records"]


def _batches(records: list[dict], indices: list[int], size: int, *, shuffle: bool, seed: int):
    ids = list(indices)
    if shuffle:
        random.Random(seed).shuffle(ids)
    for start in range(0, len(ids), size):
        yield collate([records[i] for i in ids[start:start + size]])


def _loss(model: SynthonGeometryNetwork, batch: dict, *, focus_bonds: bool = False) -> torch.Tensor:
    predicted_bond, predicted_angle = model(batch)
    true_bond = batch["bond_target"] - batch["bond_source"]
    true_angle = batch["angle_target"] - batch["angle_source"]
    terms = []
    if len(true_bond):
        terms.append((2.0 if focus_bonds else 1.0) * F.smooth_l1_loss(
            predicted_bond / 0.01, true_bond / 0.01, beta=1.0))
        terms.append(1.0e-4 * (predicted_bond / 0.01).square().mean())
    if len(true_angle):
        terms.append((0.5 if focus_bonds else 1.0) * F.smooth_l1_loss(
            predicted_angle / 0.5, true_angle / 0.5, beta=1.0))
        terms.append(1.0e-4 * (predicted_angle / 0.5).square().mean())
    return sum(terms)


@torch.no_grad()
def metrics(model: SynthonGeometryNetwork, records: list[dict], indices: list[int]) -> dict:
    model.eval()
    errors = {"bond_source": [], "bond_corrected": [], "angle_source": [], "angle_corrected": []}
    molecule_rows = []
    for i in indices:
        record = records[i]
        batch = collate([record])
        db, da = model(batch)
        br = record["bond_target"] - record["bond_source"]
        ar = record["angle_target"] - record["angle_source"]
        be = br - db.numpy()
        ae = ar - da.numpy()
        for key, value in (("bond_source", br), ("bond_corrected", be),
                           ("angle_source", ar), ("angle_corrected", ae)):
            errors[key].extend(np.asarray(value, dtype=float).tolist())
        molecule_rows.append({
            "name": record["name"], "n_bonds": len(br), "n_angles": len(ar),
            "bonds_source_mae_A": float(np.mean(np.abs(br))) if len(br) else None,
            "bonds_corrected_mae_A": float(np.mean(np.abs(be))) if len(be) else None,
            "angles_source_mae_deg": float(np.mean(np.abs(ar))) if len(ar) else None,
            "angles_corrected_mae_deg": float(np.mean(np.abs(ae))) if len(ae) else None,
        })
    result = {"molecules": len(indices), "molecule_rows": molecule_rows}
    for key, values in errors.items():
        array = np.asarray(values, dtype=float)
        result[f"{key}_count"] = len(array)
        result[f"{key}_mae"] = float(np.mean(np.abs(array))) if len(array) else None
        result[f"{key}_rmse"] = float(np.sqrt(np.mean(array ** 2))) if len(array) else None
    b0, b1 = result["bond_source_mae"], result["bond_corrected_mae"]
    a0, a1 = result["angle_source_mae"], result["angle_corrected_mae"]
    result["selection_score"] = float(b1 / b0 + a1 / a0)
    return result


def _run(
    records: list[dict], split: dict[str, list[int]], width: int, depth: int, seed: int,
    *, epochs: int, patience: int, batch_size: int, focus_bonds: bool = False,
) -> tuple[SynthonGeometryNetwork, dict]:
    set_reproducible_seed(seed)
    model = SynthonGeometryNetwork(len(NODE_FIELDS), width=width, depth=depth,
                                   global_context=True, dropout=0.10,
                                   vector_readout=True, raw_bond_readout=True)
    training_nodes = np.concatenate([records[i]["node"] for i in split["train"]])
    model.node_mean.copy_(torch.from_numpy(training_nodes.mean(axis=0)))
    model.node_std.copy_(torch.from_numpy(training_nodes.std(axis=0).clip(min=0.05)))
    fit = fit_supervised(
        model,
        batches=lambda epoch: _batches(
            records, split["train"], batch_size, shuffle=True, seed=seed + epoch
        ),
        loss=lambda candidate, batch: _loss(candidate, batch, focus_bonds=focus_bonds),
        validation=lambda candidate: metrics(candidate, records, split["validation"])[
            "bond_corrected_mae" if focus_bonds else "selection_score"],
        config=TrainingConfig(epochs=epochs, patience=patience, learning_rate=1.0e-4),
    )
    validation_result = metrics(model, records, split["validation"])
    return model, {"width": width, "depth": depth, "seed": seed,
                   "best_epoch": fit["best_epoch"], "epochs_run": fit["epochs_run"],
                   "candidate_score": validation_result[
                       "bond_corrected_mae" if focus_bonds else "selection_score"],
                   "validation": validation_result}


def train_and_select(
    records: list[dict], output: Path, *, epochs: int = 180, patience: int = 50,
    batch_size: int = 16, seed: int = 20261011, focus_bonds: bool = False,
) -> dict:
    if len(records) < 20:
        raise ValueError("at least 20 paired molecules are required")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    split = split_scaffolds(records, seed=seed)
    candidates = [(96, 3), (96, 4)]
    seeds = (7, 19, 31)
    runs = []
    retained: dict[tuple[int, int], list[tuple[SynthonGeometryNetwork, dict]]] = {}
    for width, depth in candidates:
        for run_seed in seeds:
            model, row = _run(records, split, width, depth, run_seed,
                              epochs=epochs, patience=patience, batch_size=batch_size,
                              focus_bonds=focus_bonds)
            print(f"width={width} depth={depth} seed={run_seed} epoch={row['best_epoch']} "
                  f"validation={row['candidate_score']:.6f}", flush=True)
            runs.append(row)
            retained.setdefault((width, depth), []).append((model, row))
    mean_scores = {
        config: float(np.mean([row["candidate_score"] for _, row in values]))
        for config, values in retained.items()
    }
    winning = min(mean_scores, key=mean_scores.get)
    model, selected = min(retained[winning], key=lambda item: item[1]["candidate_score"])
    test = metrics(model, records, split["test"])
    train = metrics(model, records, split["train"])
    output.mkdir(parents=True, exist_ok=True)
    model_path = output / "model.pt"
    torch.save({"schema": MODEL_SCHEMA, "state_dict": model.state_dict(),
                "node_size": model.node_size, "width": model.width, "depth": model.depth,
                "global_context": model.global_context, "dropout": model.dropout_rate,
                "vector_readout": model.vector_readout,
                "raw_bond_readout": model.raw_bond_readout,
                "node_fields": NODE_FIELDS, "edge_fields": EDGE_FIELDS}, model_path)
    partition = {key: [records[i]["name"] for i in values] for key, values in split.items()}
    reference_counts = {
        level: sum(record.get("reference_level", "PCS2") == level for record in records)
        for level in sorted({record.get("reference_level", "PCS2") for record in records})
    }
    report = {
        "schema": "matrix.geomlearn.training_report.v5",
        "source": "LCB26 XTB geometries optimized by resident KeyMaker MATRIX-GFN2",
        "target": (
            "LCB26 PCS2 geometries plus selected BDPCS3-only molecules"
            if "BDPCS3" in reference_counts else "LCB26 PCS2 geometries"
        ),
        "reference_level_counts": reference_counts,
        "descriptor_source": "ORACLE geometric atomic synthons from source XYZ",
        "test_used_for_selection": False,
        "selection_target": "bond_mae" if focus_bonds else "joint_normalized_mae",
        "seed": seed, "split": partition,
        "scaffold_groups": len(set(record["scaffold"] for record in records)),
        "unique_pairs_after_duplicate_audit": len(records),
        "duplicate_aliases": {r["name"]: r["duplicate_aliases"] for r in records if r.get("duplicate_aliases")},
        "hydrogen_bond_candidates": sum(record["hbond_count"] for record in records),
        "candidate_runs": runs,
        "architecture_mean_validation_score": {str(key): value for key, value in mean_scores.items()},
        "selected": {key: value for key, value in selected.items() if key != "validation"},
        "validation": selected["validation"], "train": train, "test": test,
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "limitations": [
            "Predictions are bond lengths and valence angles, not a relaxed Cartesian structure.",
            "The source descriptors use ORACLE geometric charges and Pauling bond-order estimates, not CM5 charges or Mayer bond orders.",
            "The phenyl radical remains in the data at its recorded multiplicity.",
        ],
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"Selected width={winning[0]} depth={winning[1]} seed={selected['seed']}; "
          f"test bond MAE {test['bond_source_mae']:.5f}->{test['bond_corrected_mae']:.5f} A; "
          f"angle MAE {test['angle_source_mae']:.4f}->{test['angle_corrected_mae']:.4f} deg", flush=True)
    return report


def load_model(path: Path) -> SynthonGeometryNetwork:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("schema") not in ("matrix.geomlearn.model.v2", "matrix.geomlearn.model.v3",
                                        "matrix.geomlearn.model.v4", MODEL_SCHEMA,
                                        "matrix.geomlearn.model.v6"):
        raise ValueError("incompatible geometry model")
    model = SynthonGeometryNetwork(
        checkpoint["node_size"], width=checkpoint["width"], depth=checkpoint["depth"],
        global_context=checkpoint.get("global_context", False),
        dropout=checkpoint.get("dropout", 0.0),
        vector_readout=checkpoint.get("vector_readout", False),
        raw_bond_readout=checkpoint.get("raw_bond_readout", False),
        edge_size=checkpoint.get("edge_size", 5),
        torsion_readout=checkpoint.get("torsion_readout", False),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


@torch.no_grad()
def predict(model: SynthonGeometryNetwork, record: dict) -> dict:
    outputs = model(collate([record]))
    db, da = outputs[:2]
    result = {
        "name": record["name"], "symbols": record["symbols"],
        "hydrogen_bond_candidates": record["hbond_count"],
        "bonds": [{"atoms_1based": (pair + 1).tolist(),
                   "source_A": float(source), "corrected_A": float(source + delta)}
                  for pair, source, delta in zip(record["bonds"], record["bond_source"], db.numpy())],
        "angles": [{"atoms_1based": (triple + 1).tolist(),
                    "source_deg": float(source), "corrected_deg": float(source + delta)}
                  for triple, source, delta in zip(record["angles"], record["angle_source"], da.numpy())],
    }
    if len(outputs) == 3:
        from .higher_order import wrap_radians

        dt = outputs[2].numpy()
        result["torsions"] = [{
            "atoms_1based": (quartet + 1).tolist(),
            "source_radians": float(source),
            "corrected_radians": float(wrap_radians(source + delta)),
        } for quartet, source, delta in zip(record["torsions"], record["torsion_source"], dt)]
    return result
