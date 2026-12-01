"""Training of the explicit 1-2/1-3/1-4 geometry network."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import NODE_FIELDS, read_xyz, split_scaffolds
from .higher_order import HIGHER_ORDER_EDGE_FIELDS, augment_record, wrap_radians
from .learning import TrainingConfig, fit_supervised, set_reproducible_seed
from .model import SynthonGeometryNetwork, collate
from .train import read_dataset


SCHEMA = "matrix.geomlearn.model.v6"


def enrich_dataset(records: list[dict], repo: Path) -> list[dict]:
    enriched = []
    for record in records:
        if record.get("reference_level") == "BDPCS3":
            name = record["name"].removeprefix("BDPCS3:")
            path = repo / "data/lcb26/geometries/BDPCS3" / f"{name}.xyz"
        else:
            path = repo / "data/lcb26/geometries/PCS2" / f"{record['name']}.xyz"
        if hashlib.sha256(path.read_bytes()).hexdigest() != record["target_sha256"]:
            raise ValueError(f"Reference changed: {record['name']}")
        symbols, target = read_xyz(path)
        if symbols != record["symbols"]:
            raise ValueError(f"Atom ordering changed: {record['name']}")
        enriched.append(augment_record(record, target))
    return enriched


@torch.no_grad()
def primitive_metrics(model: SynthonGeometryNetwork, records: list[dict], indices: list[int]) -> dict:
    model.eval()
    errors = {name: [] for name in ("bond_source", "bond_corrected", "angle_source",
                                     "angle_corrected", "torsion_source", "torsion_corrected")}
    for index in indices:
        record = records[index]
        db, da, dt = model(collate([record]))
        residuals = (
            ("bond", record["bond_target"] - record["bond_source"], db.numpy()),
            ("angle", record["angle_target"] - record["angle_source"], da.numpy()),
            ("torsion", wrap_radians(record["torsion_target"] - record["torsion_source"]), dt.numpy()),
        )
        for name, reference, prediction in residuals:
            errors[f"{name}_source"].extend(np.abs(reference).tolist())
            errors[f"{name}_corrected"].extend(np.abs(
                wrap_radians(reference - prediction) if name == "torsion" else reference - prediction
            ).tolist())
    return {key + "_mae": float(np.mean(values)) if values else None for key, values in errors.items()}


def fit_higher_order(
    records: list[dict], split: dict[str, list[int]], *, seed: int = 7,
    epochs: int = 180, patience: int = 35, batch_size: int = 16,
) -> tuple[SynthonGeometryNetwork, dict]:
    set_reproducible_seed(seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = SynthonGeometryNetwork(
        len(NODE_FIELDS), width=96, depth=3, edge_size=len(HIGHER_ORDER_EDGE_FIELDS) - 1,
        global_context=True, dropout=0.10, vector_readout=True,
        raw_bond_readout=True, torsion_readout=True,
    )
    nodes = np.concatenate([records[i]["node"] for i in split["train"]])
    model.node_mean.copy_(torch.from_numpy(nodes.mean(axis=0)))
    model.node_std.copy_(torch.from_numpy(nodes.std(axis=0).clip(min=0.05)))

    def batches(epoch: int):
        order = list(split["train"])
        np.random.default_rng(seed + epoch).shuffle(order)
        for start in range(0, len(order), batch_size):
            yield collate([records[i] for i in order[start:start + batch_size]])

    def loss(candidate: SynthonGeometryNetwork, batch: dict) -> torch.Tensor:
        db, da, dt = candidate(batch)
        terms = []
        if len(db):
            reference = batch["bond_target"] - batch["bond_source"]
            terms.append(2.0 * F.smooth_l1_loss(db / 0.01, reference / 0.01, beta=1.0))
        if len(da):
            reference = batch["angle_target"] - batch["angle_source"]
            terms.append(0.5 * F.smooth_l1_loss(da / 0.5, reference / 0.5, beta=1.0))
        if len(dt):
            reference = torch.remainder(
                batch["torsion_target"] - batch["torsion_source"] + torch.pi,
                2.0 * torch.pi,
            ) - torch.pi
            terms.append(0.5 * F.smooth_l1_loss(dt / 0.05, reference / 0.05, beta=1.0))
        return sum(terms)

    def validation(candidate: SynthonGeometryNetwork) -> float:
        row = primitive_metrics(candidate, records, split["validation"])
        return (row["bond_corrected_mae"] / 0.005
                + row["angle_corrected_mae"] / 0.5
                + row["torsion_corrected_mae"] / 0.05)

    fit = fit_supervised(
        model, batches=batches, loss=loss, validation=validation,
        config=TrainingConfig(epochs=epochs, patience=patience, learning_rate=1.0e-4),
    )
    return model, {**fit, "validation": primitive_metrics(model, records, split["validation"])}


def save_model(model: SynthonGeometryNetwork, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "schema": SCHEMA, "state_dict": model.state_dict(),
        "node_size": model.node_size, "width": model.width, "depth": model.depth,
        "edge_size": model.edge_size, "global_context": model.global_context,
        "dropout": model.dropout_rate, "vector_readout": model.vector_readout,
        "raw_bond_readout": model.raw_bond_readout, "torsion_readout": model.torsion_readout,
        "node_fields": NODE_FIELDS, "edge_fields": HIGHER_ORDER_EDGE_FIELDS,
    }, path)


def train_final(dataset: Path, repo: Path, output: Path, *, seed: int = 20261012,
                epochs: int = 180, patience: int = 35) -> dict:
    """Train the fixed CV-qualified architecture with scaffold-held validation."""
    records = enrich_dataset(read_dataset(dataset), repo)
    preliminary = split_scaffolds(records, seed=seed)
    split = {
        "train": preliminary["train"] + preliminary["test"],
        "validation": preliminary["validation"],
    }
    train_scaffolds = {records[i]["scaffold"] for i in split["train"]}
    validation_scaffolds = {records[i]["scaffold"] for i in split["validation"]}
    if train_scaffolds & validation_scaffolds:
        raise AssertionError("Scaffold leakage in final training")
    model, training = fit_higher_order(
        records, split, seed=7, epochs=epochs, patience=patience)
    output.mkdir(parents=True, exist_ok=True)
    model_path = output / "model.pt"
    save_model(model, model_path)
    report = {
        "schema": "matrix.geomlearn.higher_order_training.v1",
        "source_dataset": str(dataset.resolve()),
        "source_dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
        "reference": "PCS2 plus BDPCS3-legacy; no experimental data",
        "architecture": "96 wide, 3 layers, explicit graph 1-2/1-3/1-4, periodic torsion readout",
        "seed": seed, "epochs_limit": epochs, "patience": patience,
        "train_molecules": len(split["train"]),
        "validation_molecules": len(split["validation"]),
        "train_scaffolds": len(train_scaffolds),
        "validation_scaffolds": len(validation_scaffolds),
        "validation_names": [records[i]["name"] for i in split["validation"]],
        "training": training,
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
