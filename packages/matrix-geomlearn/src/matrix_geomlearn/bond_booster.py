"""Small tabular bond correction complementary to the equivariant model."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from .data import ELEMENTS
from .ensemble import load_ensemble
from .model import collate
from .train import metrics

BOOSTER_SCHEMA = "matrix.geomlearn.bond_booster.v1"


def bond_features(batch: dict) -> np.ndarray:
    """Exchange-symmetric bond features from existing ORACLE source descriptors."""
    node = batch["node"].detach().cpu().numpy()
    bonds = batch["bonds"].detach().cpu().numpy()
    source = batch["bond_source"].detach().cpu().numpy()
    order = batch["bond_order"].detach().cpu().numpy()
    species = np.argmax(node[:, :len(ELEMENTS)], axis=1)
    rows = []
    for k, (i, j) in enumerate(bonds):
        left, right = node[i], node[j]
        first, second = sorted((int(species[i]), int(species[j])))
        rows.append([first, second, float(source[k]), float(order[k]),
                     *(left + right).tolist(), *np.abs(left - right).tolist()])
    return np.asarray(rows, dtype=np.float64).reshape(len(bonds), 4 + 2 * node.shape[1])


class BondBoostedGeometryModel(torch.nn.Module):
    def __init__(self, base: torch.nn.Module, booster: object, bond_weight: float):
        super().__init__()
        if not 0.0 <= bond_weight <= 1.0:
            raise ValueError("bond weight must be between zero and one")
        self.base = base
        self.booster = booster
        self.bond_weight = float(bond_weight)

    def forward(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        bond, angle = self.base(batch)
        if not len(bond):
            return bond, angle
        tree = torch.as_tensor(self.booster.predict(bond_features(batch)),
                               dtype=bond.dtype, device=bond.device)
        return (1.0 - self.bond_weight) * bond + self.bond_weight * tree, angle


def _paired_arrays(base: torch.nn.Module, records: list[dict], indices: list[int]):
    features, targets, predictions = [], [], []
    base.eval()
    with torch.no_grad():
        for index in indices:
            record = records[index]
            batch = collate([record])
            features.append(bond_features(batch))
            targets.append(record["bond_target"] - record["bond_source"])
            predictions.append(base(batch)[0].numpy())
    return np.concatenate(features), np.concatenate(targets), np.concatenate(predictions)


def train_bond_booster(
    records: list[dict], base_path: Path, split_report: Path, output: Path,
) -> dict:
    try:
        from catboost import CatBoostRegressor
    except ImportError as exc:
        raise RuntimeError("install matrix-geomlearn[tree] to train the bond booster") from exc
    report = json.loads(split_report.read_text())
    partition = report["split"]
    by_name = {record["name"]: i for i, record in enumerate(records)}
    if len(by_name) != len(records):
        raise ValueError("duplicate molecule names")
    split = {key: [by_name[name] for name in partition[key]]
             for key in ("train", "validation", "test")}
    if set().union(*map(set, split.values())) != set(range(len(records))):
        raise ValueError("split does not cover the dataset")
    if sum(len(ids) for ids in split.values()) != len(records):
        raise ValueError("split partitions overlap")
    base_hash = hashlib.sha256(base_path.read_bytes()).hexdigest()
    base = load_ensemble(base_path)
    train_x, train_y, _ = _paired_arrays(base, records, split["train"])
    val_x, val_y, val_base = _paired_arrays(base, records, split["validation"])
    runs = []
    retained = []
    for depth in (4, 6):
        for loss in ("RMSE", "MAE"):
            model = CatBoostRegressor(
                iterations=1000, depth=depth, learning_rate=0.03, l2_leaf_reg=3,
                loss_function=loss, random_seed=7, thread_count=4,
                verbose=False, allow_writing_files=False,
            )
            model.fit(train_x, train_y, eval_set=(val_x, val_y),
                      early_stopping_rounds=80, verbose=False)
            val_tree = model.predict(val_x)
            grid = np.linspace(0.0, 0.5, 101)
            errors = [float(np.mean(np.abs(val_y - ((1.0 - weight) * val_base
                                                      + weight * val_tree)))) for weight in grid]
            best = int(np.argmin(errors))
            row = {"depth": depth, "loss": loss,
                   "best_iteration": int(model.best_iteration_),
                   "bond_weight": float(grid[best]), "validation_bond_mae_A": errors[best]}
            print(f"depth={depth} loss={loss} weight={row['bond_weight']:.3f} "
                  f"validation_bond={row['validation_bond_mae_A']:.6f}", flush=True)
            runs.append(row)
            retained.append((model, row))
    model, selected = min(retained, key=lambda item: item[1]["validation_bond_mae_A"])
    output.mkdir(parents=True, exist_ok=True)
    model_path = output / "bond_booster.cbm"
    model.save_model(str(model_path))
    manifest_path = output / "booster.json"
    manifest = {
        "schema": BOOSTER_SCHEMA,
        "base_ensemble": os.path.relpath(base_path.resolve(), output.resolve()),
        "base_sha256": base_hash,
        "booster_model": model_path.name,
        "booster_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "bond_weight": selected["bond_weight"],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    composite = BondBoostedGeometryModel(base, model, selected["bond_weight"])
    result = {
        "schema": "matrix.geomlearn.bond_booster_report.v1",
        "split": partition,
        "candidate_runs": runs,
        "selected": selected,
        "test_used_for_selection": False,
        "base_ensemble_sha256": base_hash,
        "booster_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "validation": metrics(composite, records, split["validation"]),
        "test": metrics(composite, records, split["test"]),
    }
    (output / "report.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(f"Selected depth={selected['depth']} loss={selected['loss']}; "
          f"test bond MAE={result['test']['bond_corrected_mae']:.6f} A", flush=True)
    return result


def load_bond_booster(path: Path) -> BondBoostedGeometryModel:
    try:
        from catboost import CatBoostRegressor
    except ImportError as exc:
        raise RuntimeError("install matrix-geomlearn[tree] to use the bond booster") from exc
    manifest = json.loads(path.read_text())
    if manifest.get("schema") != BOOSTER_SCHEMA:
        raise ValueError("incompatible bond booster manifest")
    base_path = (path.parent / manifest["base_ensemble"]).resolve()
    model_path = (path.parent / manifest["booster_model"]).resolve()
    if hashlib.sha256(base_path.read_bytes()).hexdigest() != manifest["base_sha256"]:
        raise ValueError("base ensemble hash differs")
    if hashlib.sha256(model_path.read_bytes()).hexdigest() != manifest["booster_sha256"]:
        raise ValueError("bond booster hash differs")
    booster = CatBoostRegressor()
    booster.load_model(str(model_path))
    result = BondBoostedGeometryModel(load_ensemble(base_path), booster, manifest["bond_weight"])
    result.eval()
    return result
