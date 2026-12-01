"""Immutable C-C/C-H bond core with an independently addable other-bond expert."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from .bond_booster import bond_features
from .data import ELEMENTS
from .ensemble import load_ensemble
from .model import collate

CORE_SCHEMA = "matrix.geomlearn.bond_core.v1"
EXTENSION_SCHEMA = "matrix.geomlearn.bond_extension.v1"
CARBON_INDEX = ELEMENTS.index(6)
HYDROGEN_INDEX = ELEMENTS.index(1)


def bond_masks(batch: dict) -> dict[str, np.ndarray]:
    """Partition every bond exactly once using source-side element identities."""
    node = batch["node"].detach().cpu().numpy()
    bonds = batch["bonds"].detach().cpu().numpy()
    species = np.argmax(node[:, :len(ELEMENTS)], axis=1)
    left, right = species[bonds[:, 0]], species[bonds[:, 1]]
    cc = (left == CARBON_INDEX) & (right == CARBON_INDEX)
    ch = ((left == CARBON_INDEX) & (right == HYDROGEN_INDEX)) | (
        (left == HYDROGEN_INDEX) & (right == CARBON_INDEX))
    return {"cc": cc, "ch": ch, "other": ~(cc | ch)}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _relative(path: Path, directory: Path) -> str:
    return os.path.relpath(path.resolve(), directory.resolve())


def _load_tree(path: Path):
    try:
        from catboost import CatBoostRegressor
    except ImportError as exc:
        raise RuntimeError("install matrix-geomlearn[tree] to use staged bond models") from exc
    result = CatBoostRegressor()
    result.load_model(str(path))
    return result


class StagedBondCore(torch.nn.Module):
    def __init__(self, base: torch.nn.Module, experts: dict[str, tuple[object, float]]):
        super().__init__()
        self.base = base
        self.experts = experts

    def forward(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        bond, angle = self.base(batch)
        masks = bond_masks(batch)
        if not any(masks[kind].any() for kind in self.experts):
            return bond, angle
        features = bond_features(batch)
        result = bond.clone()
        for kind, (expert, weight) in self.experts.items():
            mask = masks[kind]
            if not mask.any() or weight == 0.0:
                continue
            indices = torch.as_tensor(np.flatnonzero(mask), dtype=torch.long, device=bond.device)
            proposal = torch.as_tensor(expert.predict(features[mask]), dtype=bond.dtype, device=bond.device)
            result[indices] = (1.0 - weight) * bond[indices] + weight * proposal
        return result, angle


class StagedBondExtension(torch.nn.Module):
    def __init__(self, core: StagedBondCore, expert: object, weight: float):
        super().__init__()
        self.core = core
        self.expert = expert
        self.weight = float(weight)

    def forward(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        bond, angle = self.core(batch)
        mask = bond_masks(batch)["other"]
        if not mask.any() or self.weight == 0.0:
            return bond, angle
        result = bond.clone()
        indices = torch.as_tensor(np.flatnonzero(mask), dtype=torch.long, device=bond.device)
        proposal = torch.as_tensor(self.expert.predict(bond_features(batch)[mask]),
                                   dtype=bond.dtype, device=bond.device)
        result[indices] = (1.0 - self.weight) * bond[indices] + self.weight * proposal
        return result, angle


def _split_indices(records: list[dict], report_path: Path) -> tuple[dict, dict[str, list[int]]]:
    report = json.loads(report_path.read_text())
    partition = report["split"]
    lookup = {record["name"]: i for i, record in enumerate(records)}
    if len(lookup) != len(records):
        raise ValueError("duplicate molecule names")
    split = {key: [lookup[name] for name in partition[key]]
             for key in ("train", "validation", "test")}
    if set().union(*map(set, split.values())) != set(range(len(records))):
        raise ValueError("split does not cover the dataset")
    if sum(map(len, split.values())) != len(records):
        raise ValueError("split partitions overlap")
    return partition, split


def _arrays(base: torch.nn.Module, records: list[dict], indices: list[int], kind: str):
    features, targets, predictions, molecule_names = [], [], [], []
    base.eval()
    with torch.no_grad():
        for index in indices:
            record = records[index]
            batch = collate([record])
            mask = bond_masks(batch)[kind]
            if not mask.any():
                continue
            features.append(bond_features(batch)[mask])
            target = record["bond_target"] - record["bond_source"]
            targets.append(target[mask])
            predictions.append(base(batch)[0].numpy()[mask])
            molecule_names.extend([record["name"]] * int(mask.sum()))
    if not features:
        raise ValueError(f"no {kind} bonds in split")
    return (np.concatenate(features), np.concatenate(targets),
            np.concatenate(predictions), molecule_names)


def _fit_expert(train_data: tuple, validation_data: tuple):
    try:
        from catboost import CatBoostRegressor
    except ImportError as exc:
        raise RuntimeError("install matrix-geomlearn[tree] to train staged bond models") from exc
    train_x, train_y, _, _ = train_data
    val_x, val_y, val_base, _ = validation_data
    runs = []
    retained = []
    for depth in (4, 6):
        for loss in ("RMSE", "MAE"):
            expert = CatBoostRegressor(
                iterations=1000, depth=depth, learning_rate=0.03,
                l2_leaf_reg=3, loss_function=loss, random_seed=7,
                thread_count=4, verbose=False, allow_writing_files=False,
            )
            expert.fit(train_x, train_y, eval_set=(val_x, val_y),
                       early_stopping_rounds=80, verbose=False)
            val_tree = expert.predict(val_x)
            grid = np.linspace(0.0, 1.0, 201)
            errors = [float(np.mean(np.abs(val_y - ((1.0 - weight) * val_base
                                                      + weight * val_tree)))) for weight in grid]
            best = int(np.argmin(errors))
            row = {"depth": depth, "loss": loss,
                   "best_iteration": int(expert.best_iteration_),
                   "weight": float(grid[best]), "validation_mae_A": errors[best]}
            runs.append(row)
            retained.append((expert, row))
    winner = min(retained, key=lambda item: item[1]["validation_mae_A"])
    return winner[0], winner[1], runs


def _evaluated_metrics(model: torch.nn.Module, records: list[dict], indices: list[int], kind: str) -> dict:
    targets, predictions, names, scaffolds = [], [], [], []
    model.eval()
    with torch.no_grad():
        for index in indices:
            record = records[index]
            batch = collate([record])
            mask = bond_masks(batch)[kind]
            if not mask.any():
                continue
            targets.extend((record["bond_target"] - record["bond_source"])[mask])
            predictions.extend(model(batch)[0].numpy()[mask])
            names.extend([record["name"]] * int(mask.sum()))
            scaffolds.extend([record["scaffold"]] * int(mask.sum()))
    target = np.asarray(targets)
    predicted = np.asarray(predictions)
    errors = np.abs(target - predicted)
    molecule_errors: dict[str, list[float]] = {}
    for name, error in zip(names, errors):
        molecule_errors.setdefault(name, []).append(float(error))
    scaffolds_array = np.asarray(scaffolds)
    scaffold_ids = sorted(set(scaffolds))
    grouped = [np.flatnonzero(scaffolds_array == scaffold) for scaffold in scaffold_ids]
    rng = np.random.default_rng(20261011)
    boot_mae, boot_gain = [], []
    for _ in range(2000):
        drawn = rng.integers(0, len(grouped), size=len(grouped))
        sampled = np.concatenate([grouped[i] for i in drawn])
        corrected_mae = float(np.mean(errors[sampled]))
        source_mae = float(np.mean(np.abs(target[sampled])))
        boot_mae.append(corrected_mae)
        boot_gain.append(1.0 - corrected_mae / source_mae)
    return {"bonds": len(errors), "molecules": len(molecule_errors),
            "scaffolds": len(scaffold_ids),
            "source_mae_A": float(np.mean(np.abs(target))),
            "corrected_mae_A": float(np.mean(errors)),
            "corrected_mae_scaffold_bootstrap_95pct_A":
                [float(value) for value in np.quantile(boot_mae, [0.025, 0.975])],
            "relative_improvement": float(1.0 - np.mean(errors) / np.mean(np.abs(target))),
            "relative_improvement_scaffold_bootstrap_95pct":
                [float(value) for value in np.quantile(boot_gain, [0.025, 0.975])],
            "molecule_macro_mae_A": float(np.mean([np.mean(v) for v in molecule_errors.values()])),
            "per_molecule_mae_A": {name: float(np.mean(values))
                                   for name, values in sorted(molecule_errors.items())}}


def train_core(records: list[dict], base_path: Path, split_report: Path, output: Path) -> dict:
    partition, split = _split_indices(records, split_report)
    base = load_ensemble(base_path)
    output.mkdir(parents=True, exist_ok=True)
    selected_experts = {}
    artifact_experts = {}
    candidate_runs = {}
    for kind in ("cc", "ch"):
        expert, selected, runs = _fit_expert(
            _arrays(base, records, split["train"], kind),
            _arrays(base, records, split["validation"], kind),
        )
        model_path = output / f"{kind}.cbm"
        expert.save_model(str(model_path))
        selected_experts[kind] = (expert, selected["weight"])
        artifact_experts[kind] = {"model": model_path.name,
                                  "sha256": _sha256(model_path), "weight": selected["weight"]}
        candidate_runs[kind] = {"selected": selected, "runs": runs}
        print(f"{kind}: depth={selected['depth']} loss={selected['loss']} "
              f"weight={selected['weight']:.3f} val={selected['validation_mae_A']:.6f}", flush=True)
    manifest = {"schema": CORE_SCHEMA,
                "base_ensemble": _relative(base_path, output),
                "base_sha256": _sha256(base_path),
                "split_report_sha256": _sha256(split_report),
                "experts": artifact_experts}
    manifest_path = output / "core.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    model = StagedBondCore(base, selected_experts)
    report = {"schema": "matrix.geomlearn.bond_core_report.v1", "split": partition,
              "candidate_runs": candidate_runs, "test_used_for_selection": False,
              "core_manifest_sha256": _sha256(manifest_path),
              "validation": {kind: _evaluated_metrics(model, records, split["validation"], kind)
                             for kind in ("cc", "ch")},
              "test": {kind: _evaluated_metrics(model, records, split["test"], kind)
                       for kind in ("cc", "ch")}}
    (output / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def load_core(path: Path) -> StagedBondCore:
    manifest = json.loads(path.read_text())
    if manifest.get("schema") != CORE_SCHEMA:
        raise ValueError("incompatible bond-core manifest")
    base_path = (path.parent / manifest["base_ensemble"]).resolve()
    if _sha256(base_path) != manifest["base_sha256"]:
        raise ValueError("base ensemble hash differs")
    experts = {}
    for kind in ("cc", "ch"):
        spec = manifest["experts"][kind]
        model_path = (path.parent / spec["model"]).resolve()
        if _sha256(model_path) != spec["sha256"]:
            raise ValueError(f"{kind} expert hash differs")
        experts[kind] = (_load_tree(model_path), spec["weight"])
    model = StagedBondCore(load_ensemble(base_path), experts)
    model.eval()
    return model


def train_extension(records: list[dict], core_path: Path, split_report: Path, output: Path) -> dict:
    partition, split = _split_indices(records, split_report)
    core_manifest = json.loads(core_path.read_text())
    if _sha256(split_report) != core_manifest["split_report_sha256"]:
        raise ValueError("extension split report differs from the frozen core")
    core = load_core(core_path)
    expert, selected, runs = _fit_expert(
        _arrays(core, records, split["train"], "other"),
        _arrays(core, records, split["validation"], "other"),
    )
    output.mkdir(parents=True, exist_ok=True)
    model_path = output / "other.cbm"
    expert.save_model(str(model_path))
    manifest = {"schema": EXTENSION_SCHEMA,
                "core": _relative(core_path, output), "core_sha256": _sha256(core_path),
                "other_model": model_path.name, "other_sha256": _sha256(model_path),
                "weight": selected["weight"]}
    manifest_path = output / "extension.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    model = StagedBondExtension(core, expert, selected["weight"])
    frozen = True
    with torch.no_grad():
        for record in records:
            batch = collate([record])
            core_bond = core(batch)[0]
            extended_bond = model(batch)[0]
            mask = bond_masks(batch)["cc"] | bond_masks(batch)["ch"]
            frozen = frozen and torch.equal(core_bond[mask], extended_bond[mask])
    if not frozen:
        raise AssertionError("extension changed a frozen C-C or C-H prediction")
    report = {"schema": "matrix.geomlearn.bond_extension_report.v1",
              "split": partition, "candidate_runs": runs, "selected": selected,
              "test_used_for_selection": False, "core_manifest_sha256": _sha256(core_path),
              "core_predictions_bitwise_preserved": frozen,
              "validation": {kind: _evaluated_metrics(model, records, split["validation"], kind)
                             for kind in ("cc", "ch", "other")},
              "test": {kind: _evaluated_metrics(model, records, split["test"], kind)
                       for kind in ("cc", "ch", "other")}}
    (output / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"other: depth={selected['depth']} loss={selected['loss']} "
          f"weight={selected['weight']:.3f} val={selected['validation_mae_A']:.6f}; "
          "C-C/C-H unchanged bitwise", flush=True)
    return report


def load_extension(path: Path) -> StagedBondExtension:
    manifest = json.loads(path.read_text())
    if manifest.get("schema") != EXTENSION_SCHEMA:
        raise ValueError("incompatible bond-extension manifest")
    core_path = (path.parent / manifest["core"]).resolve()
    model_path = (path.parent / manifest["other_model"]).resolve()
    if _sha256(core_path) != manifest["core_sha256"]:
        raise ValueError("frozen bond-core hash differs")
    if _sha256(model_path) != manifest["other_sha256"]:
        raise ValueError("other-bond expert hash differs")
    model = StagedBondExtension(load_core(core_path), _load_tree(model_path), manifest["weight"])
    model.eval()
    return model
