"""Validation-calibrated ensembles for geometry residual models."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from .model import collate
from .train import load_model

ENSEMBLE_SCHEMA = "matrix.geomlearn.ensemble.v1"


class GeometryEnsemble(torch.nn.Module):
    def __init__(self, first: torch.nn.Module, second: torch.nn.Module,
                 bond_weight_second: float, angle_weight_second: float):
        super().__init__()
        for weight in (bond_weight_second, angle_weight_second):
            if not 0.0 <= weight <= 1.0:
                raise ValueError("ensemble weights must be between zero and one")
        self.first, self.second = first, second
        self.bond_weight_second = float(bond_weight_second)
        self.angle_weight_second = float(angle_weight_second)

    def forward(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        bond_a, angle_a = self.first(batch)
        bond_b, angle_b = self.second(batch)
        wb, wa = self.bond_weight_second, self.angle_weight_second
        return ((1.0 - wb) * bond_a + wb * bond_b,
                (1.0 - wa) * angle_a + wa * angle_b)


@torch.no_grad()
def calibrate_weights(first: torch.nn.Module, second: torch.nn.Module,
                      records: list[dict], validation_names: list[str]) -> dict[str, float]:
    """Select independent bond/angle blending weights without reading test labels."""
    by_name = {record["name"]: record for record in records}
    if len(set(validation_names)) != len(validation_names):
        raise ValueError("duplicate validation name")
    first.eval()
    second.eval()
    targets = [[], []]
    predictions_a = [[], []]
    predictions_b = [[], []]
    for name in validation_names:
        record = by_name[name]
        batch = collate([record])
        output_a = first(batch)
        output_b = second(batch)
        for index, kind in enumerate(("bond", "angle")):
            targets[index].extend(record[f"{kind}_target"] - record[f"{kind}_source"])
            predictions_a[index].extend(output_a[index].numpy())
            predictions_b[index].extend(output_b[index].numpy())
    weights = {}
    for index, kind in enumerate(("bond", "angle")):
        target = np.asarray(targets[index])
        a = np.asarray(predictions_a[index])
        b = np.asarray(predictions_b[index])
        if not len(target):
            raise ValueError(f"validation set has no {kind} targets")
        grid = np.linspace(0.0, 1.0, 101)
        errors = [np.mean(np.abs(target - ((1.0 - weight) * a + weight * b)))
                  for weight in grid]
        weights[f"{kind}_weight_second"] = float(grid[int(np.argmin(errors))])
        weights[f"{kind}_validation_mae"] = float(min(errors))
    return weights


def write_ensemble(path: Path, model_a: Path, report_a: Path,
                   model_b: Path, report_b: Path, records: list[dict]) -> dict:
    first_report = json.loads(report_a.read_text())
    second_report = json.loads(report_b.read_text())
    if first_report["split"] != second_report["split"]:
        raise ValueError("ensemble models must have identical train/validation/test splits")
    if first_report["model_sha256"] != hashlib.sha256(model_a.read_bytes()).hexdigest():
        raise ValueError("first model does not match its report")
    if second_report["model_sha256"] != hashlib.sha256(model_b.read_bytes()).hexdigest():
        raise ValueError("second model does not match its report")
    names = {record["name"] for record in records}
    partition = first_report["split"]
    if set().union(*map(set, partition.values())) != names:
        raise ValueError("split and dataset molecule names disagree")
    calibrated = calibrate_weights(
        load_model(model_a), load_model(model_b), records, partition["validation"]
    )
    result = {
        "schema": ENSEMBLE_SCHEMA,
        "models": [{"path": os.path.relpath(model_a.resolve(), path.parent.resolve()),
                    "sha256": first_report["model_sha256"]},
                   {"path": os.path.relpath(model_b.resolve(), path.parent.resolve()),
                    "sha256": second_report["model_sha256"]}],
        "bond_weight_second": calibrated["bond_weight_second"],
        "angle_weight_second": calibrated["angle_weight_second"],
        "validation_bond_mae_A": calibrated["bond_validation_mae"],
        "validation_angle_mae_deg": calibrated["angle_validation_mae"],
        "calibration_partition": "validation",
        "test_used_for_calibration": False,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def load_ensemble(path: Path) -> GeometryEnsemble:
    manifest = json.loads(path.read_text())
    if manifest.get("schema") != ENSEMBLE_SCHEMA:
        raise ValueError("incompatible ensemble manifest")
    paths = [(path.parent / item["path"]).resolve() for item in manifest["models"]]
    for item, model_path in zip(manifest["models"], paths):
        if hashlib.sha256(model_path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"ensemble model hash differs: {model_path}")
    result = GeometryEnsemble(load_model(paths[0]), load_model(paths[1]),
                              manifest["bond_weight_second"], manifest["angle_weight_second"])
    result.eval()
    return result
