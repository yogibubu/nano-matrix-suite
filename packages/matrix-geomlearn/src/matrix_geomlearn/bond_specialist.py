"""Validation-selected fine-tuning focused on bond-length residuals."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from .data import ELEMENTS
from .learning import TrainingConfig, fit_supervised, set_reproducible_seed
from .train import _batches, load_model, metrics


def _bond_type_ids(batch: dict) -> torch.Tensor:
    elements = batch["node"][:, :len(ELEMENTS)].argmax(dim=1)
    bonds = batch["bonds"]
    left, right = elements[bonds[:, 0]], elements[bonds[:, 1]]
    return torch.minimum(left, right) * len(ELEMENTS) + torch.maximum(left, right)


def _class_weights(records: list[dict], indices: list[int]) -> torch.Tensor:
    counts: Counter[int] = Counter()
    for index in indices:
        record = records[index]
        z = np.argmax(record["node"][:, :len(ELEMENTS)], axis=1)
        for i, j in record["bonds"]:
            counts[int(min(z[i], z[j]) * len(ELEMENTS) + max(z[i], z[j]))] += 1
    weights = torch.ones(len(ELEMENTS) ** 2)
    largest = max(counts.values())
    for kind, count in counts.items():
        weights[kind] = min(3.0, (largest / count) ** 0.5)
    return weights


def train_bond_specialist(
    records: list[dict], initial_model: Path, initial_report: Path, output: Path,
    *, epochs: int = 80, patience: int = 25,
) -> dict:
    report = json.loads(initial_report.read_text())
    initial_hash = hashlib.sha256(initial_model.read_bytes()).hexdigest()
    if report["model_sha256"] != initial_hash:
        raise ValueError("initial model hash differs from report")
    lookup = {record["name"]: i for i, record in enumerate(records)}
    if len(lookup) != len(records):
        raise ValueError("duplicate molecule names")
    split = {key: [lookup[name] for name in report["split"][key]]
             for key in ("train", "validation", "test")}
    if set().union(*map(set, split.values())) != set(range(len(records))):
        raise ValueError("initial split does not cover the dataset")
    if sum(len(value) for value in split.values()) != len(records):
        raise ValueError("initial split partitions overlap")
    weights = _class_weights(records, split["train"])
    torch.set_num_threads(min(4, torch.get_num_threads()))
    candidates = []
    saved = []
    for balanced in (False, True):
        for seed in (7, 19, 31):
            set_reproducible_seed(seed)
            model = load_model(initial_model)

            def loss(candidate: torch.nn.Module, batch: dict) -> torch.Tensor:
                predicted, _ = candidate(batch)
                error = predicted - (batch["bond_target"] - batch["bond_source"])
                robust = torch.sqrt((error / 0.01).square() + 0.1 ** 2)
                if balanced:
                    sample_weights = weights[_bond_type_ids(batch)]
                    return (robust * sample_weights).sum() / sample_weights.sum()
                return robust.mean()

            fit = fit_supervised(
                model,
                batches=lambda epoch: _batches(records, split["train"], 16,
                                               shuffle=True, seed=seed + epoch),
                loss=loss,
                validation=lambda candidate: metrics(candidate, records, split["validation"])["bond_corrected_mae"],
                config=TrainingConfig(epochs=epochs, patience=patience,
                                      learning_rate=5.0e-5, scheduler_patience=8),
            )
            val = metrics(model, records, split["validation"])["bond_corrected_mae"]
            row = {"balanced": balanced, "seed": seed, **fit, "validation_bond_mae_A": val}
            print(f"balanced={balanced} seed={seed} epoch={fit['best_epoch']} val_bond={val:.6f}", flush=True)
            candidates.append(row)
            saved.append((model, row))
    mean_scores = {balanced: float(np.mean([row["validation_bond_mae_A"]
                                            for row in candidates if row["balanced"] == balanced]))
                   for balanced in (False, True)}
    winning = min(mean_scores, key=mean_scores.get)
    model, selected = min((item for item in saved if item[1]["balanced"] == winning),
                          key=lambda item: item[1]["validation_bond_mae_A"])
    checkpoint = torch.load(initial_model, map_location="cpu", weights_only=True)
    checkpoint["state_dict"] = model.state_dict()
    output.mkdir(parents=True, exist_ok=True)
    model_path = output / "model.pt"
    torch.save(checkpoint, model_path)
    result = {
        "schema": "matrix.geomlearn.bond_specialist_report.v1",
        "initial_model_sha256": initial_hash,
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "split": report["split"],
        "candidate_runs": candidates,
        "loss_mean_validation_bond_mae_A": {str(key): value for key, value in mean_scores.items()},
        "selected": selected,
        "train": metrics(model, records, split["train"]),
        "validation": metrics(model, records, split["validation"]),
        "test": metrics(model, records, split["test"]),
        "test_used_for_selection": False,
    }
    (output / "report.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(f"Selected balanced={winning}, seed={selected['seed']}; "
          f"test bond MAE={result['test']['bond_corrected_mae']:.6f} A", flush=True)
    return result
