"""Train the compact equivariant refiner one molecule at a time."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import torch

from .data import load_records, tensorize_batch
from .losses import internal_coordinate_loss, internal_coordinate_targets
from .model import GeometryRefiner


def choose_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    # These are very small, irregular graphs. On Apple Silicon the measured MPS
    # dispatch overhead dominates; CPU is substantially faster for LCB25. MPS
    # remains explicitly available through --device mps for larger datasets.
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_model(model: GeometryRefiner, sample: dict[str, Any]) -> dict[str, torch.Tensor]:
    precise_kwargs = ({'precise_coordinates': sample.get('source_precise')}
                      if getattr(model,'plane_feature_mode','legacy') != 'legacy' else {})
    return model(
        sample["z"],
        sample["mass"],
        sample["descriptors"],
        sample["source"],
        sample["bonds"],
        sample["bond_orders"],
        sample["angles"],
        sample["hydrogen_bonds"],
        sample["hydrogen_bond_features"],
        sample["batch"],
        sample["quartets"],
        **precise_kwargs,
    )


@torch.no_grad()
def evaluate(
    model: GeometryRefiner,
    records: list[dict[str, Any]],
    device: torch.device,
    batch_size: int = 32,
    loss_kwargs: dict[str, float] | None = None,
) -> dict[str, float]:
    model.eval()
    loss_sum = bond_error = angle_error = 0.0
    baseline_bond = baseline_angle = 0.0
    bond_count = angle_count = batch_count = 0
    for start in range(0, len(records), batch_size):
        sample = tensorize_batch(records[start : start + batch_size], device)
        output = run_model(model, sample)
        loss, _ = internal_coordinate_loss(output, sample, **(loss_kwargs or {}))
        bond_target, angle_target = internal_coordinate_targets(sample)
        loss_sum += float(loss)
        batch_count += 1
        bond_error += float((output["bond_correction"] - bond_target).abs().sum())
        angle_error += float((output["angle_correction"] - angle_target).abs().sum())
        baseline_bond += float(bond_target.abs().sum())
        baseline_angle += float(angle_target.abs().sum())
        bond_count += bond_target.numel()
        angle_count += angle_target.numel()
    metrics = {
        "loss": loss_sum / max(batch_count, 1),
        "bond_mae_angstrom": bond_error / max(bond_count, 1),
        "angle_mae_degrees": angle_error / max(angle_count, 1) * 180.0 / math.pi,
        "source_bond_mae_angstrom": baseline_bond / max(bond_count, 1),
        "source_angle_mae_degrees": baseline_angle / max(angle_count, 1) * 180.0 / math.pi,
    }
    metrics["bond_improvement_percent"] = 100.0 * (
        1.0 - metrics["bond_mae_angstrom"] / max(metrics["source_bond_mae_angstrom"], 1e-12)
    )
    metrics["angle_improvement_percent"] = 100.0 * (
        1.0 - metrics["angle_mae_degrees"] / max(metrics["source_angle_mae_degrees"], 1e-12)
    )
    metrics["selection_score"] = (
        metrics["bond_mae_angstrom"] / max(metrics["source_bond_mae_angstrom"], 1e-12)
        + metrics["angle_mae_degrees"] / max(metrics["source_angle_mae_degrees"], 1e-12)
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/lcb25.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("checkpoints/best-v4-hpcs2.pt"))
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers-per-step", type=int, default=3)
    parser.add_argument("--refinement-steps", type=int, default=1)
    parser.add_argument("--n-rbf", type=int, default=16)
    parser.add_argument("--cutoff", type=float, default=5.0)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--skip-test", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = choose_device(args.device)
    print(
        json.dumps(
            {
                "device": str(device),
                "mps_built": torch.backends.mps.is_built(),
                "mps_available": torch.backends.mps.is_available(),
            }
        )
    )
    train_records = load_records(args.dataset, "train")
    validation_records = load_records(args.dataset, "validation")
    test_records = [] if args.skip_test else load_records(args.dataset, "test")
    model = GeometryRefiner(
        hidden=args.hidden,
        layers_per_step=args.layers_per_step,
        refinement_steps=args.refinement_steps,
        n_rbf=args.n_rbf,
        cutoff=args.cutoff,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.6, patience=12)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    stale = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        random.shuffle(train_records)
        running = 0.0
        batches = 0
        for start in range(0, len(train_records), args.batch_size):
            sample = tensorize_batch(train_records[start : start + args.batch_size], device)
            output = run_model(model, sample)
            loss, _ = internal_coordinate_loss(output, sample)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            running += float(loss.detach())
            batches += 1
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
        metrics = evaluate(model, validation_records, device, args.batch_size)
        scheduler.step(metrics["selection_score"])
        print(json.dumps({"epoch": epoch, "train_loss": running / max(batches, 1), **metrics}))
        if metrics["selection_score"] < best:
            best = metrics["selection_score"]
            stale = 0
            torch.save(
                {
                    "architecture_version": 4,
                    "model": model.state_dict(),
                    "model_config": {
                        "hidden": args.hidden,
                        "layers_per_step": args.layers_per_step,
                        "refinement_steps": args.refinement_steps,
                        "n_rbf": args.n_rbf,
                        "cutoff": args.cutoff,
                        "dropout": args.dropout,
                    },
                    "training_config": {
                        "learning_rate": args.learning_rate,
                        "weight_decay": args.weight_decay,
                        "batch_size": args.batch_size,
                        "seed": args.seed,
                    },
                    "validation": metrics,
                },
                args.output,
            )
        else:
            stale += 1
            if stale >= args.patience:
                break

    checkpoint = torch.load(args.output, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    if not args.skip_test:
        print(json.dumps({"test": evaluate(model, test_records, device, args.batch_size)}, indent=2))


if __name__ == "__main__":
    main()
