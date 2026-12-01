"""Command-line interface for the nano-MATRIX geometry-learning tool."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import prepare_dataset, prepare_pair
from .train import load_model, predict, read_dataset, train_and_select, write_dataset


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="matrix-geomlearn")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Compute source-side LCB26 synthon features")
    prepare.add_argument("--repo", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--include-bdpcs3", action="store_true",
                         help="Append validated BDPCS3-only molecules to PCS2 pairs")
    train = commands.add_parser("train", help="Select and train a correction model")
    train.add_argument("--dataset", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--epochs", type=int, default=180)
    train.add_argument("--patience", type=int, default=50)
    train.add_argument("--focus-bonds", action="store_true",
                       help="Weight bond loss more strongly and select by validation bond MAE")
    higher = commands.add_parser("train-higher-order", help="Train 1-2/1-3/1-4 bond-angle-torsion model")
    higher.add_argument("--dataset", type=Path, required=True)
    higher.add_argument("--repo", type=Path, required=True)
    higher.add_argument("--output", type=Path, required=True)
    higher.add_argument("--epochs", type=int, default=180)
    higher.add_argument("--patience", type=int, default=35)
    bonds = commands.add_parser("train-bonds", help="Fine-tune bond distances from a trained checkpoint")
    bonds.add_argument("--dataset", type=Path, required=True)
    bonds.add_argument("--initial-model", type=Path, required=True)
    bonds.add_argument("--initial-report", type=Path, required=True)
    bonds.add_argument("--output", type=Path, required=True)
    bonds.add_argument("--epochs", type=int, default=80)
    bonds.add_argument("--patience", type=int, default=25)
    boost = commands.add_parser("train-bond-booster", help="Fit a small bond expert on existing synthon features")
    boost.add_argument("--dataset", type=Path, required=True)
    boost.add_argument("--base-ensemble", type=Path, required=True)
    boost.add_argument("--split-report", type=Path, required=True)
    boost.add_argument("--output", type=Path, required=True)
    core = commands.add_parser("train-bond-core", help="Freeze independent C-C and C-H experts")
    core.add_argument("--dataset", type=Path, required=True)
    core.add_argument("--base-ensemble", type=Path, required=True)
    core.add_argument("--split-report", type=Path, required=True)
    core.add_argument("--output", type=Path, required=True)
    extend = commands.add_parser("train-bond-extension", help="Add other bonds without changing C-C/C-H")
    extend.add_argument("--dataset", type=Path, required=True)
    extend.add_argument("--core", type=Path, required=True)
    extend.add_argument("--split-report", type=Path, required=True)
    extend.add_argument("--output", type=Path, required=True)
    blend = commands.add_parser("blend", help="Calibrate a two-model ensemble on validation only")
    blend.add_argument("--dataset", type=Path, required=True)
    blend.add_argument("--model-a", type=Path, required=True)
    blend.add_argument("--report-a", type=Path, required=True)
    blend.add_argument("--model-b", type=Path, required=True)
    blend.add_argument("--report-b", type=Path, required=True)
    blend.add_argument("--output", type=Path, required=True)
    infer = commands.add_parser("predict", help="Predict corrected bond lengths and angles")
    infer.add_argument("--model", type=Path, required=True)
    infer.add_argument("--xyz", type=Path, required=True)
    infer.add_argument("--charge", type=int, default=0)
    infer.add_argument("--multiplicity", type=int, default=1)
    infer.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        write_dataset(prepare_dataset(args.repo, include_bdpcs3=args.include_bdpcs3), args.output)
    elif args.command == "train":
        train_and_select(read_dataset(args.dataset), args.output,
                         epochs=args.epochs, patience=args.patience,
                         focus_bonds=args.focus_bonds)
    elif args.command == "train-higher-order":
        from .higher_order_train import train_final

        train_final(args.dataset, args.repo, args.output,
                    epochs=args.epochs, patience=args.patience)
    elif args.command == "train-bonds":
        from .bond_specialist import train_bond_specialist
        train_bond_specialist(read_dataset(args.dataset), args.initial_model,
                              args.initial_report, args.output,
                              epochs=args.epochs, patience=args.patience)
    elif args.command == "train-bond-booster":
        from .bond_booster import train_bond_booster
        train_bond_booster(read_dataset(args.dataset), args.base_ensemble,
                           args.split_report, args.output)
    elif args.command == "train-bond-core":
        from .staged_bonds import train_core
        train_core(read_dataset(args.dataset), args.base_ensemble,
                   args.split_report, args.output)
    elif args.command == "train-bond-extension":
        from .staged_bonds import train_extension
        train_extension(read_dataset(args.dataset), args.core,
                        args.split_report, args.output)
    elif args.command == "blend":
        from .ensemble import write_ensemble
        write_ensemble(args.output, args.model_a, args.report_a,
                       args.model_b, args.report_b, read_dataset(args.dataset))
    else:
        record = prepare_pair(args.xyz.stem, args.xyz, args.xyz,
                              charge=args.charge, multiplicity=args.multiplicity)
        if args.model.suffix == ".json":
            schema = json.loads(args.model.read_text()).get("schema")
            if schema == "matrix.geomlearn.bond_booster.v1":
                from .bond_booster import load_bond_booster
                model = load_bond_booster(args.model)
            elif schema == "matrix.geomlearn.bond_core.v1":
                from .staged_bonds import load_core
                model = load_core(args.model)
            elif schema == "matrix.geomlearn.bond_extension.v1":
                from .staged_bonds import load_extension
                model = load_extension(args.model)
            elif schema == "matrix.geomlearn.ensemble.v1":
                from .ensemble import load_ensemble
                model = load_ensemble(args.model)
            else:
                raise ValueError(f"unsupported model manifest schema: {schema}")
        else:
            model = load_model(args.model)
        if getattr(model, "torsion_readout", False):
            from .higher_order import augment_record

            record = augment_record(record)
        result = predict(model, record)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
