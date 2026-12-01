"""Predict PCS2-level bond lengths and valence angles from one XYZ geometry."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from .chemistry import (
    atom_descriptors,
    distance,
    hydrogen_bond_candidates,
    infer_bonds,
    pauling_bond_order,
    valence_angles,
)
from .data import tensorize
from .losses import angle_values, pair_distances
from .model import GeometryRefiner
from .prepare import read_xyz
from .train import choose_device, run_model


def make_record(input_path: Path) -> dict[str, object]:
    atoms = read_xyz(input_path)
    bonds = infer_bonds(atoms)
    hydrogen_bonds = hydrogen_bond_candidates(atoms, bonds)
    coordinates = [list(atom.xyz) for atom in atoms]
    return {
        "name": input_path.stem,
        "symbols": [atom.symbol for atom in atoms],
        "atomic_numbers": [atom.atomic_number for atom in atoms],
        "masses": [atom.mass for atom in atoms],
        "hpcs2": coordinates,
        "pcs2": coordinates,
        "bonds": [
            {
                "atoms": [i, j],
                "distance": distance(atoms[i], atoms[j]),
                "pauling_order": pauling_bond_order(atoms[i], atoms[j]),
            }
            for i, j in bonds
        ],
        "angles": [list(value) for value in valence_angles(len(atoms), bonds)],
        "hydrogen_bonds": hydrogen_bonds,
        "atom_descriptors": atom_descriptors(atoms, bonds, hydrogen_bonds=hydrogen_bonds),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Write direct bond/angle predictions; no Cartesian reconstruction is performed."
    )
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path, help="Output JSON containing source, delta, and predicted primitives")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/best-v4-hpcs2.pt"))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = choose_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    if checkpoint.get("architecture_version") != 4:
        raise ValueError("Checkpoint incompatibile: serve un modello diretto con architettura v4")
    model = GeometryRefiner(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    record = make_record(args.input)
    sample = tensorize(record, device)
    with torch.no_grad():
        prediction = run_model(model, sample)

    source_bonds = pair_distances(sample["source"], sample["bonds"])
    source_angles = angle_values(sample["source"], sample["angles"])
    predicted_bonds = source_bonds + prediction["bond_correction"]
    predicted_angles = source_angles + prediction["angle_correction"]
    factor = 180.0 / math.pi
    report = {
        "input": str(args.input),
        "checkpoint": str(args.checkpoint),
        "representation": "direct_internal_coordinates_no_cartesian_reconstruction",
        "bonds": [
            {
                "atoms": pair,
                "source_angstrom": float(before),
                "delta_ai_angstrom": float(after - before),
                "source_plus_delta_ai_angstrom": float(after),
            }
            for pair, before, after in zip(
                [row["atoms"] for row in record["bonds"]], source_bonds.cpu(), predicted_bonds.cpu()
            )
        ],
        "angles": [
            {
                "atoms": indices,
                "source_degrees": float(before * factor),
                "delta_ai_degrees": float((after - before) * factor),
                "source_plus_delta_ai_degrees": float(after * factor),
            }
            for indices, before, after in zip(record["angles"], source_angles.cpu(), predicted_angles.cpu())
        ],
        "hydrogen_bonds": record["hydrogen_bonds"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
