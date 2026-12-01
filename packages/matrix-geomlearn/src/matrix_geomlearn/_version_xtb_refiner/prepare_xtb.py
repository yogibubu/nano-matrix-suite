"""Build the supervised GFN2-xTB -> PCS2 dataset from audited XYZ files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .chemistry import (
    atom_descriptors,
    distance,
    hydrogen_bond_candidates,
    infer_bonds,
    pauling_bond_order,
    valence_angles,
)
from .prepare import read_xyz


def prepare_xtb(base_dataset: Path, xtb_dir: Path, output: Path, decay: float = 0.30) -> dict[str, object]:
    base = [json.loads(line) for line in base_dataset.open(encoding="utf-8")]
    rows = []
    for reference in base:
        path = xtb_dir / f"{reference['name']}.xyz"
        if not path.is_file():
            raise FileNotFoundError(f"Missing audited xTB geometry: {path}")
        source = read_xyz(path)
        if [atom.symbol for atom in source] != reference["symbols"]:
            raise ValueError(f"Atom ordering mismatch: {reference['name']}")
        bonds = infer_bonds(source)
        expected = sorted(tuple(row["atoms"]) for row in reference["bonds"])
        if bonds != expected:
            raise ValueError(f"Connectivity mismatch: {reference['name']}")
        hydrogen_bonds = hydrogen_bond_candidates(source, bonds)
        row = dict(reference)
        row.update(
            {
                "source_method": "GFN2-xTB 6.7.1",
                "hpcs2": [list(atom.xyz) for atom in source],
                "bonds": [
                    {
                        "atoms": [i, j],
                        "distance": distance(source[i], source[j]),
                        "pauling_order": pauling_bond_order(source[i], source[j], decay),
                    }
                    for i, j in bonds
                ],
                "angles": [list(value) for value in valence_angles(len(source), bonds)],
                "hydrogen_bonds": hydrogen_bonds,
                "atom_descriptors": atom_descriptors(source, bonds, decay, hydrogen_bonds),
            }
        )
        rows.append(row)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    summary = {
        "source_method": "GFN2-xTB 6.7.1",
        "target_method": "PCS2",
        "molecules": len(rows),
        "split_counts": {split: sum(row["split"] == split for row in rows) for split in ("train", "validation", "test")},
        "bonds": sum(len(row["bonds"]) for row in rows),
        "angles": sum(len(row["angles"]) for row in rows),
    }
    output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dataset", type=Path, default=Path("data/processed/lcb25.jsonl"))
    parser.add_argument("--xtb-dir", type=Path, default=Path("data/xtb/geometries"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/lcb25_xtb.jsonl"))
    args = parser.parse_args()
    print(json.dumps(prepare_xtb(args.base_dataset, args.xtb_dir, args.output), indent=2))


if __name__ == "__main__":
    main()
