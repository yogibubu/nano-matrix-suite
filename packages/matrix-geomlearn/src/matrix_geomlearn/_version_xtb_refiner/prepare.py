"""Pair HPCS2/PCS2 XYZ files and create a compact JSONL dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from .audit import audit_dataset
from .chemistry import (
    MAX_COORDINATION,
    Atom,
    atom_descriptors,
    distance,
    hydrogen_bond_candidates,
    infer_bonds,
    neighbor_lists,
    pauling_bond_order,
    scaffold_hash,
    valence_angles,
)


def read_xyz(path: Path) -> list[Atom]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    n_atoms = int(lines[0].strip())
    records = lines[2 : 2 + n_atoms]
    if len(records) != n_atoms:
        raise ValueError(f"Incomplete XYZ: {path}")
    atoms = []
    for record in records:
        fields = record.split()
        atoms.append(Atom(fields[0], tuple(map(float, fields[1:4]))))
    return atoms


def split_from_scaffold(scaffold: str) -> str:
    bucket = int(hashlib.sha1(scaffold.encode()).hexdigest()[:8], 16) % 100
    return "train" if bucket < 80 else "validation" if bucket < 90 else "test"


def prepare(raw_dir: Path, output: Path, decay: float = 0.30) -> dict[str, object]:
    hpcs = {p.name: p for p in (raw_dir / "HPCS2").glob("*.xyz")}
    pcs = {p.name: p for p in (raw_dir / "PCS2").glob("*.xyz")}
    common, audit = audit_dataset(raw_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    split_counts: Counter[str] = Counter()
    elements: Counter[str] = Counter()
    sizes: list[int] = []
    capped_atoms = 0
    hbond_count = 0
    bond_count = 0
    angle_count = 0
    with output.open("w", encoding="utf-8") as stream:
        for filename in common:
            source = read_xyz(hpcs[filename])
            target = read_xyz(pcs[filename])
            if [a.symbol for a in source] != [a.symbol for a in target]:
                raise ValueError(f"Atom ordering mismatch: {filename}")
            bonds = infer_bonds(source)
            hydrogen_bonds = hydrogen_bond_candidates(source, bonds)
            hbond_count += len(hydrogen_bonds)
            angles = valence_angles(len(source), bonds)
            bond_count += len(bonds)
            angle_count += len(angles)
            neighbors = neighbor_lists(len(source), bonds)
            capped_atoms += sum(
                len(neighbors[i]) == MAX_COORDINATION[atom.symbol]
                for i, atom in enumerate(source)
            )
            scaffold = scaffold_hash(source, bonds)
            split = split_from_scaffold(scaffold)
            split_counts[split] += 1
            elements.update(a.symbol for a in source)
            sizes.append(len(source))
            record = {
                "name": Path(filename).stem,
                "split": split,
                "scaffold": scaffold,
                "symbols": [a.symbol for a in source],
                "atomic_numbers": [a.atomic_number for a in source],
                "masses": [a.mass for a in source],
                "hpcs2": [list(a.xyz) for a in source],
                "pcs2": [list(a.xyz) for a in target],
                "bonds": [
                    {
                        "atoms": [i, j],
                        "distance": distance(source[i], source[j]),
                        "pauling_order": pauling_bond_order(source[i], source[j], decay),
                    }
                    for i, j in bonds
                ],
                "angles": [list(angle) for angle in angles],
                "hydrogen_bonds": hydrogen_bonds,
                "atom_descriptors": atom_descriptors(source, bonds, decay, hydrogen_bonds),
            }
            stream.write(json.dumps(record, separators=(",", ":")) + "\n")
    summary = {
        "paired_molecules": len(common),
        "paired_before_audit": audit["counts"]["paired_before_audit"],
        "excluded_by_audit": audit["counts"]["excluded"],
        "unpaired_hpcs2": sorted(hpcs.keys() - pcs.keys()),
        "unpaired_pcs2": sorted(pcs.keys() - hpcs.keys()),
        "split_counts": dict(split_counts),
        "atom_count": {"min": min(sizes), "max": max(sizes), "mean": sum(sizes) / len(sizes)},
        "elements": dict(sorted(elements.items())),
        "pauling_decay_angstrom": decay,
        "rigidity_definition": "sum(Pij*Pik*cos(theta)^2)/sum(Pij*Pik)",
        "atoms_at_coordination_cap": capped_atoms,
        "hydrogen_bond_candidates": hbond_count,
        "bonds": bond_count,
        "angles": angle_count,
        "covalent_bond_rule": "distance <= covalent_radius_i + covalent_radius_j + 0.40 A",
    }
    output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    output.with_suffix(".audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/lcb25.jsonl"))
    parser.add_argument("--pauling-decay", type=float, default=0.30)
    args = parser.parse_args()
    print(json.dumps(prepare(args.raw_dir, args.output, args.pauling_decay), indent=2))


if __name__ == "__main__":
    main()
