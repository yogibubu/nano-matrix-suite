"""Build formyl-capped TyrDA seeds from the validated PheDA L1 geometry."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def read_xyz(path: Path):
    lines = path.read_text(encoding="utf-8").splitlines()
    count = int(lines[0])
    rows = [line.split() for line in lines[2 : 2 + count]]
    return [row[0] for row in rows], np.asarray([[float(value) for value in row[1:4]] for row in rows])


def write_xyz(path: Path, atoms, coordinates, title: str) -> None:
    with path.open("w", encoding="utf-8") as handle:
        handle.write(f"{len(atoms)}\n{title}\n")
        for atom, xyz in zip(atoms, coordinates, strict=True):
            handle.write(f"{atom:<2s} {xyz[0]: .8f} {xyz[1]: .8f} {xyz[2]: .8f}\n")


def build(source: Path, destination: Path, title: str) -> None:
    atoms, xyz = read_xyz(source)
    expected = ["H", "N", "C", "O", "H", "C", "N", "C", "C", "H", "H", "H", "H", "O", "H"]
    if atoms[:15] != expected or len(atoms) != 29:
        raise ValueError(f"unexpected PheDA atom order in {source}")

    # PheDA: C7 (index 7) is the acetyl carbonyl and C8 (index 8) its methyl.
    methyl_h_distance = float(np.mean([np.linalg.norm(xyz[index] - xyz[8]) for index in (9, 10, 11)]))
    cap_direction = xyz[8] - xyz[7]
    cap_h = xyz[7] + cap_direction / np.linalg.norm(cap_direction) * methyl_h_distance

    # Ring C21 (index 21) is para to the side-chain attachment C18; H26 is replaced by OH.
    ring_h_distance = float(np.linalg.norm(xyz[26] - xyz[21]))
    phenol_bond = 1.36
    hydroxyl_bond = 0.97
    phenol_direction = (xyz[26] - xyz[21]) / ring_h_distance
    phenol_o = xyz[21] + phenol_direction * phenol_bond
    phenol_h = phenol_o + phenol_direction * hydroxyl_bond

    # Fixed common order: backbone/caps first, then side chain.  The cap methyl
    # is replaced by one H, and the para aromatic H by O-H.
    keep = [0, 1, 2, 3, 4, 5, 6, 7]
    new_atoms = [atoms[index] for index in keep] + ["H"]
    new_xyz = [xyz[index] for index in keep] + [cap_h]
    keep = [12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28]
    new_atoms.extend(atoms[index] for index in keep)
    new_xyz.extend(xyz[index] for index in keep)
    new_atoms.extend(["O", "H"])
    new_xyz.extend([phenol_o, phenol_h])
    if len(new_atoms) != 27:
        raise AssertionError("TyrDA seed must contain 27 atoms")
    write_xyz(destination, new_atoms, np.asarray(new_xyz), title)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--title", required=True)
    args = parser.parse_args()
    build(args.source, args.destination, args.title)


if __name__ == "__main__":
    main()
