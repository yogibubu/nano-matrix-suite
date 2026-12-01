#!/usr/bin/env python3
"""Build the explicit saccharin primitive-coordinate manifest for ZAFF.

The manifest is intentionally independent of SONIC.  It records the frozen
PPCS2 topology and the local primitive pool used by the ZAFF fit.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def read_xyzin(path: Path):
    lines = path.read_text().splitlines()
    natoms = int(lines[0].strip())
    atoms = [line.split()[0] for line in lines[2 : 2 + natoms]]
    bonds: list[tuple[int, int]] = []
    rings: list[tuple[int, ...]] = []
    section = None
    for line in lines[2 + natoms :]:
        if line == "[BONDS]":
            section = "bonds"
            continue
        if line == "[RINGS]":
            section = "rings"
            continue
        if line.startswith("["):
            section = None
        if section == "bonds" and re.fullmatch(r"\d+\s+\d+", line):
            bonds.append(tuple(map(int, line.split())))
        if section == "rings":
            match = re.match(r"\d+\s+SIZE=\d+\s+ATOMS=(.*)", line)
            if match:
                rings.append(tuple(map(int, match.group(1).split())))
    return atoms, sorted(bonds), rings


def build(path: Path) -> dict[str, object]:
    atoms, bonds, rings = read_xyzin(path)
    adjacency = {atom: set() for atom in range(1, len(atoms) + 1)}
    for left, right in bonds:
        adjacency[left].add(right)
        adjacency[right].add(left)

    angles = []
    for center in sorted(adjacency):
        neighbours = sorted(adjacency[center])
        for left_index, left in enumerate(neighbours):
            for right in neighbours[left_index + 1 :]:
                angles.append([left, center, right])

    soop = []
    tricoordinate = []
    tetracoordinate = []
    for center in sorted(adjacency):
        neighbours = sorted(adjacency[center])
        if len(neighbours) == 3:
            tricoordinate.append(center)
            for moving in neighbours:
                plane = [centre for centre in neighbours if centre != moving]
                soop.append({
                    "center": center,
                    "moving": moving,
                    "plane": [center, *plane],
                    "definition": "moving atom out of plane of the other three atoms",
                })
        elif len(neighbours) == 4:
            tetracoordinate.append(center)

    ring_edges = {
        tuple(sorted((left, right)))
        for ring in rings
        for left, right in zip(ring, ring[1:] + ring[:1])
    }
    dihedrals = set()
    for left, right in bonds:
        if tuple(sorted((left, right))) in ring_edges:
            continue
        for first in adjacency[left] - {right}:
            for last in adjacency[right] - {left}:
                if len({first, left, right, last}) != 4:
                    continue
                candidate = (first, left, right, last)
                dihedrals.add(min(candidate, candidate[::-1]))

    return {
        "schema": "matrix.zaff.saccharin_primitive_manifest.v1",
        "reference_geometry": str(path),
        "indexing": "one_based",
        "rings": [list(ring) for ring in rings],
        "coordinates": {
            "R": [list(pair) for pair in bonds],
            "A": angles,
            "SOOP": soop,
            "D_exocyclic": [list(item) for item in sorted(dihedrals)],
        },
        "centres": {
            "tricoordinate": tricoordinate,
            "tetracoordinate": tetracoordinate,
        },
        "counts": {
            "R": len(bonds),
            "A": len(angles),
            "SOOP": len(soop),
            "D_exocyclic": len(dihedrals),
            "total": len(bonds) + len(angles) + len(soop) + len(dihedrals),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("xyzin", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(build(args.xyzin), indent=2) + "\n")


if __name__ == "__main__":
    main()
