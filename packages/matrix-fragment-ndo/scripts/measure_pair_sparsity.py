#!/usr/bin/env python3
"""Reproducible local-pair sparsity measurement for tiled water fragments."""

from __future__ import annotations

import argparse
import json
import math

import numpy as np

from matrix_fragment_ndo import FragmentSpec, build_fragment_pair_graph
from matrix_gfn2.calculator import ANGSTROM_TO_BOHR


def tiled_water_cluster(molecule_count: int, spacing_angstrom: float = 5.5):
    side = math.ceil(molecule_count ** (1.0 / 3.0))
    coordinates = []
    fragments = []
    monomer = np.asarray(((0.0, 0.0, 0.0), (0.9572, 0.0, 0.0), (-0.239, 0.927, 0.0)))
    for index in range(molecule_count):
        ix = index % side
        iy = (index // side) % side
        iz = index // (side * side)
        shift = spacing_angstrom * np.asarray((ix, iy, iz), dtype=float)
        offset = len(coordinates)
        coordinates.extend(monomer + shift)
        fragments.append(FragmentSpec(f"water-{index:04d}", (offset, offset + 1, offset + 2)))
    return np.asarray(coordinates), tuple(fragments)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=(8, 32, 128, 512))
    parser.add_argument("--cutoff-bohr", type=float, default=20.0)
    args = parser.parse_args()
    rows = []
    for count in args.sizes:
        coordinates, fragments = tiled_water_cluster(count)
        graph = build_fragment_pair_graph(
            coordinates * ANGSTROM_TO_BOHR, fragments, cutoff_bohr=args.cutoff_bohr
        )
        report = graph.report
        atom_pair_total = report.atom_count * (report.atom_count - 1) // 2
        rows.append({
            "water_fragments": count,
            "atoms": report.atom_count,
            "cutoff_bohr": report.cutoff_bohr,
            "possible_cross_fragment_pairs": report.possible_cross_fragment_pairs,
            "active_cross_fragment_pairs": report.active_cross_fragment_pairs,
            "cross_fragment_fill_fraction": report.cross_fragment_fill_fraction,
            "geometry_candidate_pairs_including_intrafragment": report.geometry_candidate_pairs,
            "all_atom_pair_fill_fraction": report.geometry_candidate_pairs / atom_pair_total if atom_pair_total else 0.0,
            "active_fragment_edges": report.active_fragment_pairs,
        })
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
