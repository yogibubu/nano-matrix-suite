#!/usr/bin/env python3
"""Benchmark the canonical MATRIX Python/native topology backends."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
import platform
import statistics
import time

import numpy as np

from matrix_chem import native_topology_build_info
from matrix_chem.topology import cycle_basis
from matrix_chem.topology.cycle_basis import elementary_cycle_basis
from matrix_chem.topology.continuous_graph import ContinuousGraph
from matrix_chem.topology.discrete_graph import DiscreteGraph
from matrix_switch import STRICT_SWITCH, smiles_to_cartesian


class Graph:
    def __init__(self, rows: int, columns: int) -> None:
        self.natoms = rows * columns
        self.Z = np.full(self.natoms, 6, dtype=int)
        edges = []
        for row in range(rows):
            for column in range(columns):
                atom = row * columns + column
                if row + 1 < rows:
                    edges.append((atom, atom + columns))
                if column + 1 < columns:
                    edges.append((atom, atom + 1))
        self.bonds = sorted(edges)
        self.bonds_are_canonical_sorted = True
        self.adjacency = [set() for _ in range(self.natoms)]
        for left, right in self.bonds:
            self.adjacency[left].add(right)
            self.adjacency[right].add(left)

    def neighbors(self, atom: int) -> set[int]:
        return self.adjacency[atom]


def timed(function, repeats: int) -> float:
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        samples.append(time.perf_counter() - start)
    return statistics.median(samples)


@contextmanager
def numerical_backend(name: str):
    previous = os.environ.get("MATRIX_NUMERICAL_BACKEND")
    os.environ["MATRIX_NUMERICAL_BACKEND"] = name
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("MATRIX_NUMERICAL_BACKEND", None)
        else:
            os.environ["MATRIX_NUMERICAL_BACKEND"] = previous


def matrix_cycle_time(graph: Graph, backend: str, repeats: int) -> float:
    def evaluate():
        cycle_basis._CYCLE_BASIS_CACHE.clear()
        return elementary_cycle_basis(
            graph,
            allowed_atoms=set(range(graph.natoms)),
        )

    with numerical_backend(backend):
        evaluate()
        return timed(evaluate, repeats)


def coordinate_pipeline_benchmarks(repeats: int) -> list[dict[str, object]]:
    """Benchmark SWITCH-seed-to-rings paths on representative molecules."""

    systems = {
        "glucose": "OC[C@H]1O[C@@H](O)[C@H](O)[C@@H](O)[C@H]1O",
        "caffeine": "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
        "cholesterol": "CC(C)CCCC(C)C1CCC2C3CC=C4C(C)(CCC4(C)C)C3CC=C12",
    }
    rows = []
    for name, smiles in systems.items():
        seed = smiles_to_cartesian(
            smiles,
            title=name,
            fallback_policy=STRICT_SWITCH,
        )
        coordinates = np.asarray(seed.coordinates_angstrom, dtype=float)
        from matrix_chem.topology.elements import atomic_number

        atomic_numbers = np.asarray(
            [atomic_number(symbol) for symbol in seed.atoms],
            dtype=np.int64,
        )

        def matrix_evaluate():
            cycle_basis._CYCLE_BASIS_CACHE.clear()
            continuous = ContinuousGraph(coordinates, atomic_numbers)
            discrete = DiscreteGraph(continuous)
            rings, _ = elementary_cycle_basis(
                discrete,
                allowed_atoms=set(range(discrete.natoms)),
            )
            return discrete.bonds, rings

        timings = {}
        matrix_bonds = ()
        matrix_rings = ()
        for backend in ("python", "compiled"):
            with numerical_backend(backend):
                matrix_bonds, matrix_rings = matrix_evaluate()
                timings[backend] = timed(matrix_evaluate, repeats)
        rows.append(
            {
                "name": name,
                "atoms": int(len(atomic_numbers)),
                "matrix_bonds": len(matrix_bonds),
                "matrix_cycles": len(matrix_rings),
                "seed_backend": seed.metadata["geometry_backend"],
                "seconds": {
                    "matrix_python_coordinate_to_mcb": timings["python"],
                    "matrix_compiled_coordinate_to_mcb": timings["compiled"],
                },
                "speedup_python_over_compiled": (
                    timings["python"] / timings["compiled"]
                ),
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=18)
    parser.add_argument("--columns", type=int, default=24)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    graph = Graph(args.rows, args.columns)
    python_seconds = matrix_cycle_time(graph, "python", args.repeats)
    compiled_seconds = matrix_cycle_time(graph, "compiled", args.repeats)
    payload = {
        "schema": "matrix.topology.backend-benchmark.v2",
        "system": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "atoms": graph.natoms,
        "edges": len(graph.bonds),
        "cycle_rank": len(graph.bonds) - graph.natoms + 1,
        "native": native_topology_build_info(),
        "seconds": {
            "matrix_python": python_seconds,
            "matrix_compiled": compiled_seconds,
        },
        "speedup_python_over_compiled": python_seconds / compiled_seconds,
        "coordinate_pipeline": coordinate_pipeline_benchmarks(args.repeats),
        "comparison_note": (
            "All scientific inputs and outputs use SWITCH plus the deterministic "
            "MATRIX chordless Horton minimum-cycle-basis contract."
        ),
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
