"""Explicit graph 1-2/1-3/1-4 features and periodic torsion targets.

The original v5 records and checkpoint stay unchanged. This adapter creates
v6 inputs from the same source-side ORACLE descriptors and BDPCS3 labels.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from matrix_chem.primitive_coordinates import dihedral

from .data import angle_degrees


HIGHER_ORDER_EDGE_FIELDS = (
    "distance_A", "bond_order", "covalent", "spatial", "hydrogen_bond",
    "hbond_strength", "graph_1_2", "graph_1_3", "graph_1_4",
)


def wrap_radians(values: np.ndarray) -> np.ndarray:
    return (np.asarray(values) + np.pi) % (2.0 * np.pi) - np.pi


def _neighbors(bonds: np.ndarray, atom_count: int) -> list[set[int]]:
    adjacency = [set() for _ in range(atom_count)]
    for left, right in bonds:
        adjacency[int(left)].add(int(right))
        adjacency[int(right)].add(int(left))
    return adjacency


def _graph_distances(adjacency: list[set[int]], start: int) -> dict[int, int]:
    distances = {start: 0}
    queue = deque([start])
    while queue:
        atom = queue.popleft()
        if distances[atom] == 3:
            continue
        for neighbor in adjacency[atom]:
            if neighbor not in distances:
                distances[neighbor] = distances[atom] + 1
                queue.append(neighbor)
    return distances


def augment_record(record: dict, target: np.ndarray | None = None) -> dict:
    """Return a separate v6 record, retaining v5 data and atom ordering."""
    source = np.asarray(record["coordinates"], dtype=float)
    target = source if target is None else np.asarray(target, dtype=float)
    if source.shape != target.shape:
        raise ValueError("source and target geometries differ in shape")
    bonds = np.asarray(record["bonds"], dtype=int).reshape(-1, 2)
    adjacency = _neighbors(bonds, len(source))
    distances = [_graph_distances(adjacency, i) for i in range(len(source))]
    original = {
        (int(i), int(j)): np.asarray(feature, dtype=np.float32)
        for (i, j), feature in zip(record["edge_index"], record["edge_features"])
    }
    pairs = set(original)
    for i, row in enumerate(distances):
        for j, separation in row.items():
            if i != j and separation <= 3:
                pairs.add((i, j))
    edge_index, edge_features = [], []
    for i, j in sorted(pairs):
        graph_distance = distances[i].get(j)
        base = original.get((i, j))
        if base is None:
            base = np.array([np.linalg.norm(source[i] - source[j]), 0., 0., 1., 0., 0.],
                            dtype=np.float32)
        edge_index.append((i, j))
        edge_features.append(np.concatenate((base, np.array(
            [float(graph_distance == order) for order in (1, 2, 3)], dtype=np.float32))))

    quartets = set()
    for j, k in bonds:
        for i in adjacency[j] - {int(k)}:
            for ell in adjacency[k] - {int(j)}:
                atoms = (i, int(j), int(k), ell)
                if len(set(atoms)) != 4:
                    continue
                if (angle_degrees(source, i, int(j), int(k)) >= 165.0 or
                        angle_degrees(source, int(j), int(k), ell) >= 165.0):
                    continue
                quartets.add(min(atoms, atoms[::-1]))
    torsions, source_phases, target_phases = [], [], []
    for atoms in sorted(quartets):
        s, t = dihedral(*atoms, source), dihedral(*atoms, target)
        if np.isfinite(s) and np.isfinite(t):
            torsions.append(atoms)
            source_phases.append(s)
            target_phases.append(t)
    enriched = dict(record)
    enriched.update({
        "edge_index": np.asarray(edge_index, dtype=np.int64).reshape(-1, 2),
        "edge_features": np.asarray(edge_features, dtype=np.float32).reshape(-1, len(HIGHER_ORDER_EDGE_FIELDS)),
        "torsions": np.asarray(torsions, dtype=np.int64).reshape(-1, 4),
        "torsion_source": np.asarray(source_phases, dtype=np.float32),
        "torsion_target": np.asarray(target_phases, dtype=np.float32),
    })
    return enriched
