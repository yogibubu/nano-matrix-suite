from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import numpy as np
import pytest

from matrix_chem import build_topology_objects, read_geometry
from matrix_chem.topology.elements import atomic_number


ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / "tests" / "fixtures" / "golden_corpus" / "scientific_suite_v1.json"


def _registry() -> dict[str, object]:
    return json.loads(SUITE.read_text(encoding="utf-8"))


def _formula(atoms: tuple[str, ...]) -> str:
    counts = Counter(atoms)
    order = (["C", "H"] if "C" in counts else []) + sorted(
        element for element in counts if element not in {"C", "H"}
    )
    return "".join(
        element + (str(counts[element]) if counts[element] != 1 else "")
        for element in order
    )


def _fragment_count(adjacency) -> int:
    unseen = set(range(len(adjacency)))
    count = 0
    while unseen:
        count += 1
        pending = [unseen.pop()]
        while pending:
            atom = pending.pop()
            neighbors = unseen.intersection(adjacency[atom])
            unseen.difference_update(neighbors)
            pending.extend(neighbors)
    return count


def _rotatable_bonds(discrete_graph, rings) -> int:
    ring_bonds = {
        tuple(sorted(bond))
        for ring in rings
        for bond in ring.bonds
    }
    heavy_degree = {
        atom: sum(int(discrete_graph.Z[neighbor]) > 1 for neighbor in discrete_graph.adjacency[atom])
        for atom in range(discrete_graph.natoms)
    }
    return sum(
        1
        for left, right in discrete_graph.bonds
        if int(discrete_graph.Z[left]) > 1
        and int(discrete_graph.Z[right]) > 1
        and heavy_degree[left] > 1
        and heavy_degree[right] > 1
        and tuple(sorted((left, right))) not in ring_bonds
    )


def test_representative_suite_registry_has_complete_unique_category_coverage():
    registry = _registry()
    cases = registry["cases"]
    categories = [case["category"] for case in cases]

    assert registry["schema"] == "matrix.scientific_suite.v1"
    assert set(categories) == set(registry["required_categories"])
    assert len(categories) == len(set(categories))
    assert len({case["id"] for case in cases}) == len(cases)
    for case in cases:
        assert (ROOT / case["path"]).is_file(), case["path"]


@pytest.mark.parametrize("case", _registry()["cases"], ids=lambda case: case["id"])
def test_representative_molecule_scientific_invariants(case):
    geometry = read_geometry(ROOT / case["path"])
    numbers = np.asarray([atomic_number(atom) for atom in geometry.atoms], dtype=int)
    continuous, discrete, rings, _synthons, aromaticity = build_topology_objects(
        geometry.coordinates_angstrom,
        numbers,
    )
    expected = case["expected"]

    assert geometry.natoms == expected["natoms"]
    assert _formula(geometry.atoms) == expected["formula"]
    assert np.all(np.isfinite(geometry.coordinates_angstrom))
    assert _fragment_count(discrete.adjacency) == expected["fragment_count"]
    assert np.all(np.isfinite(continuous.coordination_numbers))
    if "linear" in expected:
        centered = geometry.coordinates_angstrom - geometry.coordinates_angstrom.mean(axis=0)
        singular_values = np.linalg.svd(centered, compute_uv=False)
        linear = bool(singular_values[1] <= max(singular_values[0], 1.0) * 1.0e-8)
        assert linear is expected["linear"]
    if "min_rings" in expected:
        assert len(rings.rings) >= expected["min_rings"]
    if "min_aromatic_rings" in expected:
        assert len(aromaticity.aromatic_rings) >= expected["min_aromatic_rings"]
    rotatable = _rotatable_bonds(discrete, rings)
    if "min_rotatable_bonds" in expected:
        assert rotatable >= expected["min_rotatable_bonds"]
    if "max_rotatable_bonds" in expected:
        assert rotatable <= expected["max_rotatable_bonds"]
    if "metal_atomic_numbers" in expected:
        assert sorted(set(numbers).intersection(expected["metal_atomic_numbers"])) == expected[
            "metal_atomic_numbers"
        ]
