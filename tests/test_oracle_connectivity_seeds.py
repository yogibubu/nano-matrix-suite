"""Independent completeness and identity checks for the two graph generators."""

from itertools import combinations, permutations, product
import json

import networkx as nx
import numpy as np
import pytest

from matrix_oracle.cli import main
from matrix_oracle.connectivity_seeds import build_connectivity_seeds, enumerate_connectivities


def canonical(elements, edges):
    groups = [tuple(i for i, a in enumerate(elements) if a == e) for e in sorted(set(elements))]
    return min(
        tuple(sorted(tuple(sorted((p[i], p[j]))) for i, j in edges))
        for grouped in product(*(permutations(group) for group in groups))
        for p in [dict(zip(sum(groups, ()), sum(grouped, ()), strict=True))]
    )


def exhaustive(elements, caps, minima=None, allowed=None):
    n = len(elements)
    pairs = [
        p
        for p in combinations(range(n), 2)
        if allowed is None or tuple(sorted(elements[i] for i in p)) in allowed
    ]
    expected = set()
    for count in range(n - 1, len(pairs) + 1):
        for edges in combinations(pairs, count):
            graph = nx.empty_graph(n)
            graph.add_edges_from(edges)
            if nx.is_connected(graph) and all(
                (minima or {}).get(a, 1) <= graph.degree(i) <= caps[a]
                for i, a in enumerate(elements)
            ):
                expected.add(canonical(elements, edges))
    return expected


@pytest.mark.parametrize(
    "elements,caps,minima,allowed,count",
    [
        (["Cl", "O", "C", "Cl", "S"], dict(C=4, O=2, S=4, Cl=1), None, None, 16),
        (["O", "Cl", "Cl", "C", "S"], dict(C=4, O=3, S=4, Cl=2), None, None, 148),
        (["O", "O", "C", "C"], dict(C=3, O=2), {"C": 2}, {("C", "O"), ("C", "C")}, None),
        (["Cl", "Cl", "S", "S", "O", "O"], dict(Cl=1, S=5, O=2), None, None, None),
    ],
)
def test_complete_without_duplicates(elements, caps, minima, allowed, count):
    ordered = sorted(elements, key=["C", "O", "S", "Cl"].index)
    expected = exhaustive(ordered, caps, minima, allowed)
    for strategy in ("prefix", "growth"):
        result = enumerate_connectivities(
            elements, caps, min_degree=minima, allowed_pairs=allowed, strategy=strategy
        )
        graphs = result["graphs"]
        keys = [canonical(result["elements"], g["edges"]) for g in graphs]
        assert set(keys) == expected
        assert len(keys) == len(expected)
        if count is not None:
            assert len(keys) == count


def test_auto_growth_supports_long_bounded_chain():
    result = enumerate_connectivities(["C"] * 9, {"C": 2})
    assert result["strategy"] == "growth"
    assert sorted(g["cycle_rank"] for g in result["graphs"]) == [0, 1]


def test_seed_geometry_and_cli_budget(tmp_path):
    result = build_connectivity_seeds(["Cl", "Cl"], {"Cl": 1}, starts=2, seed=3)
    for seed in result["graphs"][0]["seeds"]:
        xyz = np.asarray(seed["coordinates_angstrom"])
        np.testing.assert_allclose(xyz.mean(0), 0, atol=1e-14)
        assert seed["max_bond_error_angstrom"] < 0.01
    output = tmp_path / "graphs.json"
    args = [
        "connectivity-seeds",
        "C",
        "O",
        "S",
        "--max-degree",
        "C=2",
        "--max-degree",
        "O=2",
        "--max-degree",
        "S=2",
        "--graphs-only",
        "-o",
        str(output),
    ]
    assert main(args + ["--search-budget", "1"]) == 2
    assert not output.exists()
    assert main(args) == 0
    assert len(json.loads(output.read_text())["graphs"]) == 4
    assert main(args) == 2
