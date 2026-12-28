from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from matrix_chem import native_topology_build_info
from matrix_chem.topology import cycle_basis
from matrix_chem.topology.cycle_basis import elementary_cycle_basis
from matrix_chem.topology.gpu_perception import GPUCandidatePairs
from matrix_chem.topology.continuous_graph import ContinuousGraph
from matrix_chem.topology.discrete_graph import DiscreteGraph


class _Graph:
    def __init__(self, natoms: int, edges: list[tuple[int, int]]) -> None:
        self.natoms = natoms
        self.Z = np.full(natoms, 6, dtype=int)
        self.bonds = sorted(tuple(sorted(edge)) for edge in edges)
        self.bonds_are_canonical_sorted = True
        self.adjacency = [set() for _ in range(natoms)]
        for left, right in self.bonds:
            self.adjacency[left].add(right)
            self.adjacency[right].add(left)

    def neighbors(self, atom: int) -> set[int]:
        return self.adjacency[atom]


def _cycle_edges(size: int, offset: int = 0) -> list[tuple[int, int]]:
    return [
        (offset + atom, offset + (atom + 1) % size)
        for atom in range(size)
    ]


def _grid(rows: int, columns: int) -> _Graph:
    edges = []
    for row in range(rows):
        for column in range(columns):
            atom = row * columns + column
            if row + 1 < rows:
                edges.append((atom, atom + columns))
            if column + 1 < columns:
                edges.append((atom, atom + 1))
    return _Graph(rows * columns, edges)


def _cases() -> tuple[_Graph, ...]:
    macrocycle = _Graph(128, _cycle_edges(128))
    cubane = _Graph(
        8,
        [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 0),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 4),
            (0, 4),
            (1, 5),
            (2, 6),
            (3, 7),
        ],
    )
    spiro = _Graph(
        11,
        _cycle_edges(6) + [(0, 6), (6, 7), (7, 8), (8, 9), (9, 10), (10, 0)],
    )
    return macrocycle, cubane, spiro, _grid(7, 9)


def _evaluate(graph: _Graph, backend: str, monkeypatch):
    monkeypatch.setenv("MATRIX_NUMERICAL_BACKEND", backend)
    cycle_basis._CYCLE_BASIS_CACHE.clear()
    return elementary_cycle_basis(
        graph,
        allowed_atoms=set(range(graph.natoms)),
    )


def _require_native() -> None:
    if not native_topology_build_info()["available"]:
        pytest.skip("optional MATRIX chemistry extension was not built")


def test_compiled_cycle_basis_matches_exact_python_choice(monkeypatch):
    _require_native()
    for graph in _cases():
        reference, reference_diagnostics = _evaluate(graph, "python", monkeypatch)
        accelerated, accelerated_diagnostics = _evaluate(
            graph, "compiled", monkeypatch
        )
        assert accelerated == reference
        assert accelerated_diagnostics == reference_diagnostics


def test_compiled_cycle_basis_preserves_ring_limit_and_excluded_atoms(monkeypatch):
    _require_native()
    graph = _Graph(16, _cycle_edges(16))
    graph.Z[3] = 26
    allowed = set(range(graph.natoms)) - {3}
    results = []
    for backend in ("python", "compiled"):
        monkeypatch.setenv("MATRIX_NUMERICAL_BACKEND", backend)
        cycle_basis._CYCLE_BASIS_CACHE.clear()
        results.append(
            elementary_cycle_basis(
                graph,
                allowed_atoms=allowed,
                ring_max=8,
            )
        )
    assert results[0] == results[1]
    assert results[1][0] == ()
    assert results[1][1].excluded_atoms == (3,)


def test_stale_native_cycle_basis_is_recomputed_from_final_graph(monkeypatch):
    monkeypatch.setenv("MATRIX_NUMERICAL_BACKEND", "python")
    graph = _Graph(4, _cycle_edges(4))
    graph.native_cycle_basis = ((0, 1, 2),)
    graph.native_cycle_candidate_count = 1
    graph.native_cycle_rank = 1
    # Reproduce the stale-metadata failure: the bond stamp was refreshed from
    # the final graph even though the native cycle itself was not.
    graph.native_cycle_bonds = tuple(graph.bonds)
    cycle_basis._CYCLE_BASIS_CACHE.clear()

    selected, diagnostics = elementary_cycle_basis(graph, allowed_atoms=set(range(4)))

    assert selected == ((0, 1, 2, 3),)
    assert diagnostics.complete


def test_compiled_cycle_basis_releases_gil_and_is_deterministic(monkeypatch):
    _require_native()
    monkeypatch.setenv("MATRIX_NUMERICAL_BACKEND", "compiled")
    graphs = (_grid(9, 10), _grid(10, 11), _grid(11, 12), _grid(12, 13))

    def evaluate(graph: _Graph):
        cycle_basis._CYCLE_BASIS_CACHE.clear()
        return elementary_cycle_basis(
            graph,
            allowed_atoms=set(range(graph.natoms)),
        )

    serial = [evaluate(graph) for graph in graphs]
    cycle_basis._CYCLE_BASIS_CACHE.clear()
    with ThreadPoolExecutor(max_workers=4) as executor:
        parallel = list(executor.map(evaluate, graphs))
    assert parallel == serial


def test_compiled_continuous_graph_matches_python_reference(monkeypatch):
    _require_native()
    rng = np.random.default_rng(20260727)
    coordinates = rng.uniform(-8.0, 8.0, size=(64, 3))
    numbers = rng.choice(np.asarray((6, 7, 8, 16)), size=64)

    monkeypatch.setenv("MATRIX_NUMERICAL_BACKEND", "python")
    reference = ContinuousGraph(coordinates, numbers)
    reference_discrete = DiscreteGraph(reference)
    monkeypatch.setenv("MATRIX_NUMERICAL_BACKEND", "compiled")
    accelerated = ContinuousGraph(coordinates, numbers)
    accelerated_discrete = DiscreteGraph(accelerated)

    np.testing.assert_array_equal(accelerated._pair_left, reference._pair_left)
    np.testing.assert_array_equal(accelerated._pair_right, reference._pair_right)
    np.testing.assert_allclose(
        accelerated._pair_distance,
        reference._pair_distance,
        atol=2.0e-15,
        rtol=2.0e-15,
    )
    np.testing.assert_allclose(
        accelerated.coordination_numbers,
        reference.coordination_numbers,
        atol=3.0e-15,
        rtol=3.0e-15,
    )
    np.testing.assert_allclose(
        accelerated._effective_radii,
        reference._effective_radii,
        atol=3.0e-15,
        rtol=3.0e-15,
    )
    np.testing.assert_array_equal(
        accelerated.discrete_candidate_left,
        reference.discrete_candidate_left,
    )
    np.testing.assert_array_equal(
        accelerated.discrete_candidate_right,
        reference.discrete_candidate_right,
    )
    np.testing.assert_allclose(
        accelerated.discrete_candidate_connectivity,
        reference.discrete_candidate_connectivity,
        atol=5.0e-14,
        rtol=5.0e-14,
    )
    assert accelerated_discrete.bonds == reference_discrete.bonds


def test_weak_acyclic_link_is_a_transition_contact_not_a_primary_bond():
    graph = ContinuousGraph(
        np.asarray(((0.0, 0.0, 0.0), (1.75, 0.0, 0.0))),
        np.asarray((6, 6)),
    )

    discrete = DiscreteGraph(graph, transitional_contact_policy="pauling-only")

    assert discrete.bonds == []
    assert discrete.transitional_contacts == ((0, 1),)


def test_near_covalent_pair_is_frozen_for_explicit_transition_state_use():
    graph = ContinuousGraph(
        np.asarray(((0.0, 0.0, 0.0), (1.85, 0.0, 0.0))),
        np.asarray((6, 6)),
    )

    discrete = DiscreteGraph(graph)

    assert discrete.bonds == []
    assert discrete.transitional_contacts == ()
    assert discrete.near_covalent_contacts == ((0, 1),)


def test_near_covalent_pool_does_not_duplicate_one_three_valence_pairs():
    graph = ContinuousGraph(
        np.asarray(
            (
                (-0.925, 0.0, 0.0),
                (0.0, 0.0, 0.0),
                (0.925, 0.0, 0.0),
            )
        ),
        np.asarray((1, 6, 1)),
    )

    discrete = DiscreteGraph(graph)

    assert discrete.bonds == [(0, 1), (1, 2)]
    assert discrete.near_covalent_contacts == ()


def test_weak_ring_edges_and_structural_center_links_remain_primary():
    triangle = ContinuousGraph(
        np.asarray(
            (
                (0.0, 0.0, 0.0),
                (1.75, 0.0, 0.0),
                (0.875, 1.515544, 0.0),
            )
        ),
        np.asarray((6, 6, 6)),
    )
    structural = ContinuousGraph(
        np.asarray(((0.0, 0.0, 0.0), (2.40, 0.0, 0.0))),
        np.asarray((12, 8)),
    )

    ring_graph = DiscreteGraph(triangle)
    structural_graph = DiscreteGraph(structural)

    assert ring_graph.bonds == [(0, 1), (0, 2), (1, 2)]
    assert ring_graph.transitional_contacts == ()
    assert structural_graph.bonds == [(0, 1)]
    assert structural_graph.transitional_contacts == ()


def test_gpu_pair_screening_hook_keeps_float64_certified_pairs(monkeypatch):
    from matrix_chem.topology import continuous_graph

    count = 300
    coordinates = np.column_stack(
        (np.arange(count, dtype=float) * 1.4, np.zeros(count), np.zeros(count))
    )
    left = np.arange(count - 1, dtype=np.intp)
    right = left + 1
    distances = np.full(count - 1, 1.4)

    def screened(_coordinates, *, cutoff):
        assert cutoff > 1.4
        return GPUCandidatePairs(
            left,
            right,
            distances,
            backend="test",
            device="gpu",
            screening_precision="float32",
        )

    monkeypatch.setattr(continuous_graph, "gpu_screen_candidate_pairs", screened)
    graph = continuous_graph.ContinuousGraph(
        coordinates,
        np.full(count, 6, dtype=int),
    )
    assert graph.pair_screening_backend == "test-gpu-float32-screen/float64-certified"
    np.testing.assert_array_equal(graph._pair_left, left)
    np.testing.assert_array_equal(graph._pair_right, right)
