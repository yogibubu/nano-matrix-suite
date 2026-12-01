from __future__ import annotations

from matrix_oracle import (
    ORACLE_COUPLED_RING_TOPOLOGY_SCHEMA,
    ORACLE_RING_PERCEPTION_SCHEMA,
    OracleRingPerception,
    build_coupled_ring_topology,
)


class _Graph:
    def __init__(self, natoms: int, bonds: list[tuple[int, int]]):
        self.natoms = natoms
        self.bonds = bonds


def _perception(*rings: tuple[int, ...]) -> OracleRingPerception:
    atom_count = max((atom for ring in rings for atom in ring), default=-1) + 1
    return OracleRingPerception(
        schema=ORACLE_RING_PERCEPTION_SCHEMA,
        rings=tuple(rings),
        atom_to_rings=tuple(
            tuple(index for index, ring in enumerate(rings) if atom in ring)
            for atom in range(atom_count)
        ),
        bond_to_rings=(),
        diagnostics={},
    )


def _cycle_edges(ring: tuple[int, ...]) -> list[tuple[int, int]]:
    return [
        (ring[index], ring[(index + 1) % len(ring)])
        for index in range(len(ring))
    ]


def test_coupled_ring_topology_keeps_first_shell_substituents():
    ring = (0, 1, 2, 3, 4, 5)
    topology = build_coupled_ring_topology(
        _Graph(7, _cycle_edges(ring) + [(0, 6)]),
        _perception(ring),
    )

    assert topology.schema == ORACLE_COUPLED_RING_TOPOLOGY_SCHEMA
    assert topology.atom_index_base == 0
    assert len(topology.components) == 1
    component = topology.components[0]
    assert component.core_atoms == ring
    assert component.attachment_atoms == (6,)
    assert component.topology_flags == ("isolated",)
    center = component.centers[0]
    assert center.coordination == 3
    assert center.ring_neighbors == (1, 5)
    assert center.substituent_neighbors == (6,)
    assert center.roles == ("ring_center", "substituted")


def test_fused_rings_form_one_component_with_shared_edge_junctions():
    left = (0, 1, 2, 3, 4, 5)
    right = (4, 5, 6, 7, 8, 9)
    graph = _Graph(10, list(dict.fromkeys(_cycle_edges(left) + _cycle_edges(right))))
    topology = build_coupled_ring_topology(graph, _perception(left, right))

    component = topology.components[0]
    assert component.ring_indices == (0, 1)
    assert component.topology_flags == ("polycyclic", "shared_edge")
    environments = {center.atom: center for center in component.centers}
    assert "shared_edge_junction" in environments[4].roles
    assert "shared_edge_junction" in environments[5].roles


def test_spiro_rings_are_coupled_through_the_shared_atom():
    first = (0, 1, 2)
    second = (0, 3, 4)
    graph = _Graph(5, _cycle_edges(first) + _cycle_edges(second))
    topology = build_coupled_ring_topology(graph, _perception(first, second))

    assert len(topology.components) == 1
    component = topology.components[0]
    assert component.topology_flags == ("polycyclic", "spiro_overlap")
    shared = next(center for center in component.centers if center.atom == 0)
    assert shared.coordination == 4
    assert shared.ring_memberships == (0, 1)
    assert "shared_atom_junction" in shared.roles
    assert "high_connectivity_junction" in shared.roles


def test_disconnected_rings_remain_separate_coupled_components():
    first = (0, 1, 2)
    second = (3, 4, 5)
    graph = _Graph(6, _cycle_edges(first) + _cycle_edges(second))
    topology = build_coupled_ring_topology(graph, _perception(first, second))

    assert tuple(component.core_atoms for component in topology.components) == (
        first,
        second,
    )
    assert topology.diagnostics["component_count"] == 2


def test_coupled_ring_topology_rejects_atoms_outside_the_graph():
    graph = _Graph(3, _cycle_edges((0, 1, 2)))

    try:
        build_coupled_ring_topology(graph, _perception((0, 1, 3)))
    except ValueError as exc:
        assert "outside the graph" in str(exc)
    else:
        raise AssertionError("invalid ring atom was accepted")
