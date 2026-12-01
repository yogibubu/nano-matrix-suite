"""Parity of incremental contact cycles and local typing/ring indexes."""
import numpy as np
import pytest

from matrix_chem import FragmentMembership
from matrix_chem.primitive_coordinates import Primitive
from matrix_oracle.contact_graph import _IncrementalContactGraph, _multigraph_cycle_rank
from matrix_oracle.sonic_contract_builder import _ring_edge_index, _ring_membership_index, _primary_coordinate_domain
from matrix_smith.sonic_force_constant_atlas import (
    SonicAtomDescriptor, SonicBondDescriptor, _environment_indexes,
    _indexed_coordinate_environment,
)


def test_incremental_cycles_match_full_multigraph_for_every_orbit():
    fragments = tuple(FragmentMembership(str(i), (i+1,)) for i in range(30))
    graph = _IncrementalContactGraph(fragments)
    rng = np.random.default_rng(13)
    accepted = []
    rank = 0
    for _ in range(80):
        # Include loops and parallel edges; never discard equivalent contacts.
        orbit = [(str(a), str(b)) for a, b in rng.integers(0, 30, size=(4, 2))]
        before = _multigraph_cycle_rank(fragments, accepted)
        delta = sum(graph.add_edge(a, b) for a, b in orbit)
        accepted.extend(orbit)
        rank += delta
        assert rank == _multigraph_cycle_rank(fragments, accepted)
        assert delta == rank - before
    with pytest.raises(ValueError, match="unknown"):
        graph.add_edge("missing", "0")


def test_local_typing_preserves_atom_order_and_continuous_bonds():
    atoms = tuple(SonicAtomDescriptor(i, 6, 4., .01*i) for i in range(1, 51))
    bonds = {(i, i+1): .9+i/100 for i in range(1, 50)}
    bonds[(4, 2)] = 1.7  # Preserve orientation even for a noncanonical input.
    indexes = _environment_indexes(atoms, bonds)
    for support in ((4, 2, 3, 4), (1, 50), (12, 13, 14, 15)):
        result = _indexed_coordinate_environment(support, *indexes,
                                                 coordinate_atom_indices=(support[0],))
        wanted = tuple(dict.fromkeys(support))
        assert result.atoms == tuple(atoms[i-1] for i in wanted)
        assert result.bonds == tuple(SonicBondDescriptor(a, b, k)
            for (a, b), k in sorted(bonds.items()) if a in wanted and b in wanted)
        assert result.coordinate_atom_indices == (support[0],)
    with pytest.raises(ValueError, match="untyped"):
        _indexed_coordinate_environment((999,), *indexes)


def test_ring_index_matches_scan_for_unique_shared_and_absent_memberships():
    rings = ((0, 1, 2, 3), (1, 2, 3, 4), (5, 6, 7))
    index = _ring_membership_index(rings)
    for kind in ("angle", "linear_bend"):
        for atoms in ((0, 1, 2), (1, 2, 3), (5, 6, 7), (8, 9, 10)):
            owners = [i for i, r in enumerate(rings, 1) if set(atoms).issubset(r)]
            expected = (f"PRIMARY_TOPOLOGY::RING:{owners[0]}::BEND" if len(owners) == 1
                        else f"PRIMARY_TOPOLOGY::CENTER:{atoms[1]+1}::BEND")
            assert _primary_coordinate_domain(Primitive(kind, atoms), rings,
                                               ring_index=index) == expected


def test_indexes_do_not_iterate_over_global_data_per_coordinate():
    class LookupOnly(dict):
        def __iter__(self):
            raise AssertionError("global scan")
        def items(self):
            raise AssertionError("global scan")
    atoms = tuple(SonicAtomDescriptor(i, 6, 4., 0.) for i in range(1, 1001))
    by_atom, by_left = _environment_indexes(atoms, {(i, i+1): 1. for i in range(1, 1000)})
    result = _indexed_coordinate_environment((2, 3), LookupOnly(by_atom), LookupOnly(by_left))
    assert len(result.bonds) == 1
    ring_index = LookupOnly(_ring_membership_index(((0, 1, 2), (3, 4, 5))))
    assert "RING:1" in _primary_coordinate_domain(Primitive("angle", (0, 1, 2)), (),
                                                 ring_index=ring_index)


def test_cyclic_primitive_domains_follow_bonds_not_atom_membership():
    rings = ((0, 1, 2, 3), (4, 5, 6))
    memberships = _ring_membership_index(rings)
    edges = _ring_edge_index(rings)
    def domain(kind, atoms):
        return _primary_coordinate_domain(
            Primitive(kind, atoms), rings,
            ring_index=memberships, ring_edges=edges,
        )
    assert domain("dihedral", (0, 1, 2, 3)).endswith("ENDO_TORSION")
    assert domain("dihedral", (1, 0, 7, 8)).endswith("EXO_TORSION")
    assert domain("dihedral", (7, 8, 9, 10)).endswith("TORSION")
    assert domain("out_of_plane", (0, 3, 7, 1)).endswith("ENDO_OUT_OF_PLANE")
    assert domain("out_of_plane", (0, 1, 3, 7)).endswith("EXO_OUT_OF_PLANE")
    # Ring-to-ring attachments do not become endocyclic just because both
    # endpoints occur somewhere in the ring index.
    assert domain("out_of_plane", (0, 1, 3, 4)).endswith("EXO_OUT_OF_PLANE")


def test_sh_batch_builds_indexes_once_and_refreshes_next_batch(monkeypatch):
    from types import SimpleNamespace
    import matrix_core
    import matrix_smith.sonic_force_constant_atlas as atlas
    import matrix_smith.topology_io as topology
    from matrix_smith.models import GICPrimitive
    atoms = tuple(SonicAtomDescriptor(i, 6, 4., 0.) for i in range(1, 11))
    orders = {(i, i+1): 1. for i in range(1, 10)}
    definition = SimpleNamespace(primitives=tuple(
        GICPrimitive(str(i), str(i), "STRETCH", "R", (i, i+1)) for i in range(1, 10)))
    monkeypatch.setattr(atlas, "sonic_atom_descriptors_from_xyzin", lambda *a: atoms)
    monkeypatch.setattr(matrix_core, "read_sectioned_lines", lambda *a: ())
    monkeypatch.setattr(topology, "topology_bond_orders_from_lines", lambda *a, **k: orders)
    build = atlas._environment_indexes
    calls = []
    def counted(*args):
        calls.append(1)
        return build(*args)
    monkeypatch.setattr(atlas, "_environment_indexes", counted)
    for order in (1., 1.6):
        orders[(1, 2)] = order
        result = atlas.sonic_primitive_environments_from_xyzin("unused", ("C",)*10, definition)
        assert result[0].bonds == (SonicBondDescriptor(1, 2, order),)
    assert len(calls) == 2
