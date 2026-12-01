"""Frozen-plan reuse must never freeze geometry, gauges, or topology changes."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from matrix_smith.contracts import GICForgeContractError
from matrix_smith.evaluation import compiled_gic_primitive_csr, _compiled_gic_topology_plan
from matrix_smith.models import GICPrimitive


def test_native_plan_reuses_topology_not_geometry():
    _compiled_gic_topology_plan.cache_clear()
    primitives = (GICPrimitive("P1", "P1", "STRETCH", "R", (1, 2)),)
    xyz = np.array([[0., 0., 0.], [1., 0., 0.], [0., 2., 0.]])
    first = compiled_gic_primitive_csr(primitives, xyz)
    xyz[1] = [0., 1.5, 0.]
    second = compiled_gic_primitive_csr(primitives, xyz)
    assert _compiled_gic_topology_plan.cache_info().hits == 1
    np.testing.assert_allclose(first[0], [1.])
    np.testing.assert_allclose(second[0], [1.5])
    assert not np.array_equal(first[2], second[2])  # derivative changes axis
    changed = (replace(primitives[0], atoms=(1, 3)),)
    np.testing.assert_allclose(compiled_gic_primitive_csr(changed, xyz)[0], [2.])
    assert _compiled_gic_topology_plan.cache_info().misses == 2
    assert all(not a.flags.writeable for a in _compiled_gic_topology_plan(primitives, ()))


def test_native_plan_invalidates_implicit_rotation_gauge():
    _compiled_gic_topology_plan.cache_clear()
    p = GICPrimitive("P1", "P1", "FRAG_ORIENTATION", "FROT", (1, 2, 3),
                     ref_atoms=(4, 5, 6), mode=1)
    xyz = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
                    [4., 0., 0.], [5., 0., 0.], [4., 1., 0.]])
    for dz in (0., .1):
        ref = xyz.copy()
        ref[2, 2] += dz
        warm = compiled_gic_primitive_csr((p,), xyz, reference_coords=ref)
        cold_plan = _compiled_gic_topology_plan.__wrapped__((p,), tuple(map(tuple, ref)))
        from matrix_chem import compiled_smith_primitive_plan_csr
        cold = compiled_smith_primitive_plan_csr(xyz, ref, *cold_plan)
        for a, b in zip(warm, cold, strict=True):
            np.testing.assert_array_equal(a, b)
    assert _compiled_gic_topology_plan.cache_info().misses == 2


def test_native_plan_invalidates_ring_coefficients():
    xyz = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., .2], [0., 1., 0.]])
    p = GICPrimitive("P1", "P1", "RING", "RPCB", (1, 2, 3, 4), refs=("1.0:1-2-3",))
    first = compiled_gic_primitive_csr((p,), xyz)
    second = compiled_gic_primitive_csr((replace(p, refs=("2.0:1-2-3",)),), xyz)
    np.testing.assert_allclose(second[0], 2 * first[0])
    np.testing.assert_allclose(second[1], 2 * first[1])


def test_native_plan_still_checks_geometry_on_cache_hit():
    p = (GICPrimitive("P1", "P1", "STRETCH", "R", (1, 2)),)
    compiled_gic_primitive_csr(p, np.array([[0., 0., 0.], [1., 0., 0.]]))
    with pytest.raises(GICForgeContractError, match="finite"):
        compiled_gic_primitive_csr(p, np.full((2, 3), np.nan))
    with pytest.raises(GICForgeContractError, match="shape"):
        compiled_gic_primitive_csr(p, np.zeros((2, 2)))


@pytest.mark.parametrize("shift", [0., .1])
def test_oracle_contact_lookup_reuse_preserves_every_primitive(shift):
    from matrix_oracle.special_primitives import contact_chart_primitives, _contact_topology
    fragments = (SimpleNamespace(atoms=(1, 2, 3)), SimpleNamespace(atoms=(4, 5, 6)))
    bonds = ((1, 2), (1, 3), (4, 5), (4, 6))
    xyz = np.array([[0., 0., 0.], [.9, 0., 0.], [-.3, .8, 0.],
                    [3., 0., 0.], [3.9, 0., 0.], [2.7, .8, shift]])
    contact = SimpleNamespace(endpoint_a=SimpleNamespace(kind="ATOM", identifier="2"),
                              endpoint_b=SimpleNamespace(kind="ATOM", identifier="4"))
    expected = tuple(contact_chart_primitives(contact, fragments, bonds, xyz))
    assert expected
    actual = tuple(contact_chart_primitives(contact, fragments, bonds, xyz,
                                           _topology=_contact_topology(fragments, bonds)))
    assert actual == expected


@pytest.mark.parametrize("defect", ["undefined", "duplicate"])
def test_handoff_rejects_invalid_primitive_references(defect):
    from matrix_smith.primitive_handoff import bind_oracle_measurements
    from matrix_smith.models import FrozenGIC, GICDefinition
    p = GICPrimitive("P1", "P1", "STRETCH", "R", (1, 2))
    gic = FrozenGIC("G1", "G1", "STRETCH", "A", "missing" if defect == "undefined" else "P1", "NONE")
    definition = GICDefinition("test", "C1", False, 1, 1, 1,
                               ((0., 0., 0.), (1., 0., 0.)),
                               (p,) if defect == "undefined" else (p, p), (gic,))
    with pytest.raises(GICForgeContractError, match="undefined|unique"):
        bind_oracle_measurements(definition, SimpleNamespace(candidates=(p,)))


@pytest.mark.parametrize("size", [20, 2000])
def test_contact_frame_has_bounded_topology_work(size):
    from matrix_chem.contact_primitives import _local_contact_frame_atoms
    class Adjacency(dict):
        visits = 0
        def __getitem__(self, key):
            self.visits += 1
            return super().__getitem__(key)
    graph = Adjacency({i: {j for j in (i-1, i+1) if 1 <= j <= size}
                       for i in range(1, size+1)})
    xyz = np.zeros((size, 3))
    xyz[:, 0] = np.arange(size)
    xyz[2, 1] = 1.
    # A remote atom would win the old global transverse-distance search.
    xyz[-1, 1] = 1.e6
    anchors = _local_contact_frame_atoms(frozenset(range(1, size+1)),
                                        endpoint=1, adjacency=graph, coords=xyz)
    assert anchors == (1, 2, 3)
    assert graph.visits == 3


def test_contact_linear_gauges_never_search_remote_atoms(monkeypatch):
    import matrix_chem.primitive_coordinates as kernels
    from matrix_oracle.special_primitives import contact_chart_primitives
    original = kernels.linear_bend_reference_atom
    examined = []
    def local_only(atoms, coords, **kwargs):
        candidates = kwargs.get("candidate_indices")
        assert candidates is not None
        assert len(candidates) <= 6
        examined.append(tuple(candidates))
        return original(atoms, coords, **kwargs)
    monkeypatch.setattr(kernels, "linear_bend_reference_atom", local_only)
    fragments = (SimpleNamespace(atoms=(1, 2, 3)), SimpleNamespace(atoms=(4, 5, 6)))
    bonds = ((1, 2), (1, 3), (4, 5), (4, 6))
    xyz = np.array([[0., 0., 0.], [.9, 0., 0.], [-.3, .8, 0.],
                    [3., 0., 0.], [3.9, 0., 0.], [2.7, .8, 0.]])
    contact = SimpleNamespace(endpoint_a=SimpleNamespace(kind="ATOM", identifier="2"),
                              endpoint_b=SimpleNamespace(kind="ATOM", identifier="4"))
    first = tuple(contact_chart_primitives(contact, fragments, bonds, xyz))
    enlarged = np.vstack((xyz, np.array([[0., 1.e5, 0.]])))
    second = tuple(contact_chart_primitives(contact, fragments, bonds, enlarged))
    assert examined
    assert first == second
