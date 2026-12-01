"""SOOP atomic support, analytic derivatives, topology and transport contracts."""

from dataclasses import asdict, replace
from types import SimpleNamespace
import json
from pathlib import Path

import numpy as np
import pytest

from matrix_oracle import build_selective_out_of_plane_primitives
from matrix_chem.soop_contract import soop_from_dict, validate_soop_primitives
from matrix_smith import build_selective_out_of_plane_plan, bind_selective_out_of_plane_chart
from matrix_smith import build_ring_soop_displacements


@pytest.mark.parametrize("puckered", [False, True])
def test_ring_soop_basis_uses_only_endocyclic_selective_primitives(puckered):
    t, xyz = substituted_ring(puckered)
    c = contract(t, xyz)
    rings = build_ring_soop_displacements(c, xyz)
    assert rings.displacements.shape == (36, 3)
    np.testing.assert_array_equal(rings.displacements[18:], 0.)
    records = {p.identifier:p for p in c.selective_out_of_plane_primitives}
    primitive_matrix = np.column_stack([records[key].displacement(12).ravel()
                                       for key in rings.primitive_ids])
    np.testing.assert_allclose(primitive_matrix @ rings.coefficients, rings.displacements)
    assert all(records[key].endocyclic for key in rings.primitive_ids)
    plan = build_selective_out_of_plane_plan(c, ring_representation="soop")
    chart = bind_selective_out_of_plane_chart(plan, xyz,
        ring_directions=rings.displacements, ring_names=rings.names)
    assert chart.directions.shape == (36,9)
    np.testing.assert_allclose(chart.b_matrix @ chart.directions, np.eye(9), atol=1e-12)
    np.testing.assert_array_equal(chart.b_derivative(), 0.)


def test_benzene_ring_soops_are_combined_by_center_before_ring_harmonics():
    topology_contract, xyz = substituted_ring(False)
    oracle_contract = contract(topology_contract, xyz)
    rings = build_ring_soop_displacements(oracle_contract, xyz)
    records = {
        primitive.identifier: primitive
        for primitive in oracle_contract.selective_out_of_plane_primitives
    }
    ordered = [records[identifier] for identifier in rings.primitive_ids]
    ring_normal = np.array((0.0, 0.0, 1.0))
    for center in topology_contract.rings[0]:
        indices = [
            index
            for index, primitive in enumerate(ordered)
            if primitive.center_atom == center
            and 1 in primitive.endocyclic_ring_ids
        ]
        assert len(indices) == 2
        for column in range(rings.coefficients.shape[1]):
            oriented = [
                rings.coefficients[index, column]
                * float(np.dot(ordered[index].normal, ring_normal))
                for index in indices
            ]
            np.testing.assert_allclose(oriented[0], oriented[1], atol=1.0e-14)


def test_three_membered_ring_keeps_endocyclic_soops_for_mixed_completion():
    """Zero puckering harmonics must not erase local ring SOOP sources."""
    xyz = np.array([
        [0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [0.7, 1.2, 0.0],
        [-0.5, -0.5, 0.8], [1.9, -0.5, -0.8], [0.7, 1.8, 0.7],
    ])
    t = topology(6, ((1, 2), (2, 3), (3, 1), (1, 4), (2, 5), (3, 6)),
                 rings=((1, 2, 3),))
    c = contract(t, xyz)
    puckering = build_ring_soop_displacements(c, xyz, target_rank=0)
    assert puckering.displacements.shape == (18, 0)
    complete = build_ring_soop_displacements(
        c, xyz, target_rank=0, complete_pool=True
    )
    assert complete.displacements.shape[1] == 6
    assert np.linalg.matrix_rank(complete.displacements) >= 3
    assert all(
        primitive.endocyclic
        for primitive in c.selective_out_of_plane_primitives
        if primitive.identifier in complete.primitive_ids
    )


def test_nonterminal_nonring_atom_is_not_in_terminal_umbrella():
    t, xyz = trigonal()
    xyz = np.vstack((xyz, xyz[1]+[.2,.4,.7]))
    t = topology(5, t.bonds+((2,5),))
    plan = build_selective_out_of_plane_plan(contract(t,xyz), ring_representation="soop")
    assert set(plan.combinations[0].moving_atoms) == {3,4}


def test_oracle_serialized_soops_are_consumed_by_smith(tmp_path):
    from matrix_chem import (
        preprocess_to_enriched_xyz, write_validation_section,
        read_oracle_sonic_contract,
    )
    from matrix_fragments import write_fragment_build_section
    from matrix_oracle import write_oracle_sonic_contract_from_xyzin
    from matrix_smith import selective_out_of_plane_from_xyzin

    source = Path(__file__).parent / "fixtures/golden_corpus/formic_acid_water.xyz"
    target = tmp_path / "formic_acid_water.xyzin"
    preprocess_to_enriched_xyz(source, target)
    write_fragment_build_section(target)
    write_validation_section(target)
    written = write_oracle_sonic_contract_from_xyzin(target)
    restored = read_oracle_sonic_contract(target)
    assert restored.selective_out_of_plane_primitives
    assert restored.selective_out_of_plane_primitives == written.selective_out_of_plane_primitives
    plan, chart = selective_out_of_plane_from_xyzin(target, ring_representation="flap")
    assert plan.combinations
    np.testing.assert_allclose(chart.b_matrix @ chart.directions,
                               np.eye(len(chart.names)), atol=1e-12)
    np.testing.assert_array_equal(chart.b_derivative(), 0.)


def topology(n, bonds, rings=()):
    return SimpleNamespace(natoms=n, bonds=tuple(bonds), rings=tuple(rings))


def contract(t, xyz):
    return SimpleNamespace(primary_topology=t,
                           selective_out_of_plane_primitives=build_selective_out_of_plane_primitives(t, xyz))


def trigonal(height=0.):
    xyz = np.array([[0., 0., height], [1., 0., 0.], [-.5, np.sqrt(3)/2, 0.],
                    [-.5, -np.sqrt(3)/2, 0.]])
    return topology(4, ((1, 2), (1, 3), (1, 4))), xyz


def substituted_ring(puckered=False):
    theta = np.arange(6) * np.pi / 3
    ring = np.c_[np.cos(theta), np.sin(theta), np.zeros(6)]
    if puckered:
        ring[:, 2] = .25 * (-1.)**np.arange(6)
    xyz = np.vstack((ring, ring + np.c_[np.cos(theta), np.sin(theta), np.zeros(6)]))
    bonds = tuple((i+1, (i+1) % 6+1) for i in range(6)) + tuple((i+1, i+7) for i in range(6))
    return topology(12, bonds, (tuple(range(1, 7)),)), xyz


def test_tetracoordinate_ring_center_uses_ring_soop_and_valence_angles_for_exo_space():
    t, xyz = substituted_ring()
    xyz = np.vstack((xyz, xyz[0] + [0.0, 0.0, 1.2]))
    t = topology(13, t.bonds + ((1, 13),), t.rings)
    records = build_selective_out_of_plane_primitives(t, xyz)
    center = {p.moving_atom: p for p in records if p.center_atom == 1}
    assert set(center) == {2, 6}
    assert center[2].endocyclic_ring_ids == (1,)
    assert center[6].endocyclic_ring_ids == (1,)
    plan = build_ring_soop_displacements(contract(t, xyz), xyz)
    assert plan.displacements.shape == (39, 3)
    assert np.linalg.matrix_rank(plan.displacements) == 3
    assert all(center[atom].identifier in plan.primitive_ids for atom in (2, 6))


@pytest.mark.parametrize("height", [0., .35])
def test_selective_primitives_move_only_one_atom_and_have_analytic_derivatives(height):
    t, xyz = trigonal(height)
    records = build_selective_out_of_plane_primitives(t, xyz)
    assert len(records) == 3
    eps = 1e-6
    for p in records:
        step = p.displacement(t.natoms, .05)
        assert np.flatnonzero(np.linalg.norm(step, axis=1)).tolist() == [p.moving_atom-1]
        c, a, b = (x-1 for x in p.plane_atoms)
        assert abs(step[p.moving_atom-1] @ (xyz[a]-xyz[c])) < 1e-14
        assert abs(step[p.moving_atom-1] @ (xyz[b]-xyz[c])) < 1e-14
        numerical = []
        for k in range(xyz.size):
            delta = np.zeros_like(xyz)
            delta.flat[k] = eps
            numerical.append((p.value(xyz+delta)-p.value(xyz-delta))/(2*eps))
        np.testing.assert_allclose(numerical, p.cartesian_gradient(t.natoms), atol=1e-9)
        np.testing.assert_array_equal(p.cartesian_hessian(t.natoms), 0.)
        # Changing the center/reference-plane atoms does not move the SOOP value.
        shifted = xyz.copy()
        shifted[c] += [.03, -.02, .11]
        assert p.value(shifted) == 0.


@pytest.mark.parametrize("height", [0., .35])
def test_umbrella_is_oriented_mean_and_not_three_independent_inversions(height):
    t, xyz = trigonal(height)
    plan = build_selective_out_of_plane_plan(contract(t, xyz), ring_representation="flap")
    assert len(plan.combinations) == 1
    assert plan.combinations[0].name.startswith("UMBRELLA")
    np.testing.assert_allclose(plan.combinations[0].coefficients, np.ones(3)/np.sqrt(3))
    chart = bind_selective_out_of_plane_chart(plan, xyz)
    trial = chart.geometry([.03])
    np.testing.assert_array_equal(trial[0], xyz[0])
    np.testing.assert_allclose(np.linalg.norm(trial[1:]-xyz[1:], axis=1), .03/np.sqrt(3))
    np.testing.assert_allclose(chart.values(trial), [.03])
    np.testing.assert_allclose(chart.b_matrix @ chart.directions, np.eye(1))


@pytest.mark.parametrize("puckered", [False, True])
@pytest.mark.parametrize("representation", ["flap", "charm", "local_out_of_plane"])
def test_ring_atom_soops_are_excluded_with_complete_ring_basis(puckered, representation):
    t, xyz = substituted_ring(puckered)
    c = contract(t, xyz)
    assert len(c.selective_out_of_plane_primitives) == 18
    plan = build_selective_out_of_plane_plan(c, ring_representation=representation)
    assert len(plan.excluded_endocyclic_ids) == 12
    assert len(plan.combinations) == 6
    np.testing.assert_array_equal(plan.displacements[:18], 0.)
    assert all(len(x.moving_atoms) == 1 for x in plan.combinations)
    # Illustrative ring direction: its support is disjoint from every substituent.
    ring = np.zeros((36, 1))
    ring[2:18:3, 0] = (-1.)**np.arange(6) / np.sqrt(6)
    chart = bind_selective_out_of_plane_chart(plan, xyz, ring_directions=ring, ring_names=("ring",))
    q = np.zeros(7)
    q[0] = .03
    np.testing.assert_array_equal(chart.geometry(q)[6:], xyz[6:])
    q[:] = 0.
    q[1] = .04
    np.testing.assert_array_equal(chart.geometry(q)[:6], xyz[:6])
    np.testing.assert_allclose(chart.values(chart.geometry(q)), q, atol=1e-14)
    ring[20, 0] = .1
    with pytest.raises(ValueError, match="moves SOOP substituent"):
        bind_selective_out_of_plane_chart(plan, xyz, ring_directions=ring, ring_names=("bad",))


def test_frozen_chart_hessian_is_exact_for_nonzero_gradient():
    t, xyz = substituted_ring(True)
    plan = build_selective_out_of_plane_plan(contract(t, xyz), ring_representation="charm")
    chart = bind_selective_out_of_plane_chart(plan, xyz)
    rng = np.random.default_rng(837)
    g = rng.normal(size=xyz.size)
    m = rng.normal(size=(xyz.size, xyz.size))
    h = m.T @ m
    gq, hq = chart.transform_derivatives(g, h)
    np.testing.assert_array_equal(chart.b_derivative(), 0.)
    def energy(q):
        x = (chart.geometry(q)-xyz).ravel()
        return g@x + .5*x@h@x
    eps = 2e-5
    q0 = np.zeros(len(chart.names))
    for i in range(len(q0)):
        ei = np.eye(len(q0))[i] * eps
        assert (energy(ei)-energy(-ei))/(2*eps) == pytest.approx(gq[i], abs=1e-8)
        for j in range(len(q0)):
            ej = np.eye(len(q0))[j] * eps
            fd = (energy(ei+ej)-energy(ei-ej)-energy(-ei+ej)+energy(-ei-ej))/(4*eps**2)
            assert fd == pytest.approx(hq[i, j], abs=1e-5)


def test_serialization_and_rigid_covariance_of_reference():
    t, xyz = substituted_ring(True)
    a = build_selective_out_of_plane_primitives(t, xyz)
    restored = tuple(soop_from_dict(p) for p in json.loads(json.dumps([asdict(p) for p in a])))
    assert a == restored
    rotation, _ = np.linalg.qr(np.random.default_rng(14).normal(size=(3, 3)))
    rotation *= np.linalg.det(rotation)
    b = build_selective_out_of_plane_primitives(t, xyz @ rotation + [2., 3., -4.])
    for p, q in zip(a, b):
        np.testing.assert_allclose(q.normal, np.asarray(p.normal) @ rotation, atol=1e-14)
    with pytest.raises(ValueError, match="unit reference normal"):
        validate_soop_primitives((replace(a[0], normal=(0., 0., 2.)),), t)


def test_singular_reference_is_not_silently_replaced_and_old_contract_rejected():
    t, xyz = trigonal()
    xyz[2] = [-1., 0., 0.]
    c = contract(t, xyz)
    assert any(p.status == "SINGULAR_PLANE" for p in c.selective_out_of_plane_primitives)
    with pytest.raises(ValueError, match="singular exocyclic"):
        build_selective_out_of_plane_plan(c, ring_representation="flap")
    c.selective_out_of_plane_primitives = ()
    with pytest.raises(ValueError, match="regenerate"):
        build_selective_out_of_plane_plan(c, ring_representation="flap")


def test_ring_member_across_acyclic_bond_is_not_averaged_with_external_atoms():
    t, xyz = substituted_ring()
    # Center 7 is outside the ring, but its neighbor 1 belongs to the ring.
    xyz = np.vstack((xyz, xyz[6]+[0., 1., .2], xyz[6]+[0., -1., .2]))
    t = topology(14, t.bonds+((7, 13), (7, 14)), t.rings)
    c = contract(t, xyz)
    p = next(p for p in c.selective_out_of_plane_primitives if p.center_atom == 7 and p.moving_atom == 1)
    assert not p.endocyclic_ring_ids and p.moving_atom_ring_ids == (1,)
    plan = build_selective_out_of_plane_plan(c, ring_representation="flap")
    assert p.identifier in plan.excluded_exocyclic_ring_ids
    assert p.identifier not in plan.excluded_endocyclic_ids
    group = next(g for g in plan.combinations if g.center_atom == 7)
    assert set(group.moving_atoms) == {13, 14}
