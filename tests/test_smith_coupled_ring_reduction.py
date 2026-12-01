from __future__ import annotations

from types import SimpleNamespace
from itertools import combinations

import numpy as np

from matrix_chem import PrimaryTopology
from matrix_smith import (
    GICPrimitive,
    SMITH_COUPLED_RING_REDUCTION_SCHEMA,
    build_coupled_ring_reduction_plan,
)
from matrix_smith.symmetrization import (
    _coordinated_angular_candidate_order,
    _normalized_b_row_or_none,
)


def _topology(*, natoms, bonds, rings, permutations=()):
    return PrimaryTopology(
        natoms=natoms,
        atomic_numbers=(6,) * natoms,
        bonds=tuple(bonds),
        rings=tuple(rings),
        fragments=(),
        topology_hash="test",
        cycle_rank=len(rings),
        symmetry_permutations=tuple(permutations),
    )


def _soop(identifier, center, moving, ring_ids=()):
    return SimpleNamespace(
        identifier=identifier,
        center_atom=center,
        moving_atom=moving,
        endocyclic_ring_ids=tuple(ring_ids),
    )


def test_smith_keeps_disconnected_rings_in_distinct_symmetry_related_domains():
    first = (1, 2, 3)
    second = (4, 5, 6)
    identity = tuple(range(1, 9))
    exchange = (4, 5, 6, 1, 2, 3, 8, 7)
    topology = _topology(
        natoms=8,
        bonds=(
            (1, 2), (2, 3), (3, 1), (1, 7),
            (4, 5), (5, 6), (6, 4), (4, 8),
        ),
        rings=(first, second),
        permutations=(identity, exchange),
    )
    plan = build_coupled_ring_reduction_plan(
        topology,
        (
            _soop("ENDO_1", 1, 2, (1,)),
            _soop("ENDO_2", 4, 5, (2,)),
            _soop("EXO_1", 1, 7),
            _soop("EXO_2", 4, 8),
            _soop("ACYCLIC", 7, 1),
        ),
    )

    assert plan.schema == SMITH_COUPLED_RING_REDUCTION_SCHEMA
    assert plan.atom_index_base == 1
    assert len(plan.domains) == 2
    assert plan.domains[0].symmetry_orbit_id == plan.domains[1].symmetry_orbit_id
    assert plan.domains[0].core_atoms == first
    assert plan.domains[0].attachment_atoms == (7,)
    assert plan.domains[0].endocyclic_soop_ids == ("ENDO_1",)
    assert plan.domains[0].attached_exocyclic_soop_ids == ("EXO_1",)
    assert plan.acyclic_soop_ids == ("ACYCLIC",)


def test_smith_joins_spiro_rings_and_assigns_tetracoordinate_rank_five():
    topology = _topology(
        natoms=5,
        bonds=((1, 2), (2, 3), (3, 1), (1, 4), (4, 5), (5, 1)),
        rings=((1, 2, 3), (1, 4, 5)),
        permutations=(tuple(range(1, 6)),),
    )
    plan = build_coupled_ring_reduction_plan(topology)

    assert len(plan.domains) == 1
    domain = plan.domains[0]
    assert domain.ring_ids == (1, 2)
    center = next(item for item in domain.centers if item.atom == 1)
    assert center.coordination == 4
    assert center.angular_rank == 5
    assert center.ring_neighbors == (2, 3, 4, 5)
    assert center.substituent_neighbors == ()


def test_non_symmetry_related_disconnected_rings_have_distinct_reduction_orbits():
    topology = _topology(
        natoms=6,
        bonds=((1, 2), (2, 3), (3, 1), (4, 5), (5, 6), (6, 4)),
        rings=((1, 2, 3), (4, 5, 6)),
        permutations=(tuple(range(1, 7)),),
    )
    plan = build_coupled_ring_reduction_plan(
        topology,
        (_soop("LEFT", 1, 2, (1,)), _soop("RIGHT", 4, 5, (2,))),
    )

    assert len(plan.domains) == 2
    assert plan.domains[0].symmetry_orbit_id != plan.domains[1].symmetry_orbit_id
    assert plan.domains[0].endocyclic_soop_ids == ("LEFT",)
    assert plan.domains[1].endocyclic_soop_ids == ("RIGHT",)


def test_smith_rejects_a_symmetry_operation_that_breaks_ring_components():
    topology = _topology(
        natoms=6,
        bonds=((1, 2), (2, 3), (3, 1), (4, 5), (5, 6), (6, 4)),
        rings=((1, 2, 3), (4, 5, 6)),
        permutations=(tuple(range(1, 7)), (1, 2, 4, 3, 5, 6)),
    )

    try:
        build_coupled_ring_reduction_plan(topology)
    except ValueError as exc:
        assert "does not preserve cyclic components" in str(exc)
    else:
        raise AssertionError("invalid component-breaking symmetry was accepted")


def _angle(identifier, left, right):
    return GICPrimitive(identifier, identifier, "BEND", "A", (left, 1, right))


def _oop(identifier, moving, first, second):
    return GICPrimitive(
        identifier,
        identifier,
        "OUT_OF_PLANE",
        "U",
        (1, moving, first, second),
    )


def test_planar_tricoordinate_selection_uses_two_angles_and_out_of_plane():
    root_three = np.sqrt(3.0)
    coordinates = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [-0.5, 0.5 * root_three, 0.0],
            [-0.5, -0.5 * root_three, 0.0],
        ]
    )
    candidates = (
        _angle("A23", 2, 3),
        _angle("A24", 2, 4),
        _angle("A34", 3, 4),
        _oop("U234", 2, 3, 4),
    )
    ordered = _coordinated_angular_candidate_order(
        candidates,
        coords=coordinates,
        rank_tolerance=1.0e-10,
    )

    selected = ordered[:3]
    assert sum(primitive.function == "A" for primitive in selected) == 2
    assert sum(primitive.function == "U" for primitive in selected) == 1
    rows = np.vstack(
        [_normalized_b_row_or_none(item, coordinates, rank_tolerance=1.0e-10)
         for item in selected]
    )
    assert np.linalg.matrix_rank(rows, tol=1.0e-10) == 3


def test_tetracoordinate_selection_has_exact_local_angular_rank_five():
    coordinates = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [-1.0, -1.0, 1.0],
            [-1.0, 1.0, -1.0],
            [1.0, -1.0, -1.0],
        ]
    )
    neighbors = (2, 3, 4, 5)
    angles = tuple(
        _angle(f"A{left}{right}", left, right)
        for position, left in enumerate(neighbors)
        for right in neighbors[position + 1 :]
    )
    out_of_plane = tuple(
        _oop(
            f"U{moving}",
            moving,
            *tuple(atom for atom in neighbors if atom != moving)[:2],
        )
        for moving in neighbors
    )
    ordered = _coordinated_angular_candidate_order(
        (*angles, *out_of_plane),
        coords=coordinates,
        rank_tolerance=1.0e-10,
    )

    selected = ordered[:5]
    rows = np.vstack(
        [_normalized_b_row_or_none(item, coordinates, rank_tolerance=1.0e-10)
         for item in selected]
    )
    assert len({primitive.identifier for primitive in selected}) == 5
    assert np.linalg.matrix_rank(rows, tol=1.0e-10) == 5


def test_square_planar_center_uses_joint_angle_soop_rank_five():
    coordinates = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ]
    )
    neighbors = (2, 3, 4, 5)
    angles = tuple(
        _angle(f"A{left}{right}", left, right)
        for left, right in combinations(neighbors, 2)
    )
    out_of_plane = tuple(
        _oop(f"U{moving}{first}{second}", moving, first, second)
        for moving in neighbors
        for first, second in combinations(
            tuple(atom for atom in neighbors if atom != moving), 2
        )
    )
    ordered = _coordinated_angular_candidate_order(
        (*angles, *out_of_plane),
        coords=coordinates,
        rank_tolerance=1.0e-10,
    )

    selected = ordered[:5]
    rows = np.vstack(
        [_normalized_b_row_or_none(item, coordinates, rank_tolerance=1.0e-10)
         for item in selected]
    )
    assert sum(primitive.function == "U" for primitive in selected) >= 1
    assert np.linalg.matrix_rank(rows, tol=1.0e-10) == 5
