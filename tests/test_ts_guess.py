from __future__ import annotations

import numpy as np
import pytest

from matrix_chem import (
    MolecularGeometry,
    build_transition_state_guess,
)
from matrix_chem.primitive_coordinates import Primitive


def _geometry(coords):
    return MolecularGeometry(atoms=("C", "C", "H", "H"), coordinates_angstrom=np.asarray(coords))


def test_qst2_path_has_exact_endpoints_and_central_guess():
    start = _geometry(((0, 0, 0), (1.3, 0, 0), (0, 1, 0), (1.3, 1, 0)))
    end = _geometry(((0, 0, 0), (1.5, 0.1, 0), (0, 1, 0), (1.5, 1.1, 0)))
    path = build_transition_state_guess(start, end, images=5)

    assert len(path.images) == 5
    np.testing.assert_allclose(
        path.images[0].geometry.coordinates_angstrom, start.coordinates_angstrom
    )
    np.testing.assert_allclose(
        path.images[-1].geometry.coordinates_angstrom, path.end.coordinates_angstrom
    )
    assert path.guess.metadata["qst2_fraction"] == pytest.approx(0.5)
    assert path.symmetry_preserved


def test_qst2_mapping_is_explicit_and_rejects_element_mismatch():
    start = _geometry(((0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)))
    end = MolecularGeometry(
        atoms=("C", "H", "C", "H"), coordinates_angstrom=start.coordinates_angstrom
    )
    with pytest.raises(ValueError, match="element identity"):
        build_transition_state_guess(start, end)


def test_qst2_union_uses_shortest_dihedral_periodic_delta():
    start = _geometry(((0, 0, 0), (1, 0, 0), (1, 1, 0), (2, 1, 0.1)))
    end = _geometry(((0, 0, 0), (1, 0, 0), (1, 1, 0), (2, 1, -0.1)))
    primitive = Primitive("dihedral", (0, 1, 2, 3))
    path = build_transition_state_guess(start, end, coordinates=(primitive,))
    assert len(path.coordinate_union) == 1
    assert abs(path.coordinate_union[0].displacement) <= np.pi


def test_coordinate_audit_removes_duplicate_definition_without_rank_selection():
    start = _geometry(((0, 0, 0), (1.3, 0, 0), (0, 1, 0), (1.3, 1, 0)))
    end = _geometry(((0, 0, 0), (1.5, 0.1, 0), (0, 1, 0), (1.5, 1.1, 0)))
    bond = Primitive("bond", (0, 1))
    path = build_transition_state_guess(
        start,
        end,
        start_coordinates=(bond, bond),
        end_coordinates=(bond,),
    )
    assert tuple(entry.label for entry in path.coordinate_union) == (bond.label,)


def test_guess_can_union_distinct_endpoint_coordinate_pools():
    start = _geometry(((0, 0, 0), (1.3, 0, 0), (0, 1, 0), (1.3, 1, 0)))
    end = _geometry(((0, 0, 0), (1.5, 0.1, 0), (0, 1, 0), (1.5, 1.1, 0)))
    path = build_transition_state_guess(
        start,
        end,
        start_coordinates=(Primitive("bond", (0, 1)),),
        end_coordinates=(Primitive("bond", (0, 1)), Primitive("bond", (0, 2))),
    )
    assert {entry.label for entry in path.coordinate_union} == {"R(1,2)", "R(1,3)"}


def test_qst2_symmetry_lowering_needs_explicit_hessian_request():
    geometry = _geometry(((0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)))
    with pytest.raises(PermissionError, match="Hessian-mode"):
        build_transition_state_guess(geometry, geometry, allow_symmetry_lowering=True)
