from __future__ import annotations

from itertools import combinations_with_replacement

import numpy as np
import pytest

from matrix_chem.topology.elements import atomic_symbol
from matrix_chem.topology.periodic_properties import periodic_atomic_properties
from matrix_smith.runtime.gicforge_python import (
    _coordinate_b_rank,
    build_gicforge_python_model,
)


@pytest.mark.parametrize(
    ("left_number", "right_number"),
    tuple(combinations_with_replacement((8, 16, 34), 2)),
)
def test_complete_sonic_chart_for_every_common_chalcogen_linkage(
    left_number: int,
    right_number: int,
) -> None:
    hydrogen_radius = periodic_atomic_properties(1).covalent_radius_angstrom
    left_radius = periodic_atomic_properties(left_number).covalent_radius_angstrom
    right_radius = periodic_atomic_properties(right_number).covalent_radius_angstrom
    linkage = 0.98 * (left_radius + right_radius)
    left_hydrogen = hydrogen_radius + left_radius
    right_hydrogen = hydrogen_radius + right_radius
    coordinates = np.asarray(
        (
            (-0.5 * linkage - 0.7 * left_hydrogen, 0.7 * left_hydrogen, 0.0),
            (-0.5 * linkage, 0.0, 0.0),
            (0.5 * linkage, 0.0, 0.0),
            (0.5 * linkage + 0.7 * right_hydrogen, 0.7 * right_hydrogen, 0.0),
        )
    )
    atoms = (
        "H",
        atomic_symbol(left_number),
        atomic_symbol(right_number),
        "H",
    )
    model = build_gicforge_python_model(
        atoms,
        coordinates,
        local_salc=True,
        xy3_torsions=True,
        xy2_torsions=True,
        separate_exocyclic_torsions=True,
    )
    linkage_pairs = {
        tuple(sorted(primitive.atoms))
        for coordinate in model.primitive_candidates
        for _coefficient, primitive in coordinate.terms
        if primitive.kind == "bond"
    }

    assert (1, 2) in linkage_pairs
    assert len(model.coordinates) == model.target_rank
    assert _coordinate_b_rank(model.coordinates, coordinates) == model.target_rank
