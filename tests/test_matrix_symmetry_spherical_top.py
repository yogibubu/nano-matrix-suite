from __future__ import annotations

import numpy as np

from matrix_chem import MolecularGeometry, analyze_molecular_symmetry


def test_rotated_xyz_precision_methane_retains_complete_td_operation_set() -> None:
    geometry = MolecularGeometry(
        ("C", "H", "H", "H", "H"),
        np.asarray([
            [0.0, 0.0, 0.0],
            [0.88704142, 0.0, -0.62723300],
            [-0.88704142, 0.0, -0.62723300],
            [0.0, -0.88704142, 0.62723300],
            [0.0, 0.88704142, 0.62723300],
        ]),
    )
    symmetry = analyze_molecular_symmetry(
        geometry,
        distance_tolerance=1.0e-3,
        inertia_tolerance=1.0e-3,
        max_rotation_order=6,
    )
    assert symmetry.point_group == "Td"
    assert len(symmetry.operations) == 24
