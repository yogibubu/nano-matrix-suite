"""Frozen, model-independent geometries for ORACLE spin qualification.

These are declared fixed-geometry controls, not optimized reference structures
or an accuracy dataset fitted against GFN2. No geometry is selected by xTB.
"""

import numpy as np


def chemical_panel():
    cases = []

    def add(name, atoms, xyz, charge, multiplicity, dft=False):
        cases.append(
            dict(
                name=name,
                atoms=list(atoms),
                coordinates_angstrom=np.asarray(xyz).tolist(),
                charge=charge,
                multiplicity=multiplicity,
                dft_reference=dft,
            )
        )

    add(
        "allyl",
        ("C", "C", "C", "H", "H", "H", "H", "H"),
        [
            [-1.2, 0.7, 0],
            [0, 0, 0],
            [1.2, 0.7, 0],
            [-2.1, 0.15, 0],
            [-1.2, 1.78, 0],
            [0, -1.08, 0],
            [2.1, 0.15, 0],
            [1.2, 1.78, 0],
        ],
        0,
        2,
    )
    angles = np.arange(6) * np.pi / 3
    ring = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(6)))
    add("benzene_cation", ("C",) * 6 + ("H",) * 6, np.vstack((1.4 * ring, 2.48 * ring)), 1, 2)
    add(
        "chloride_water",
        ("Cl", "O", "H", "H"),
        [[0, 0, 0], [3.2, 0, 0], [2.61, 0.759, 0], [2.61, -0.759, 0]],
        -1,
        1,
    )
    atoms, xyz = ["Na"], [np.zeros(3)]
    for sign in (1, -1):
        u = np.array([sign, 0, 0])
        o = 2.4 * u
        atoms += ["O", "H", "H"]
        xyz += [
            o,
            o + 0.9572 * (0.612 * u + np.array([0, 0.791, 0])),
            o + 0.9572 * (0.612 * u - np.array([0, 0.791, 0])),
        ]
    add("sodium_diaqua", atoms, xyz, 1, 1)
    atoms, xyz = ["Fe"], [np.zeros(3)]
    for u in np.vstack((np.eye(3), -np.eye(3))):
        tangent = np.cross(u, np.array([0, 0, 1]) if abs(u[2]) < 0.9 else np.array([1, 0, 0]))
        o = 2.1 * u
        atoms += ["O", "H", "H"]
        xyz += [
            o,
            o + 0.9572 * (0.612 * u + 0.791 * tangent),
            o + 0.9572 * (0.612 * u - 0.791 * tangent),
        ]
    for multiplicity in (1, 5):
        add(f"iron_hexaaqua_m{multiplicity}", atoms, xyz, 2, multiplicity, True)
        add(f"iron_ion_m{multiplicity}", ("Fe",), [[0, 0, 0]], 2, multiplicity, True)
    return cases
