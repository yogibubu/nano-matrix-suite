"""Frozen iron calibration/holdout split chosen before fitting any xTB result."""

import numpy as np


def iron_calibration_panel():
    octa = np.vstack((np.eye(3), -np.eye(3)))
    tetra = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3.0)
    definitions = [
        ("feII_aqua4", "train", 2, "water", tetra, 2.10),
        ("feII_aqua6", "train", 2, "water", octa, 2.10),
        ("feII_ammine4", "train", 2, "ammonia", tetra, 2.15),
        ("feII_ammine6", "train", 2, "ammonia", octa, 2.15),
        ("feII_carbonyl4", "holdout", 2, "carbonyl", tetra, 1.90),
        ("feII_carbonyl6", "holdout", 2, "carbonyl", octa, 1.85),
        ("feIII_aqua6", "holdout", 3, "water", octa, 2.02),
        ("feIII_ammine6", "holdout", 3, "ammonia", octa, 2.08),
    ]
    cases = []
    for name, split, charge, ligand, axes, distance in definitions:
        atoms, xyz = ["Fe"], [np.zeros(3)]
        for u in axes:
            first = distance * u
            tangent = np.cross(u, [0, 0, 1] if abs(u[2]) < 0.9 else [1, 0, 0])
            tangent /= np.linalg.norm(tangent)
            other = np.cross(u, tangent)
            if ligand == "water":
                atoms += ["O", "H", "H"]
                xyz += [
                    first,
                    first + 0.9572 * (0.612 * u + 0.791 * tangent),
                    first + 0.9572 * (0.612 * u - 0.791 * tangent),
                ]
            elif ligand == "ammonia":
                atoms += ["N", "H", "H", "H"]
                xyz.append(first)
                for phase in np.arange(3) * 2 * np.pi / 3:
                    xyz.append(
                        first
                        + 1.02
                        * (
                            u / 3
                            + np.sqrt(8 / 9) * (np.cos(phase) * tangent + np.sin(phase) * other)
                        )
                    )
            else:
                atoms += ["C", "O"]
                xyz += [first, first + 1.14 * u]
        cases.append(
            dict(
                name=name,
                split=split,
                ligand=ligand,
                oxidation_state=charge,
                atoms=atoms,
                coordinates_angstrom=np.asarray(xyz).tolist(),
                charge=charge,
                multiplicities=[1, 5] if charge == 2 else [2, 6],
            )
        )
    return cases
