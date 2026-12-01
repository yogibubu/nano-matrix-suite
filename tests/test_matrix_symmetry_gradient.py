import numpy as np

from matrix_chem.symmetry import (
    MolecularSymmetry,
    SymmetryOperation,
    symmetrize_cartesian_gradient,
)


def test_cartesian_gradient_is_projected_by_complete_cs_group():
    identity = SymmetryOperation(
        "E",
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        (1, 2),
        0.0,
    )
    reflection = SymmetryOperation(
        "sigma_xy",
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0)),
        (2, 1),
        0.0,
    )
    symmetry = MolecularSymmetry(
        point_group="Cs",
        operations=(identity, reflection),
        atom_classes=((0, 1),),
        max_deviation=0.0,
        mean_deviation=0.0,
    )
    gradient = np.array([[1.0, 2.0, 3.0], [5.0, 7.0, 11.0]])
    projected = symmetrize_cartesian_gradient(gradient, symmetry)
    np.testing.assert_allclose(projected, [[3.0, 4.5, -4.0], [3.0, 4.5, 4.0]])


def test_flattened_gradient_shape_is_preserved():
    identity = SymmetryOperation(
        "E",
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        (1,),
        0.0,
    )
    symmetry = MolecularSymmetry(
        point_group="C1",
        operations=(identity,),
        atom_classes=((0,),),
        max_deviation=0.0,
        mean_deviation=0.0,
    )
    gradient = np.array([1.0, 2.0, 3.0])
    projected = symmetrize_cartesian_gradient(gradient, symmetry)
    assert projected.shape == (3,)
    np.testing.assert_allclose(projected, gradient)
