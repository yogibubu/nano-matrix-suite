import numpy as np
import pytest

from matrix_chem import MolecularSymmetry, SymmetryOperation
from matrix_chem.symmetry import (
    cartesian_operation_matrix,
    symmetrize_cartesian_hessian,
)


def _cs_identity_permutation(natoms: int) -> MolecularSymmetry:
    identity = tuple(range(1, natoms + 1))
    return MolecularSymmetry(
        point_group="Cs",
        operations=(
            SymmetryOperation(
                "E",
                ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
                identity,
                0.0,
            ),
            SymmetryOperation(
                "sigma_xy",
                ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0)),
                identity,
                0.0,
            ),
        ),
        atom_classes=tuple((index,) for index in identity),
        max_deviation=0.0,
        mean_deviation=0.0,
    )


def test_cartesian_hessian_projection_is_invariant_and_idempotent():
    symmetry = _cs_identity_permutation(2)
    raw = np.arange(36, dtype=float).reshape(6, 6)
    raw = 0.5 * (raw + raw.T)
    projected = symmetrize_cartesian_hessian(raw, symmetry)
    reflection = cartesian_operation_matrix(
        symmetry.operations[1].rotation,
        (0, 1),
        natoms=2,
    )
    np.testing.assert_allclose(reflection @ projected @ reflection.T, projected)
    np.testing.assert_allclose(
        symmetrize_cartesian_hessian(projected, symmetry),
        projected,
    )
    # In-plane/out-of-plane couplings are forbidden in Cs.
    in_plane = (0, 1, 3, 4)
    out_of_plane = (2, 5)
    np.testing.assert_array_equal(projected[np.ix_(in_plane, out_of_plane)], 0.0)


def test_cartesian_hessian_projection_rejects_incomplete_group():
    symmetry = _cs_identity_permutation(1)
    incomplete = MolecularSymmetry(
        point_group="Cs",
        operations=symmetry.operations[:1],
        atom_classes=((1,),),
        max_deviation=0.0,
        mean_deviation=0.0,
    )
    with pytest.raises(ValueError, match="complete point group"):
        symmetrize_cartesian_hessian(np.eye(3), incomplete)
