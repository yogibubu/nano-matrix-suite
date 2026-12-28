import numpy as np
import pytest

from matrix_link.transition_state_distortion import build_mode_subspace_displacement


def test_mode_subspace_displacement_is_bounded_and_normalizes_coefficients():
    source = np.zeros((2, 3))
    modes = np.array(
        [
            [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]],
            [[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]],
        ]
    )
    result = build_mode_subspace_displacement(
        source, modes, [3.0, 4.0], maximum_atom_displacement_angstrom=0.05
    )
    assert np.linalg.norm(result.coefficients) == pytest.approx(1.0)
    assert np.max(np.linalg.norm(result.coordinates_angstrom, axis=1)) == pytest.approx(0.05)
    assert result.maximum_atom_displacement_angstrom == pytest.approx(0.05)
    assert result.coordinates_angstrom[0, 0] > 0.0
    assert result.coordinates_angstrom[0, 1] > 0.0


def test_mode_subspace_accepts_flat_modes_and_rejects_wrong_coefficients():
    source = np.zeros((2, 3))
    modes = np.eye(6)[:2]
    with pytest.raises(ValueError, match="coefficient count"):
        build_mode_subspace_displacement(source, modes, [1.0], maximum_atom_displacement_angstrom=0.05)

