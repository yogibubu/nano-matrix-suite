import numpy as np
import pytest

from matrix_rovib import lock_irc_terminal_tangent


def test_terminal_tangent_orients_a_diatomic_with_a_reflected_hessian_frame():
    masses = np.array([1.0, 4.0])
    origin = np.array([[0.0, 0.0, 0.0], [1.8, 0.0, 0.0]])
    stretch = np.array([[-0.8, 0.0, 0.0], [0.2, 0.0, 0.0]])
    arc = np.arange(0.0, 0.075, 0.01)
    frames = origin + arc[:, None, None] * stretch
    frames += arc[:, None, None] * np.array([5.0, 4.0, -6.0])
    bond = np.array([[0.0, -1.0, 0.0], [0.0, 1.0, 0.0]]).ravel()
    hessian = 0.4 * np.outer(bond, bond)
    source = origin[:, [1, 0, 2]] + np.array([2.0, -1.0, 0.5])

    result = lock_irc_terminal_tangent(
        frames, masses, hessian, hessian_geometry_bohr=source,
    )

    np.testing.assert_allclose(result.direction, -stretch / np.sqrt(0.8), atol=1e-12)
    assert result.curvature == pytest.approx(0.5)
    assert result.minimum_support == pytest.approx(1.0)
    np.testing.assert_allclose(result.exterior_geometries([0.0])[0], origin)
    with pytest.raises(ValueError, match="four distinct IRC frames"):
        lock_irc_terminal_tangent(
            frames, masses, hessian, hessian_geometry_bohr=source, window=(0.001, 0.02),
        )
    with pytest.raises(ValueError, match="incompatible Cartesian Hessian"):
        lock_irc_terminal_tangent(frames, masses, hessian, hessian_geometry_bohr=source * 1.1)
