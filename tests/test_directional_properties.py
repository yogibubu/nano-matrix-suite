import numpy as np
import pytest

from matrix_trinity.directional_properties import directional_response_jet


def test_mixed_local_direction_rejects_diagonal_second_derivatives():
    with pytest.raises(ValueError, match="Diagonal second response"):
        directional_response_jet(
            np.ones((2, 3)), np.ones((2, 3)), [1.0, 0.2],
            second_representation="diagonal",
        )


def test_complete_tensor_retains_mixed_and_path_curvature_terms():
    first = np.array([[1., 2., 3.], [4., 5., 6.]])
    second = np.arange(12.).reshape(2, 2, 3)
    tangent = np.array([1., 2.])
    acceleration = np.array([0.3, -0.1])
    linear, quadratic = directional_response_jet(
        first, second, tangent, acceleration=acceleration,
    )
    np.testing.assert_allclose(linear, first[0] + 2 * first[1])
    np.testing.assert_allclose(
        quadratic,
        second[0, 0] + 2 * second[0, 1] + 2 * second[1, 0]
        + 4 * second[1, 1] + 0.3 * first[0] - 0.1 * first[1],
    )


def test_single_original_coordinate_can_use_its_diagonal():
    first = np.arange(6.).reshape(2, 3)
    linear, quadratic = directional_response_jet(
        first, 2 * first, [0., 3.], second_representation="diagonal",
    )
    np.testing.assert_allclose(linear, 3 * first[1])
    np.testing.assert_allclose(quadratic, 18 * first[1])
