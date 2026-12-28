import numpy as np

from matrix_smith.models import GICPrimitive
from matrix_smith.numerics import _analytic_b_row, _primitive_value


def _face_flap() -> GICPrimitive:
    return GICPrimitive(
        identifier="face-flap",
        name="face-flap",
        family="FACE_FLAP",
        function="FACE_FLAP",
        atoms=(1,),
        ref_atoms=(3, 6, 5, 4),
    )


def test_face_flap_matches_oracle_regular_pentagon_wilson_row() -> None:
    angles = 2.0 * np.pi * np.arange(5) / 5.0
    ring = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(5)))
    coordinates = np.zeros((6, 3))
    coordinates[1] = (3.0, 2.0, 1.0)
    coordinates[np.asarray((0, 2, 5, 4, 3))] = ring
    primitive = _face_flap()

    row = _analytic_b_row(primitive, coordinates)
    expected = np.zeros(coordinates.size)
    golden_ratio_weights = (
        (2, 1.0),
        (8, -0.8090169943749475),
        (11, -0.8090169943749475),
        (14, 0.30901699437494745),
        (17, 0.30901699437494745),
    )
    for column, value in golden_ratio_weights:
        expected[column] = value

    assert _primitive_value(primitive, coordinates) == 0.0
    np.testing.assert_allclose(row, expected, atol=2.0e-12, rtol=0.0)


def test_face_flap_analytic_row_matches_finite_difference_off_plane() -> None:
    angles = 2.0 * np.pi * np.arange(5) / 5.0
    ring = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(5)))
    ring[:, 2] = np.asarray((0.08, -0.03, 0.04, -0.06, 0.02))
    coordinates = np.zeros((6, 3))
    coordinates[1] = (3.0, 2.0, 1.0)
    coordinates[np.asarray((0, 2, 5, 4, 3))] = ring
    primitive = _face_flap()
    analytic = _analytic_b_row(primitive, coordinates)
    numerical = np.zeros_like(analytic)
    step = 1.0e-6
    for column in range(coordinates.size):
        plus = coordinates.copy().reshape(-1)
        minus = coordinates.copy().reshape(-1)
        plus[column] += step
        minus[column] -= step
        numerical[column] = (
            _primitive_value(primitive, plus.reshape(coordinates.shape))
            - _primitive_value(primitive, minus.reshape(coordinates.shape))
        ) / (2.0 * step)

    np.testing.assert_allclose(analytic, numerical, atol=2.0e-9, rtol=0.0)


def test_center_face_distance_uses_the_analytic_fragment_center_kernel() -> None:
    coordinates = np.asarray(
        (
            (1.0, 0.0, 0.0),
            (0.0, 0.0, 2.0),
            (0.0, 1.0, 0.0),
            (-1.0, 0.0, 0.0),
            (0.0, -1.0, 0.0),
        )
    )
    primitive = GICPrimitive(
        identifier="center-face",
        name="center-face",
        family="CENTER_FACE_DIST",
        function="CENTER_FACE_DIST",
        atoms=(2,),
        ref_atoms=(1, 3, 4, 5),
    )
    row = _analytic_b_row(primitive, coordinates)
    expected = np.zeros(coordinates.size)
    expected[5] = 1.0
    expected[[2, 8, 11, 14]] = -0.25

    assert _primitive_value(primitive, coordinates) == 2.0
    np.testing.assert_allclose(row, expected, atol=1.0e-14, rtol=0.0)
