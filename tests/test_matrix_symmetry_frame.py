import numpy as np

from matrix_chem.symmetry import orient_coords_with_frame


def test_symmetric_top_frame_fixes_unique_axis_sign_and_is_rotation_covariant() -> None:
    radius = 1.3
    coordinates = np.asarray(
        (
            (0.0, 0.0, 1.7),
            (0.0, 0.0, -1.7),
            (radius, 0.0, 0.0),
            (-0.5 * radius, np.sqrt(3.0) * 0.5 * radius, 0.0),
            (-0.5 * radius, -np.sqrt(3.0) * 0.5 * radius, 0.0),
        ),
        dtype=float,
    )
    weights = np.ones(len(coordinates), dtype=float)
    angle = 0.713
    rotation = np.asarray(
        (
            (np.cos(angle), -np.sin(angle), 0.0),
            (np.sin(angle), np.cos(angle), 0.0),
            (0.0, 0.0, 1.0),
        ),
        dtype=float,
    ) @ np.asarray(
        (
            (1.0, 0.0, 0.0),
            (0.0, 0.0, -1.0),
            (0.0, 1.0, 0.0),
        ),
        dtype=float,
    )

    oriented, frame = orient_coords_with_frame(coordinates, weights=weights)
    rotated, rotated_frame = orient_coords_with_frame(
        coordinates @ rotation.T,
        weights=weights,
    )

    assert oriented[0, 2] > 0.0
    assert rotated[0, 2] > 0.0
    np.testing.assert_allclose(np.linalg.det(frame), 1.0, atol=1.0e-12)
    np.testing.assert_allclose(np.linalg.det(rotated_frame), 1.0, atol=1.0e-12)
    np.testing.assert_allclose(rotated, oriented, atol=1.0e-12)
