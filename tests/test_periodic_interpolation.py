import numpy as np


def test_periodic_interpolator_wraps_and_preserves_vector_shape():
    from matrix_smith import periodic_cubic_hermite, periodic_linear_interpolate

    x = np.linspace(0.0, 2.0 * np.pi, 5, endpoint=False)
    y = np.stack((np.cos(x), np.sin(x)), axis=1)
    query = np.asarray([-0.1, 2.0 * np.pi - 0.1])
    linear = periodic_linear_interpolate(x, y, query)
    cubic = periodic_cubic_hermite(x, y, query)
    assert linear.shape == cubic.shape == (2, 2)
    np.testing.assert_allclose(linear[0], linear[1], atol=1.0e-12)
    np.testing.assert_allclose(cubic[0], cubic[1], atol=1.0e-12)
