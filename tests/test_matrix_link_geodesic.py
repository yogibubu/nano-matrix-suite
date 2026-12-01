import numpy as np

from matrix_link.geodesic_backtransform import geodesic_internal_coordinate_step
from matrix_link.optimizer import OptimizerSettings


def test_geodesic_realization_uses_jacobian_and_preserves_geometry_shape():
    def evaluate(x):
        flat = np.asarray(x, dtype=float).reshape(-1)
        values = np.array([flat[0] + 0.1 * flat[0] ** 2, flat[1]])
        jacobian = np.array([[1.0 + 0.2 * flat[0], 0.0], [0.0, 1.0]])
        return values, jacobian

    result = geodesic_internal_coordinate_step(
        np.array([[0.0, 0.0]]),
        np.array([0.4, 0.2]),
        evaluate,
        max_steps=12,
    )

    assert result.coordinates_angstrom.shape == (1, 2)
    assert result.steps == 12
    assert np.all(np.isfinite(result.coordinates_angstrom))
    assert np.linalg.norm(result.residual) < 5.0e-3


def test_geodesic_is_opt_in_and_validated():
    assert OptimizerSettings().backtransform_method == "hybrid"
    assert OptimizerSettings(backtransform_method="geodesic").backtransform_method == "geodesic"
