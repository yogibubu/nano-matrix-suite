"""The archived Gaussian polynomial adapter retains gradients and Hessians."""
import numpy as np
import pytest
from matrix_gaussian.normal_qff import GaussianReducedNormalQFF


@pytest.mark.parametrize('point', [np.zeros(3), np.array([.31, -.27, .16])])
def test_frozen_qff_derivatives_match_independent_finite_differences(point):
    model = GaussianReducedNormalQFF(
        (500., 1200., 3000.),
        {(0, 0, 0): 17., (0, 0, 1): -23., (0, 1, 2): 31.},
        {(0, 0, 0, 0): 41., (0, 0, 1, 1): -13., (0, 1, 2, 2): 29.},
        'independent polynomial fixture',
    )
    def potential(q):
        x, y, z = q
        return (.5 * (500*x*x + 1200*y*y + 3000*z*z)
                + 17*x**3/6 - 23*x*x*y/2 + 31*x*y*z
                + 41*x**4/24 - 13*x*x*y*y/4 + 29*x*y*z*z/2)
    value, gradient, hessian = model.value_gradient_hessian(point)
    assert value == pytest.approx(potential(point), abs=1e-12)
    step = 3e-4
    eye = np.eye(3) * step
    numeric_gradient = [(potential(point+v)-potential(point-v))/(2*step) for v in eye]
    numeric_hessian = [[(potential(point+u+v)-potential(point+u-v)
                        -potential(point-u+v)+potential(point-u-v))/(4*step**2)
                       for v in eye] for u in eye]
    np.testing.assert_allclose(gradient, numeric_gradient, atol=1e-5, rtol=1e-7)
    np.testing.assert_allclose(hessian, numeric_hessian, atol=1e-5, rtol=1e-7)
