import numpy as np
import pytest
from matrix_architect.separable_residual import nonnegative_projected_residual


def test_projected_jacobian_includes_linear_coefficient_response():
    rng = np.random.default_rng(71)
    a = rng.normal(size=(17, 4))
    da = rng.normal(size=(17, 4, 2))*.2
    de = rng.normal(size=(17, 2))*.1
    target = a@np.array([.5, 1.3, -.8, .7])
    scales = np.linalg.norm(a, axis=0)
    def evaluate(z):
        return nonnegative_projected_residual(target, de@z,
            a+np.einsum('mnp,p->mn', da, z), de, da,
            column_scales=scales, regularization=.03)
    z = np.array([.2, -.1])
    residual, jacobian, coefficients = evaluate(z)
    assert coefficients[2] == 0
    assert np.all(coefficients[[0,1,3]] > 0)
    h = 1e-5
    numeric = np.column_stack([(evaluate(z+h*d)[0]-evaluate(z-h*d)[0])/(2*h)
                               for d in np.eye(2)])
    np.testing.assert_allclose(jacobian, numeric, atol=2e-9, rtol=2e-7)
    # The offset/design derivative with frozen coefficients omits a real term.
    frozen = de+np.einsum('mnp,n->mp', da, coefficients)
    assert np.linalg.norm(jacobian[:len(target)]-frozen) > .05


def test_rank_deficient_columns_remain_regularized():
    a = np.array([[1., 1.], [2., 2.], [3., 3.]])
    residual, jacobian, c = nonnegative_projected_residual(
        np.array([1.,2.,3.]), np.zeros(3), a,
        np.ones((3,1)), np.zeros((3,2,1)),
        column_scales=np.linalg.norm(a,axis=0), regularization=1e-4)
    assert np.all(np.isfinite(residual)) and np.all(np.isfinite(jacobian))
    assert np.all(c >= 0)
    np.testing.assert_allclose(c[0], c[1], atol=1e-9)


def test_rejects_nonfinite_or_unregularized_system():
    for ridge in [0., -1., np.nan]:
        with pytest.raises(ValueError):
            nonnegative_projected_residual([1.], [0.], [[1.]], [[0.]],
                [[[0.]]], column_scales=[1.], regularization=ridge)


def test_joint_energy_gradient_fit_recovers_radial_parameters():
    from scipy.optimize import least_squares
    radius = np.linspace(1.5, 4., 9)
    offset = np.c_[-.3/radius**6, 1.8/radius**7].ravel()
    def blocks(beta):
        value = np.exp(-beta*radius)
        a = np.c_[value, -beta*value].ravel()[:,None]
        da = np.c_[-radius*value, (beta*radius-1)*value].ravel()[:,None,None]
        return a, da
    target = offset+2.4*blocks(1.8)[0][:,0]
    def evaluate(z):
        a, da = blocks(z[0])
        return nonnegative_projected_residual(target, offset, a,
            np.zeros((len(target),1)), da, column_scales=[1.],
            regularization=1e-14)
    solution = least_squares(lambda z:evaluate(z)[0], [.9],
        jac=lambda z:evaluate(z)[1], bounds=(.1,5.),
        gtol=1e-13, ftol=1e-13, xtol=1e-13)
    assert solution.success
    np.testing.assert_allclose(solution.x, [1.8], atol=1e-8)
    np.testing.assert_allclose(evaluate(solution.x)[2], [2.4], atol=1e-8)
