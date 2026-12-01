import numpy as np
import pytest
from matrix_pyscf.parameter_response import geometry_dependent_parameter_jet


def test_nonconstant_mixing_matches_independent_composed_polynomial():
    # E(x,a)=x0²+3x1²+a*x0*x1+2a²; a(x)=.2+.1*x0+.03*x1².
    x = np.array([.4, -.7])
    a = .2 + .1*x[0] + .03*x[1]**2
    ax = np.array([.1, .06*x[1]])
    g = np.array([2*x[0]+a*x[1], 6*x[1]+a*x[0]])
    h = np.array([[2., a], [a, 6.]])
    outg, outh = geometry_dependent_parameter_jet(g, h,
        energy_parameter_first=x[0]*x[1]+4*a, energy_parameter_second=4.,
        gradient_parameter=x[::-1], parameter_gradient=ax,
        parameter_hessian=np.diag([0., .06]))
    def energy(y):
        b = .2+.1*y[0]+.03*y[1]**2
        return y[0]**2+3*y[1]**2+b*y[0]*y[1]+2*b*b
    step = 1.e-4
    basis = np.eye(2)*step
    fdg = [(energy(x+d)-energy(x-d))/(2*step) for d in basis]
    fdh = [[(energy(x+u+v)-energy(x+u-v)-energy(x-u+v)
             +energy(x-u-v))/(4*step**2) for v in basis] for u in basis]
    np.testing.assert_allclose(outg, fdg, atol=2.e-8, rtol=0)
    np.testing.assert_allclose(outh, fdh, atol=2.e-7, rtol=0)
    assert np.linalg.norm(outg-g) > .01


def test_constant_parameter_recovers_backend_derivatives():
    g = np.array([1., 2.]); h = np.diag([3., 4.])
    a, b = geometry_dependent_parameter_jet(g, h,
        energy_parameter_first=8., energy_parameter_second=7.,
        gradient_parameter=np.ones(2), parameter_gradient=np.zeros(2),
        parameter_hessian=np.zeros((2, 2)))
    np.testing.assert_array_equal(a, g)
    np.testing.assert_array_equal(b, h)


def test_asymmetric_input_is_not_silently_accepted():
    with pytest.raises(ValueError, match='symmetric'):
        geometry_dependent_parameter_jet([0., 0.], [[1., 2.], [0., 1.]],
            energy_parameter_first=0., energy_parameter_second=0.,
            gradient_parameter=np.zeros(2), parameter_gradient=np.zeros(2),
            parameter_hessian=np.zeros((2, 2)))
