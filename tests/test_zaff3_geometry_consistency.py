"""Referenced linear bends use one common value/gradient/Hessian chart."""
import numpy as np
import pytest

from matrix_chem import Primitive, grad_primitive
from matrix_smith.models import GICPrimitive
from matrix_zaff.primitive_second_derivative import analytic_primitive_second_derivative


@pytest.mark.parametrize('mode', [-1, -2])
@pytest.mark.parametrize('rotated', [False, True])
def test_referenced_linear_bend_second_derivative(mode, rotated):
    x = np.array([[-1., .08, .02], [0., 0., 0.], [1.1, .05, -.04], [.1, 1., .3]])
    if rotated:
        a = .32
        x = x@np.array([[np.cos(a), -np.sin(a), 0.], [np.sin(a), np.cos(a), 0.], [0., 0., 1.]])
    contract = GICPrimitive(identifier='L1', name='referenced bend', family='LINEAR_BEND',
        function='L', atoms=(1, 2, 3), ref_atoms=(4,), mode=mode)
    primitive = Primitive('linear_bend', (0, 1, 2), mode=mode, ref=(3,))
    analytic = np.zeros((12, 12))
    for i, j, value in analytic_primitive_second_derivative(contract, x).entries:
        analytic[i, j] = value
    numeric = np.zeros_like(analytic)
    for i, delta in enumerate(np.eye(12)*2e-5):
        plus = grad_primitive(primitive, x+delta.reshape(x.shape)).ravel()
        minus = grad_primitive(primitive, x-delta.reshape(x.shape)).ravel()
        numeric[:, i] = (plus-minus)/4e-5
    np.testing.assert_allclose(analytic, numeric, atol=3e-6, rtol=3e-6)
