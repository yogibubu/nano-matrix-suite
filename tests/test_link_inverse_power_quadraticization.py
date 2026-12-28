"""Inverse-power charts: Cartesian derivatives, LINK units and diagonal energies."""
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.mark.parametrize('power,kind,function', [
    (1, 'inverse_bond', 'IR'),
    (3, 'inverse_cubic_bond', 'IR3'),
    (6, 'inverse_sixth_bond', 'IR6'),
])
def test_inverse_power_cartesian_and_native_rows(power, kind, function):
    from matrix_chem.primitive_coordinates import (
        Primitive, eval_primitive, grad_primitive, compile_local_primitive_plan,
        evaluate_compiled_local_primitive_plan,
    )
    from matrix_smith.models import GICPrimitive
    from matrix_smith.numerics import _primitive_value, _analytic_b_row, _sparse_analytic_b_row
    from matrix_smith.evaluation import compiled_gic_primitive_csr

    xyz = np.array([[0.2, -0.3, 0.1], [1.4, 0.5, -0.2]])
    primitive = Primitive(kind, (0, 1))
    smith = GICPrimitive('P1', 'P1', 'STRETCH', function, (1, 2))
    radius = np.linalg.norm(xyz[0] - xyz[1])
    expected = radius**-power
    gradient = grad_primitive(primitive, xyz).ravel()
    finite = np.empty(6)
    for i in range(6):
        plus, minus = xyz.copy(), xyz.copy()
        plus.flat[i] += 1e-6
        minus.flat[i] -= 1e-6
        finite[i] = (eval_primitive(primitive, plus) - eval_primitive(primitive, minus)) / 2e-6
    assert eval_primitive(primitive, xyz) == pytest.approx(expected)
    assert _primitive_value(smith, xyz) == pytest.approx(expected)
    np.testing.assert_allclose(gradient, finite, rtol=2e-9, atol=1e-10)
    np.testing.assert_allclose(_analytic_b_row(smith, xyz), gradient)
    np.testing.assert_allclose(_sparse_analytic_b_row(smith, xyz).to_dense(), gradient)
    plan = compile_local_primitive_plan((primitive,))
    for result in (
        evaluate_compiled_local_primitive_plan(plan, xyz),
        compiled_gic_primitive_csr((smith,), xyz),
    ):
        assert result is not None
        values, data, indices, pointers = result
        assert values[0] == pytest.approx(expected)
        row = np.zeros(6)
        row[indices[pointers[0]:pointers[1]]] = data[pointers[0]:pointers[1]]
        np.testing.assert_allclose(row, gradient, rtol=1e-13, atol=1e-14)


@pytest.mark.parametrize('power,function', [(1, 'IR'), (3, 'IR3'), (6, 'IR6')])
def test_link_quadraticizes_inverse_power_in_correct_units(power, function):
    from matrix_link.optimizer import (
        ANGSTROM_TO_BOHR, GeometryEvaluationService, OptimizerSettings,
        _build_quadraticized_coordinate_map,
    )
    from matrix_link.quadraticized_coordinates import MORSE
    from matrix_smith.models import GICPrimitive, FrozenGIC

    primitive = GICPrimitive('P1', 'P1', 'STRETCH', function, (1, 2))
    gic = FrozenGIC('G1', 'G1', 'STRETCH', 'A1', 'P1', 'NONE', (('P1', 1.),))
    service = GeometryEvaluationService.__new__(GeometryEvaluationService)
    service.coordinate_model = SimpleNamespace(kind='sonic', labels=('G1',),
        sonic_from_coordinates=None, projected_unit_scales=None)
    service._sonic_definition = SimpleNamespace(point_group='C2V', primitives=(primitive,), gics=(gic,))
    service._sonic_active_families = ('STRETCH',)
    service._sonic_coordinate_indices = (0,)
    service._sonic_periodic_periods = {}
    service._sonic_periodic_gic_components = {}
    unit = ANGSTROM_TO_BOHR**-power
    np.testing.assert_allclose(service.gdv_internal_coordinate_scales(), [unit])
    mapping = _build_quadraticized_coordinate_map(service, OptimizerSettings(step_model='quadraticized_rfo'))
    assert mapping.kinds == (MORSE,)
    # Compare independently evaluated Morse energy in s = R^-n - R0^-n
    # with LINK's quadratic model in u, over compression and extension.
    r0 = 1.7
    for radius in (1.5, r0, 2.0):
        step = np.array([radius**-power - r0**-power])
        u = mapping.forward(step)
        recovered, factor = mapping.inverse(u)
        np.testing.assert_allclose(recovered, step, atol=1e-13)
        assert factor == 1.
        expected = 0.5 / unit**2 * (1. - np.exp(-unit * step[0]))**2
        assert 0.5 * u[0]**2 == pytest.approx(expected, abs=1e-14)
        assert mapping.predicted_reduction(step, [0.], np.eye(1)) == pytest.approx(-expected, abs=1e-14)


def test_lennard_jones_is_exactly_quadratic_in_ir6():
    from matrix_chem.primitive_coordinates import Primitive, eval_primitive
    epsilon, sigma = 0.7, 1.3
    r0 = 2.**(1./6.) * sigma
    q0 = r0**-6
    for radius in (1.2, r0, 1.8, 2.5):
        q = eval_primitive(Primitive('inverse_sixth_bond', (0, 1)),
                           np.array([[0., 0., 0.], [radius, 0., 0.]]))
        lj = 4 * epsilon * ((sigma / radius)**12 - (sigma / radius)**6)
        quadratic = 4 * epsilon * sigma**12 * (q - q0)**2 - epsilon
        assert quadratic == pytest.approx(lj, abs=1e-13)


def test_ir6_mixed_face_plan_uses_the_same_cartesian_chart():
    from matrix_chem.primitive_coordinates import (
        Primitive, eval_primitive, grad_primitive, compile_local_primitive_plan,
        evaluate_compiled_local_primitive_plan,
    )
    xyz = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [.2, .3, 2.]])
    primitives = (Primitive('inverse_sixth_bond', (0, 3)),
                  Primitive('signed_face_flap', (3,), ref=(0, 1, 2)))
    values, data, indices, pointers = evaluate_compiled_local_primitive_plan(
        compile_local_primitive_plan(primitives), xyz)
    for i, primitive in enumerate(primitives):
        assert values[i] == pytest.approx(eval_primitive(primitive, xyz))
        row = np.zeros(xyz.size)
        row[indices[pointers[i]:pointers[i+1]]] = data[pointers[i]:pointers[i+1]]
        np.testing.assert_allclose(row, grad_primitive(primitive, xyz).ravel(), atol=1e-14)
