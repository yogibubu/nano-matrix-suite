import itertools
import numpy as np
import pytest
from matrix_pdvci.residual_control import QuadraticResidualControl, fit_quadratic_residual_control


def test_quadratic_control_fit_and_exact_modal_projection():
    rng = np.random.default_rng(8175)
    q = rng.normal(size=(100, 3))
    v = 7.+q@np.array([1., 2., -3.])+q[:, 0]**2+2*q[:, 0]*q[:, 1]-.5*q[:, 2]**2
    control = fit_quadratic_residual_control(q, v)
    np.testing.assert_allclose(control.values(q), v, atol=1e-12)
    axis = np.linspace(-3, 3, 7)
    u = np.array([np.linalg.qr(rng.normal(size=(7, 3)))[0] for _ in range(3)])
    rows = np.array([r for r in itertools.product(range(3), repeat=3) if sum(r) < 4])
    ids = np.array(list(itertools.product(range(7), repeat=3)))
    b = np.array([[np.prod([u[i, point[i], row[i]] for i in range(3)]) for row in rows] for point in ids])
    exact = b.T@(control.values(axis[ids])[:, None]*b)
    np.testing.assert_allclose(control.project(u, axis, rows), exact, atol=1e-12)
    with pytest.raises(MemoryError):
        control.project(u, axis, rows, maximum_workspace_bytes=1)
    with pytest.raises(MemoryError):
        fit_quadratic_residual_control(q, v, maximum_workspace_bytes=1)


def test_residual_control_is_frozen_and_requires_full_rank():
    rng = np.random.default_rng(8176)
    q = rng.normal(size=(100, 2)); v = np.sin(q[:, 0])+q[:, 1]**2
    control = fit_quadratic_residual_control(q, v)
    held_out = rng.normal(size=(30, 2)); exact = np.sin(held_out[:, 0])+held_out[:, 1]**2
    remaining = exact-control.values(held_out)
    with pytest.raises(ValueError):
        control.linear[0] = 100.
    np.testing.assert_allclose(control.values(held_out)+remaining, exact)
    with pytest.raises(ValueError):
        fit_quadratic_residual_control(np.ones((20, 2)), np.ones(20))
    with pytest.raises(ValueError):
        fit_quadratic_residual_control(np.column_stack([q[:, 0], q[:, 0]]), v)
    with pytest.raises(ValueError):
        QuadraticResidualControl(np.zeros(2), np.ones(2), 0., np.zeros(2), np.array([[0, 1], [0, 0]]))


def test_quadratic_control_exact_on_coupled_blocks_with_multiple_coordinates():
    rng = np.random.default_rng(8203)
    tables = [np.linalg.qr(rng.normal(size=(5,3)))[0],np.linalg.qr(rng.normal(size=(7,2)))[0]]
    coordinates = [rng.normal(size=(5,2)),rng.normal(size=(7,3))]
    q = rng.normal(size=(5,5)); q += q.T
    control = QuadraticResidualControl(rng.normal(size=5),np.arange(1.,6.),.7,rng.normal(size=5),q)
    rows = np.array([[0,0],[1,1],[2,0],[2,1]])
    ids = np.array(list(itertools.product(range(5),range(7))))
    values = np.column_stack([coordinates[i][ids[:,i]] for i in range(2)])
    functions = tables[0][ids[:,0,None],rows[:,0]]*tables[1][ids[:,1,None],rows[:,1]]
    expected = functions.T@(control.values(values)[:,None]*functions)
    actual = control.project_blocks(tables,coordinates,rows)
    np.testing.assert_allclose(actual,expected,atol=2e-12,rtol=2e-12)
    with pytest.raises(MemoryError): control.project_blocks(tables,coordinates,rows,maximum_workspace_bytes=1)


def test_cubic_control_fit_and_projection_include_all_three_mode_terms():
    from matrix_pdvci.residual_control import fit_residual_polynomial_control
    rng = np.random.default_rng(8177)
    q = rng.normal(size=(150, 4))
    def potential(x):
        return 2.+3*x[:, 0]+x[:, 1]*x[:, 2]+x[:, 2]**3-2*x[:, 0]*x[:, 1]*x[:, 2]+.5*x[:, 0]*x[:, 3]**2
    control = fit_residual_polynomial_control(q, potential(q), degree=3)
    np.testing.assert_allclose(control.values(q), potential(q), atol=1e-12)
    axis = np.linspace(-2, 2, 4)
    u = np.array([np.linalg.qr(rng.normal(size=(4, 3)))[0] for _ in range(4)])
    rows = np.array(list(itertools.product(range(3), repeat=4)))
    ids = np.array(list(itertools.product(range(4), repeat=4)))
    b = np.array([[np.prod([u[i, point[i], row[i]] for i in range(4)]) for row in rows] for point in ids])
    exact = b.T@(potential(axis[ids])[:, None]*b)
    np.testing.assert_allclose(control.project(u, axis, rows), exact, atol=2e-12)
