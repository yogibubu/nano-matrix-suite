import itertools
import numpy as np
import pytest
from matrix_pdvci.block_polynomial import project_block_monomials
from matrix_pdvci.residual_control import CubicResidualControl


def test_cubic_coupled_blocks_match_complete_tensor_quadrature():
    rng = np.random.default_rng(8207)
    tables = [np.linalg.qr(rng.normal(size=(5, 3)))[0],
              np.linalg.qr(rng.normal(size=(4, 2)))[0],
              np.linalg.qr(rng.normal(size=(6, 3)))[0]]
    axes = [rng.normal(size=(5, 2)), rng.normal(size=(4, 1)), rng.normal(size=(6, 2))]
    rows = np.array([r for r in itertools.product(range(3), range(2), range(3)) if sum(r) < 4])
    cubic = np.zeros((5,)*3)
    for key in itertools.combinations_with_replacement(range(5), 3):
        value = rng.normal()
        for order in itertools.permutations(key): cubic[order] = value
    q = rng.normal(size=(5, 5)); q = (q+q.T)/2
    control = CubicResidualControl(rng.normal(size=5), rng.uniform(.3, 2., size=5),
                                   1.3, rng.normal(size=5), q, cubic)
    ids = np.array(list(itertools.product(range(5), range(4), range(6))))
    points = np.column_stack([a[ids[:, i]] for i, a in enumerate(axes)])
    product = np.array([[np.prod([u[point[i], row[i]] for i, u in enumerate(tables)])
                         for row in rows] for point in ids])
    exact = product.T@(control.values(points)[:, None]*product)
    np.testing.assert_allclose(control.values(points, workers=2), control.values(points), atol=2e-11)
    with pytest.raises(ValueError): control.values(points, workers=33)
    np.testing.assert_allclose(control.project_blocks(tables, axes, rows), exact, atol=2e-11)
    with pytest.raises(MemoryError):
        control.project_blocks(tables, axes, rows, maximum_workspace_bytes=1)


def test_block_polynomial_spectator_zeros_and_input_guards():
    u = np.eye(2); axes = [np.array([[-1.], [2.]])]*4
    rows = np.array(list(itertools.product(range(2), repeat=4)))
    powers = np.array([[0, 0, 0, 0], [1, 1, 1, 0]])
    actual = project_block_monomials([u]*4, axes, rows, powers, np.array([2., 3.]))
    np.testing.assert_allclose(actual, np.diag(2+3*np.prod(np.array([-1., 2.])[rows[:, :3]], axis=1)))
    with pytest.raises(ValueError):
        project_block_monomials([u]*4, axes, rows, np.array([[1, 1, 1, 1]]), np.ones(1))
    empty = project_block_monomials([u]*4, axes, rows, np.empty((0, 4), dtype=int), np.empty(0))
    np.testing.assert_array_equal(empty, np.zeros((16, 16)))
