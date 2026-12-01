import itertools
import numpy as np
import pytest
from matrix_pdvci.projected_product import ProjectedModalProduct


def test_projection_matches_explicit_complex_embedding():
    rng = np.random.default_rng(671)
    modals = [np.linalg.qr(rng.normal(size=(n, k)) + 1j*rng.normal(size=(n, k)))[0]
              for n, k in [(4, 3), (3, 2)]]
    rows = np.array([(0, 0), (1, 0), (0, 1), (2, 1)])
    h = rng.normal(size=(12, 12)) + 1j*rng.normal(size=(12, 12)); h = h + h.conj().T
    op = ProjectedModalProduct(h, modals, rows)
    embedding = np.column_stack([np.kron(modals[0][:, i], modals[1][:, j]) for i, j in rows])
    assert op.lift(np.eye(4)) == pytest.approx(embedding)
    assert op @ np.eye(4) == pytest.approx(embedding.conj().T @ h @ embedding)
    assert op.project(op.lift(np.eye(4))) == pytest.approx(np.eye(4))


def test_full_product_preserves_spectrum():
    rng = np.random.default_rng(65)
    u = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    h = np.diag(np.arange(9.))
    rows = np.array(list(itertools.product(range(3), repeat=2)))
    op = ProjectedModalProduct(h, [u, u], rows)
    assert np.linalg.eigvalsh(op @ np.eye(9)) == pytest.approx(np.arange(9.))
    with pytest.raises(ValueError):
        ProjectedModalProduct(h, [u, u], np.array([[0, 0], [0, 0]]))


def test_complete_curvilinear_operator_is_preserved():
    from matrix_dvr.curvilinear_sine import CurvilinearSineDVR
    owner = CurvilinearSineDVR([[-2., 2.], [-1.5, 1.5]], [4, 5], [12, 14],
        lambda x: np.broadcast_to([[1., .13], [.13, 1.2]], (len(x), 2, 2)),
        lambda x: .04*x,
        lambda x: .5*np.sum(x*x, axis=1)+.03*x[:, 0]**2*x[:, 1]**2)
    rows = np.array(list(itertools.product(range(4), range(5))))
    projected = ProjectedModalProduct(owner, [np.eye(4), np.eye(5)], rows)
    dense = np.column_stack([owner @ column for column in np.eye(20)])
    assert projected @ np.eye(20) == pytest.approx(dense, abs=1e-13)
