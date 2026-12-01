"""Block contractions, worker affinity and incremental moment recovery."""
from concurrent.futures import Future

import numpy as np
import pytest

from matrix_trinity import SonicPropertyDerivatives
from matrix_trinity.spectroscopic_inference import SelectedTransitionWorkspace
from tests.test_trinity_reduced_transition_polynomials import _case


def case():
    rng, _, field, result = _case(2, False)
    prop = SonicPropertyDerivatives(*(rng.normal(size=(3,) + (2,) * rank)
                                     for rank in (1, 2, 3)))
    return field, result, prop


def scalar_reference(workspace, pairs):
    answer = np.zeros((len(pairs), 3, 3), complex)
    for row, (a, b) in enumerate(pairs):
        ia, ca = workspace._column(a)
        ib, cb = workspace._column(b)
        for i, x in zip(ia, ca):
            for j, y in zip(ib, cb):
                value = workspace.bare[min(i, j), max(i, j)]
                answer[row] += y.conj() * x * (value if i <= j else value.conj())
    return answer


def test_complex_block_mixing_matches_scalar():
    field, result, prop = case()
    rng = np.random.default_rng(421)
    blocks = []
    for indices in ((0, 2, 4), (1, 3)):
        u, _ = np.linalg.qr(rng.normal(size=(len(indices),)*2)
                            + 1j*rng.normal(size=(len(indices),)*2))
        blocks.append(dict(indices=indices, eigenvectors=u, basis_to_root=np.arange(len(indices)),
                           hamiltonian_cm=np.eye(len(indices))))
    result.blocks = tuple(blocks)
    workspace = SelectedTransitionWorkspace(result, field, prop)
    n = len(result.states)
    for i in range(n):
        for j in range(i, n):
            value = rng.normal(size=(3, 3)) + 1j*rng.normal(size=(3, 3))
            workspace.bare[i, j] = value.real if i == j else value
    pairs = np.array([(i, j) for i in range(n) for j in range(n)] + [(0, 1), (0, 1)])
    expected = scalar_reference(workspace, pairs)
    actual = workspace.moments(pairs)
    np.testing.assert_allclose(actual, expected, atol=4e-15, rtol=4e-15)
    np.testing.assert_allclose(actual[:n*n].reshape(n, n, 3, 3),
                               actual[:n*n].reshape(n, n, 3, 3).swapaxes(0, 1).conj(), atol=4e-15)
    assert workspace.moments(np.empty((0, 2), int)).shape == (0, 3, 3)


def test_incremental_resume_compact_and_interrupted_write(tmp_path, monkeypatch):
    field, result, prop = case()
    path = tmp_path/'moments.npz'
    first = np.array([[0, 1], [0, 2]])
    second = np.array([[1, 3], [1, 4]])
    with SelectedTransitionWorkspace(result, field, prop, cache_path=path) as workspace:
        a = workspace.moments(first)
        parts = list(workspace._journal.glob('part-*.npz'))
        preserved = {part: part.read_bytes() for part in parts}
        b = workspace.moments(second)
        assert all(part.read_bytes() == data for part, data in preserved.items())
        # An interrupted atomic write must be ignored on recovery.
        (workspace._journal/'part-999999999999.pending.npz').write_bytes(b'incomplete')
    with SelectedTransitionWorkspace(result, field, prop, cache_path=path) as restored:
        def forbidden(*args, **kwargs):
            raise AssertionError('completed moments were recomputed')
        monkeypatch.setattr('matrix_trinity.spectroscopic_inference._curvilinear_basis_moments_by_order', forbidden)
        np.testing.assert_array_equal(restored.moments(first), a)
        np.testing.assert_array_equal(restored.moments(second), b)
        restored.compact()
        assert path.exists()
    with SelectedTransitionWorkspace(result, field, prop, cache_path=path) as restored:
        np.testing.assert_array_equal(restored.moments(first), a)
        np.testing.assert_array_equal(restored.moments(second), b)
    # Scientific identity checks also apply to journal-only archives.
    other = tmp_path/'other.npz'
    with SelectedTransitionWorkspace(result, field, prop, cache_path=other) as ws:
        ws.bare[0, 1] = np.ones((3, 3)); ws._pending_keys.add((0, 1)); ws.save()
        changed = SonicPropertyDerivatives(prop.first * 2, prop.second, prop.third)
        with pytest.raises(ValueError, match='cached transition'):
            SelectedTransitionWorkspace(result, field, changed, cache_path=other)


def test_worker_affinity_and_bounded_queues(monkeypatch):
    field, result, prop = case()
    pools = []
    seen = {}
    class Pool:
        def __init__(self, **kwargs):
            assert kwargs['max_workers'] == 1
            self.index = len(pools); pools.append(self); self.closed = False
        def submit(self, function, task):
            source, selected = task
            seen.setdefault(source, set()).add(self.index)
            future = Future()
            future.set_result((source, selected, np.ones((len(selected), 3, 3))))
            return future
        def shutdown(self, **kwargs):
            self.closed = True
    monkeypatch.setattr('matrix_trinity.spectroscopic_inference.ProcessPoolExecutor', Pool)
    with SelectedTransitionWorkspace(result, field, prop, workers=2,
                                     start_method='spawn', source_chunk_size=1) as workspace:
        workspace.moments(np.array([[0, 1], [0, 2], [1, 2], [1, 3]]))
        workspace.moments(np.array([[0, 3], [1, 4]]))
        assert all(len(workers) == 1 for workers in seen.values())
        assert len(set.union(*seen.values())) == 2
    assert all(pool.closed for pool in pools)


@pytest.mark.parametrize('method', ['spawn', 'fork'])
def test_real_parallel_and_serial_agree(method):
    import multiprocessing
    if method not in multiprocessing.get_all_start_methods():
        pytest.skip('start method unavailable')
    field, result, prop = case()
    pairs = np.array([[0, 1], [0, 2], [1, 3], [2, 4]])
    with SelectedTransitionWorkspace(result, field, prop) as serial:
        expected = serial.moments(pairs)
    with SelectedTransitionWorkspace(result, field, prop, workers=2, start_method=method,
                                     source_chunk_size=1) as parallel:
        np.testing.assert_allclose(parallel.moments(pairs), expected, atol=2e-14, rtol=2e-12)
        # Exercise persistent workers with an additional query.
        extra = np.array([[0, 3], [1, 4]])
        np.testing.assert_allclose(parallel.moments(extra), serial.moments(extra), atol=2e-14, rtol=2e-12)


def test_large_block_crosses_input_and_output_tiles():
    from threadpoolctl import threadpool_limits
    field, result, prop = case()
    n = 257
    result.states = tuple((i, 0) for i in range(n))
    indices = np.arange(n)
    # A Fourier basis has exact nonzero complex coefficients at every entry.
    u = np.exp(2j*np.pi*np.outer(indices, indices)/n)/np.sqrt(n)
    result.blocks = (dict(indices=indices, eigenvectors=u, basis_to_root=indices,
                          hamiltonian_cm=np.eye(n)),)
    workspace = SelectedTransitionWorkspace(result, field, prop)
    rng = np.random.default_rng(103)
    matrix = rng.normal(size=(n, n)) + 1j*rng.normal(size=(n, n))
    matrix = (matrix + matrix.conj().T)/2
    factors = np.arange(1, 10).reshape(3, 3)
    for i in range(n):
        for j in range(i, n):
            workspace.bare[i, j] = matrix[i, j]*factors
    pairs = np.array([(i, (i+128) % n) for i in range(n)])
    with threadpool_limits(limits=1):
        expected = (u.T @ matrix @ u.conj())[pairs[:, 0], pairs[:, 1]]
        actual = workspace.moments(pairs)
    np.testing.assert_allclose(actual, expected[:, None, None]*factors, atol=2e-13, rtol=2e-12)
