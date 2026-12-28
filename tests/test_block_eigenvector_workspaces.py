"""Bounded block workspaces retain maximum-overlap roots and complex phases."""
import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment
from matrix_trinity.resonance_completion import (
    _block_reference_overlap, _check_block_eigenvectors, merge_reference_blocks,
    _maximum_overlap_assignment,
)


@pytest.mark.parametrize('kind', ['unique', 'conflict', 'ties', 'random'])
@pytest.mark.parametrize('complex_weights', [False, True])
def test_exact_assignment_retains_dense_labels(kind, complex_weights, monkeypatch):
    import matrix_trinity.resonance_completion as module
    rng = np.random.default_rng(294)
    overlap = rng.normal(size=(17, 17))*.01
    if kind == 'unique':
        overlap[np.arange(17), rng.permutation(17)] = 1.
    elif kind == 'conflict':
        overlap[:2, 0] = 1.
    elif kind == 'ties':
        overlap[:] = 1.
    else:
        overlap = rng.normal(size=(17, 17))
    if complex_weights:
        overlap = overlap.astype(complex)*(1j if kind == 'ties' else np.exp(.37j))
    rows, columns = linear_sum_assignment(-abs(overlap)**2)
    expected = np.empty(17, int); expected[rows] = columns
    calls = []
    def checked_solver(cost):
        calls.append(True)
        np.testing.assert_array_equal(cost, -abs(overlap)**2)
        return linear_sum_assignment(cost)
    monkeypatch.setattr(module, 'linear_sum_assignment', checked_solver)
    np.testing.assert_array_equal(_maximum_overlap_assignment(overlap, panel_size=3), expected)
    assert bool(calls) == (kind != 'unique')


@pytest.mark.parametrize('complex_vectors', [False, True])
def test_block_overlap_matches_dense_saved_basis_with_unsorted_positions(complex_vectors):
    rng = np.random.default_rng(1021)
    vectors = rng.normal(size=(13, 13))
    if complex_vectors:
        vectors = vectors+1j*rng.normal(size=vectors.shape)
    old = np.eye(13, dtype=complex)
    blocks = []
    for positions in ([5, 1, 9, 0], [4, 7, 8, 11]):
        coefficients = rng.normal(size=(4, 4))+1j*rng.normal(size=(4, 4))
        old[np.ix_(positions, positions)] = coefficients
        blocks.append((positions, coefficients))
    actual = _block_reference_overlap(vectors, blocks, panel_size=3)
    np.testing.assert_allclose(actual, old.conj().T @ vectors, atol=1e-13, rtol=1e-13)


def test_every_eigenvector_and_gram_panel_is_checked():
    vectors = np.eye(19)
    assert _check_block_eigenvectors(np.eye(19), vectors, np.ones(19), panel_size=4) == 0
    bad_values = np.ones(19); bad_values[-1] += .01
    with pytest.raises(ValueError, match='eigenproblem'):
        _check_block_eigenvectors(np.eye(19), vectors, bad_values, panel_size=4)
    bad_basis = vectors.copy(); bad_basis[:, -1] *= 1.001
    with pytest.raises(AssertionError):
        _check_block_eigenvectors(np.eye(19), bad_basis, np.ones(19), panel_size=4)
    bad_basis[:, -1] = np.nan
    with pytest.raises((ValueError, AssertionError)):
        _check_block_eigenvectors(np.eye(19), bad_basis, np.ones(19), panel_size=4)


@pytest.mark.parametrize('complex_hamiltonian', [False, True])
def test_complete_merge_matches_independent_dense_alignment(complex_hamiltonian):
    rng = np.random.default_rng(194)
    n = 13; diagonal = np.arange(n, dtype=float)+100
    original_h = np.diag(diagonal).astype(complex)
    original_c = np.eye(n, dtype=complex)
    reference = dict(states=np.eye(n, dtype=int), frequencies_cm=np.ones(n),
        zero_point_cm=np.array(n/2), deperturbed_cm=diagonal.copy(),
        energies_cm=diagonal.copy(), block_count=np.array(2))
    for k, positions in enumerate(([5, 1, 9, 0], [4, 7, 8, 11])):
        h = rng.normal(size=(4, 4))*.03
        h = h+h.T+np.diag(diagonal[positions]); values, c = np.linalg.eigh(h)
        c = c.astype(complex)*np.exp(1j*rng.uniform(-np.pi, np.pi, 4))
        original_h[np.ix_(positions, positions)] = h
        original_c[np.ix_(positions, positions)] = c
        reference.update({f'indices_{k}':np.array(positions), f'h_{k}':h.astype(complex), f'c_{k}':c})
        reference['deperturbed_cm'][positions] = h.diagonal()
        reference['energies_cm'][positions] = values
    edges = [(5, 4, .17j if complex_hamiltonian else .17)]
    edges += [(5, j, .04) for j in (2, 3, 6, 10, 12)]
    h = original_h.copy()
    for i, j, value in edges:
        h[i, j] = value; h[j, i] = np.conjugate(value)
    values, vectors = np.linalg.eigh(h if complex_hamiltonian else h.real)
    rows, columns = linear_sum_assignment(-abs(original_c.conj().T @ vectors)**2)
    assignment = np.empty(n, int); assignment[rows] = columns
    expected = vectors[:, assignment].astype(complex)
    expected *= np.exp(-1j*np.angle(np.diag(original_c.conj().T @ expected)))
    updated, report, _ = merge_reference_blocks(reference, edges)
    np.testing.assert_allclose(updated['energies_cm'], values[assignment], atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(updated['c_0'], expected, atol=1e-12, rtol=1e-12)
    np.testing.assert_array_equal(updated['h_0'], h)
    np.testing.assert_array_equal(updated['deperturbed_cm'], reference['deperturbed_cm'])
    assert report['maximum_eigenproblem_residual_cm'] < 1e-10
    np.testing.assert_allclose(updated['c_0'].conj().T @ updated['c_0'], np.eye(n), atol=2e-12)
