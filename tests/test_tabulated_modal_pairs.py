import itertools
import numpy as np
import pytest
from matrix_pdvci.tabulated_pairs import project_modal_pairs, sampled_product_values, project_sampled_residual


def test_selected_pairs_agree_with_primitive_kronecker_projection():
    rng = np.random.default_rng(5631); n = 3; size = 3
    one = rng.normal(size=(n, size, size)); one += one.transpose(0, 2, 1)
    supports = np.array([(0, 1), (1, 2)])
    pairs = rng.normal(size=(2, size, size, size, size))
    pairs += pairs.transpose(0, 2, 1, 4, 3)
    rows = np.array([r for r in itertools.product(range(size), repeat=n) if sum(r) <= 3])
    actual = project_modal_pairs(one, supports, pairs, rows, constant=.7)
    expected = np.zeros_like(actual)
    for a, left in enumerate(rows):
        for b, right in enumerate(rows):
            if np.array_equal(left, right): expected[a, b] += .7
            for i in range(n):
                if all(left[j] == right[j] for j in range(n) if j != i):
                    expected[a, b] += one[i, left[i], right[i]]
            for k, (i, j) in enumerate(supports):
                if all(left[t] == right[t] for t in range(n) if t not in (i, j)):
                    expected[a, b] += pairs[k, left[i], right[i], left[j], right[j]]
    assert actual == pytest.approx(expected, abs=1e-12)


def test_sampled_full_residual_has_exact_exhaustive_grid_limit():
    rng = np.random.default_rng(562)
    modals = np.array([np.linalg.qr(rng.normal(size=(4, 3)))[0] for _ in range(2)])
    rows = np.array(list(itertools.product(range(3), repeat=2)))
    ids = np.array(list(itertools.product(range(4), repeat=2)))
    proposal = np.full((2, 4), .25)
    b = sampled_product_values(modals, rows, ids, proposal)
    assert b.T@b/len(ids) == pytest.approx(np.eye(9), abs=1e-12)
    v = rng.normal(size=16)
    primitive = np.kron(modals[0], modals[1])
    assert b.T@(v[:, None]*b)/len(ids) == pytest.approx(primitive.T@(v[:, None]*primitive), abs=1e-12)


def test_residual_constant_is_exact_even_when_sampled_gram_is_not_identity():
    rng = np.random.default_rng(8172)
    modals = np.array([np.linalg.qr(rng.normal(size=(5, 3)))[0] for _ in range(2)])
    rows = np.array(list(itertools.product(range(3), repeat=2)))
    ids = np.array([[0, 2], [4, 1], [2, 3]])
    p = np.full((2, 5), .2)
    result, gram = project_sampled_residual(modals, rows, ids, p, np.full(len(ids), 5.2), constant_control=5.2)
    np.testing.assert_array_equal(result, np.eye(len(rows))*5.2)
    assert not np.allclose(gram, 1.)


def test_residual_control_has_same_exhaustive_grid_limit():
    rng = np.random.default_rng(8173)
    modals = np.array([np.linalg.qr(rng.normal(size=(4, 3)))[0] for _ in range(2)])
    rows = np.array(list(itertools.product(range(3), repeat=2)))
    ids = np.array(list(itertools.product(range(4), repeat=2)))
    p = np.full((2, 4), .25); v = rng.normal(size=len(ids))
    left, _ = project_sampled_residual(modals, rows, ids, p, v)
    right, _ = project_sampled_residual(modals, rows, ids, p, v, constant_control=3.7)
    np.testing.assert_allclose(left, right, atol=1e-12, rtol=1e-12)
    with pytest.raises(MemoryError):
        project_sampled_residual(modals, rows, ids, p, v, maximum_workspace_bytes=1)


def test_joint_modal_mixture_exact_weighted_grid_and_bounded_rows():
    from matrix_pdvci.tabulated_pairs import modal_mixture_product_values
    rng = np.random.default_rng(8174)
    modals = np.array([np.linalg.qr(rng.normal(size=(4, 3)))[0] for _ in range(2)])
    rows = np.array([[0, 0], [1, 0], [0, 2], [2, 1]])
    ids = np.array(list(itertools.product(range(4), repeat=2)))
    primitive = np.array([[np.prod([modals[i, q[i], row[i]] for i in range(2)])
                           for row in rows] for q in ids])
    mixture = np.mean(primitive**2, axis=1)
    b = modal_mixture_product_values(modals, rows, ids, np.full((2, 4), .25))
    np.testing.assert_allclose(np.sum(b*b, axis=1), len(rows), atol=1e-12)
    np.testing.assert_allclose(b.T@(mixture[:, None]*b), np.eye(len(rows)), atol=1e-12)
    v = rng.normal(size=len(ids))
    np.testing.assert_allclose(b.T@((mixture*v)[:, None]*b),
                               primitive.T@(v[:, None]*primitive), atol=1e-12)
    p = np.array([[.1, .2, .3, .4], [.4, .3, .2, .1]])
    np.testing.assert_allclose(modal_mixture_product_values(modals, rows, ids, p), b, atol=1e-12)


def test_joint_modal_mixture_draws_components_and_handles_exact_nodes():
    from matrix_pdvci.tabulated_pairs import modal_mixture_indices, modal_mixture_product_values
    u = np.array([np.eye(3), np.eye(3)])
    rows = np.array([[0, 2], [1, 0], [2, 1]])
    draws = np.array([[.1, .1, .5], [.5, 0., .9], [.9, .99, 0.]])
    ids = modal_mixture_indices(u, rows, draws)
    np.testing.assert_array_equal(ids, rows)
    b = modal_mixture_product_values(u, rows, ids, np.full((2, 3), 1/3))
    np.testing.assert_allclose(b, np.eye(3)*np.sqrt(3))
    v, gram = project_sampled_residual(u, rows, ids, np.full((2, 3), 1/3),
        np.array([1., 2., 3.]), joint_modal_mixture=True)
    np.testing.assert_allclose(v, np.diag([1., 2., 3.]))
    np.testing.assert_allclose(gram, 1.)
    with pytest.raises(ValueError):
        modal_mixture_product_values(u, rows, np.array([[0, 0]]), np.full((2, 3), 1/3))
    with pytest.raises(ValueError):
        modal_mixture_indices(u, rows, np.ones((1, 3)))


def test_parallel_modal_products_match_serial_without_extra_approximations():
    rng = np.random.default_rng(8178)
    u = np.array([np.linalg.qr(rng.normal(size=(4, 3)))[0] for _ in range(3)])
    rows = np.array(list(itertools.product(range(3), repeat=3)))
    ids = np.array(list(itertools.product(range(4), repeat=3)))
    p = np.full((3, 4), .25)
    serial = sampled_product_values(u, rows, ids, p)
    parallel = sampled_product_values(u, rows, ids, p, workers=2)
    np.testing.assert_array_equal(parallel, serial)
    with pytest.raises(ValueError):
        sampled_product_values(u, rows, ids, p, workers=33)


def test_streamed_residual_retains_exact_unbatched_projection():
    rng = np.random.default_rng(8179)
    u = np.array([np.linalg.qr(rng.normal(size=(4, 3)))[0] for _ in range(3)])
    rows = np.array(list(itertools.product(range(3), repeat=3)))
    ids = np.array(list(itertools.product(range(4), repeat=3)))
    p = np.full((3, 4), .25); v = rng.normal(size=len(ids))
    for mixture in (False, True):
        actual, gram = project_sampled_residual(u, rows, ids, p, v, constant_control=.3,
            joint_modal_mixture=mixture, workers=2, sample_batch_size=7)
        expected, original_gram = project_sampled_residual(u, rows, ids, p, v, constant_control=.3,
            joint_modal_mixture=mixture)
        np.testing.assert_allclose(actual, expected, atol=1e-12)
        np.testing.assert_allclose(gram, original_gram, atol=1e-12)
