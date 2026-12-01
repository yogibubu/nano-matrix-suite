import numpy as np
import pytest

from matrix_trinity import solve_contracted_matrix_dmrg


@pytest.mark.parametrize(("implicit", "early"), [(False, False), (True, False), (True, True)])
def test_contracted_dmrg_targets_interior_eigenpair(implicit, early):
    dimensions = (2, 3, 3)
    rng = np.random.default_rng(97)
    perturbation = rng.normal(scale=0.03, size=(18, 18))
    h = np.diag(np.arange(18, dtype=float)) + (perturbation + perturbation.T) / 2
    center = 7.1
    shifted = h - center * np.eye(len(h))
    guess = np.eye(len(h))[7]
    result = solve_contracted_matrix_dmrg(
        h,
        guess,
        dimensions,
        objective=shifted if implicit else shifted @ shifted,
        square_shifted=implicit,
        check_during_sweep=early,
        maximum_bond=3,
        residual_tolerance=1e-9,
        local_tolerance=1e-10,
    )
    exact, vectors = np.linalg.eigh(h)
    assert result.residual_cm < 1e-9
    assert result.energy_cm == pytest.approx(exact[7], abs=1e-9)
    assert abs(vectors[:, 7] @ result.coefficients) ** 2 > 1 - 1e-12
    assert result.maximum_bond == 3


def test_shift_invert_reuses_full_projection_and_qualifies_truncated_projection():
    from matrix_trinity import solve_shift_invert_contracted_dmrg

    dimensions = (2, 3, 3)
    seed = np.random.default_rng(34).normal(size=18)
    transform = np.random.default_rng(90).normal(size=(18, 18))
    h = np.diag(np.arange(18, dtype=float)) + 0.01 * (transform + transform.T)
    expected, exact = np.linalg.eigh(h)
    full = solve_shift_invert_contracted_dmrg(h, seed, dimensions, 7.25, maximum_bond=3)
    assert full.energy_cm == pytest.approx(expected[7], abs=1e-9)
    assert full.residual_cm < 1e-7
    assert abs(exact[:, 7] @ full.coefficients) ** 2 > 1 - 1e-12
    assert full.sweeps == 1

    # A diagonal modal Hamiltonian can also reach its target in a
    # strictly contracted exterior space.
    diagonal = np.diag(np.arange(18, dtype=float))
    product = np.eye(18)[7] + 1e-3 * np.eye(18)[6]
    small = solve_shift_invert_contracted_dmrg(diagonal, product, dimensions, 7.25, maximum_bond=1)
    assert small.maximum_bond == 1
    assert small.energy_cm == pytest.approx(7.0, abs=1e-9)
    assert small.residual_cm < 1e-7


def test_shift_invert_mixed_blocks_use_original_hamiltonian():
    from matrix_trinity import solve_shift_invert_contracted_dmrg

    rng = np.random.default_rng(73)
    h = np.diag(15000.0 + np.arange(18, dtype=float))
    for indices in (np.arange(0, 18, 2), np.arange(1, 18, 2)):
        perturbation = rng.normal(scale=0.02, size=(9, 9))
        h[np.ix_(indices, indices)] += (perturbation + perturbation.T) / 2
    h[6, 7] = h[7, 6] = 1e-6
    energy, vectors = np.linalg.eigh(h)
    result = solve_shift_invert_contracted_dmrg(
        h, np.eye(18)[6], (2, 3, 3), 15007.2,
        maximum_bond=3, factor_precision="mixed", block_tolerance=1e-3,
    )
    assert result.energy_cm == pytest.approx(energy[7], abs=1e-8, rel=0)
    assert result.residual_cm == pytest.approx(
        np.linalg.norm(h @ result.coefficients - result.energy_cm * result.coefficients)
    )
    assert result.residual_cm < 1e-5
    assert abs(vectors[:, 7] @ result.coefficients) ** 2 > 1 - 1e-10


@pytest.mark.parametrize("left", [False, True])
def test_one_site_projection_matches_dense_isometry(left):
    from matrix_trinity.contracted_matrix_dmrg import _one_site_projection

    rng = np.random.default_rng(27)
    a, b, rank = 6, 8, 5
    raw = rng.normal(size=(a * b, a * b))
    h = (raw + raw.T) / 2
    site = b if left else a
    q, _ = np.linalg.qr(rng.normal(size=(site, rank)))
    embed = np.kron(np.eye(a), q) if left else np.kron(q, np.eye(b))
    actual = _one_site_projection(h, (a, b), q, left, 11.0, np.float64)
    assert actual == pytest.approx(embed.T @ h @ embed - 11 * np.eye(embed.shape[1]))


def test_one_site_dmrg_qualifies_with_a_strict_bond_cap():
    from matrix_trinity import solve_one_site_contracted_dmrg

    h = np.diag(np.arange(24, dtype=float))
    result = solve_one_site_contracted_dmrg(
        h, np.eye(24)[10], (4, 6), 10.2, maximum_bond=1,
    )
    assert result.residual_cm < 1e-10
    assert result.energy_cm == pytest.approx(10.0, abs=1e-9)
    assert result.maximum_bond == 1
    with pytest.raises(ValueError, match="strictly compress"):
        solve_one_site_contracted_dmrg(h, np.eye(24)[10], (4, 6), 10.2, maximum_bond=4)


def test_sparse_block_mpo_matches_dense_contractions():
    from scipy.sparse import csr_matrix

    from matrix_trinity import SparseBlockMPO, solve_one_site_contracted_dmrg
    from matrix_trinity.contracted_matrix_dmrg import _one_site_projection

    rng = np.random.default_rng(14)
    a, b = 4, 35
    raw = rng.normal(size=(a * b, a * b))
    h = (raw + raw.T) / 2
    blocks = h.reshape(a, b, a, b)
    mpo = SparseBlockMPO(
        (a, b), {(i, j): csr_matrix(blocks[i, :, j, :]) for i in range(a) for j in range(i + 1)}
    )
    x = rng.normal(size=(a * b, 2))
    indices = rng.choice(a * b, 32, replace=False)
    assert mpo @ x == pytest.approx(h @ x)
    assert mpo.diagonal() == pytest.approx(h.diagonal())
    assert mpo.principal(indices) == pytest.approx(h[np.ix_(indices, indices)])
    for left in (True, False):
        q, _ = np.linalg.qr(rng.normal(size=(b if left else a, 3)))
        projected = mpo.project_one_site(q, left, 5.1, np.float64)
        expected = _one_site_projection(h, (a, b), q, left, 5.1, np.float64)
        assert projected == pytest.approx(expected)

    diagonal = csr_matrix(np.diag(np.arange(b, dtype=float)))
    diagonal_mpo = SparseBlockMPO(
        (a, b), {(i, i): diagonal + i * b * csr_matrix(np.eye(b)) for i in range(a)}
    )
    state = solve_one_site_contracted_dmrg(
        diagonal_mpo, np.eye(a * b)[10], (a, b), 10.1, maximum_bond=1,
    )
    assert state.energy_cm == pytest.approx(10.0)
    assert state.residual_cm < 1e-9


def test_iterative_mpo_dmrg_uses_only_mpo_actions(monkeypatch):
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import splu

    from matrix_trinity import SparseBlockMPO, solve_iterative_mpo_dmrg

    h = np.diag(np.arange(24, dtype=float))
    h[7, 8] = h[8, 7] = 0.04
    blocks = h.reshape(4, 6, 4, 6)
    mpo = SparseBlockMPO(
        (4, 6), {(i, j): csr_matrix(blocks[i, :, j, :]) for i in range(4) for j in range(i + 1)}
    )
    shift = 8.05
    indices = [8, 1, 7]
    assert mpo.shifted_sparse(shift, indices=indices).toarray() == pytest.approx(
        h[np.ix_(indices, indices)] - shift * np.eye(3)
    )
    assert mpo.shifted_sparse(shift, relative_threshold=1.0)[7, 8] == 0.0
    factor = splu(mpo.shifted_sparse(shift))

    def no_projection(*args, **kwargs):
        pytest.fail("An iterative update must not build a local dense matrix")

    monkeypatch.setattr(mpo, "project_one_site", no_projection)
    initial = np.eye(24)[8] + 0.1 * np.eye(24)[7]
    result = solve_iterative_mpo_dmrg(
        mpo, initial, shift, maximum_bond=1, preconditioner=factor.solve,
        residual_tolerance=1e-7, linear_tolerance=1e-10, inverse_iterations=8,
    )
    assert result.energy_cm == pytest.approx(np.linalg.eigvalsh(h)[8], abs=1e-9)
    assert result.residual_cm < 1e-7
    assert result.mpo_actions > result.linear_solves >= 1


def test_iterative_mpo_settings_use_input_schmidt_rank_without_solving(monkeypatch):
    from scipy.sparse import csr_matrix

    from matrix_trinity import SparseBlockMPO, choose_iterative_mpo_settings

    block = csr_matrix(np.diag(np.arange(6, dtype=float)))
    mpo = SparseBlockMPO((4, 6), {(i, i): block for i in range(4)})

    def no_projection(*args, **kwargs):
        pytest.fail("Setting selection must not run a local solve")

    monkeypatch.setattr(mpo, "project_one_site", no_projection)
    seed = np.zeros((4, 6))
    seed[0, 0] = 1.0
    seed[1, 1] = 0.2
    seed[2, 2] = 1e-9
    settings = choose_iterative_mpo_settings(mpo, seed.ravel(), 2.0)
    assert settings.maximum_bond == 2
    assert settings.relative_cutoff == 0.005
    assert settings.estimated_neighbors == 0
