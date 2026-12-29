import numpy as np
import pytest

from matrix_cypher.structural import conformer_rmsd, reduce_structural_ensemble


def _tetrahedron() -> np.ndarray:
    a, b, c = np.array([1, 0, 0.0]), np.array([0.5, 0.8660254, 0]), np.array([0.5, 0.2886751, 0.8164966])
    return 2.9 * np.array(
        [i * a + j * b + k * c for i in range(4) for j in range(4 - i) for k in range(4 - i - j)]
    )


def _scrambled(x, rng, mirror=False):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.linalg.det(q))
    y = x[rng.permutation(len(x))] @ q.T + rng.normal(size=3)
    return y * np.array([1, 1, -1.0]) if mirror else y


def _rmsd(x, y):
    n = len(x)
    return conformer_rmsd(
        {"atoms": ["Ag"] * n, "coordinates_angstrom": x},
        {"atoms": ["Ag"] * n, "coordinates_angstrom": y},
        atom_indices=range(1, n + 1),
        equivalent_atom_groups=[list(range(1, n + 1))],
    )


@pytest.mark.parametrize("noise", [0.0, 0.05, 0.3])
@pytest.mark.parametrize("mirror", [False, True])
def test_relabelled_rotated_cluster_is_the_same(noise, mirror):
    rng = np.random.default_rng(3)
    for _ in range(10):
        x = _tetrahedron() + rng.normal(scale=noise, size=(20, 3))
        assert _rmsd(x, _scrambled(x, rng, mirror)) < 1e-6


def test_small_distortion_and_different_isomer_are_distinguished():
    rng = np.random.default_rng(5)
    x = _tetrahedron()
    close = _scrambled(x + rng.normal(scale=0.03, size=x.shape), rng)
    assert _rmsd(x, close) < 0.1
    moved = x.copy()
    moved[0] = moved[-1] + np.array([0, 0, 2.8])
    assert _rmsd(x, _scrambled(moved, rng)) > 0.35
    reduced = reduce_structural_ensemble(
        ["Ag"] * 20,
        np.array([x, _scrambled(x, rng), moved]),
        [0.0, 0.0, 1.0],
        equivalent_atom_groups=[list(range(1, 21))],
    )
    assert reduced
