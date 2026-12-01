"""Real-canonical C3v polyads and post-calculation circular conversion."""

from math import sqrt

import numpy as np

from benchmarks.trinity_esalci_nh3_b3lyp.compare import _fock_action, _project_polyads
from matrix_trinity.curvilinear_vpt2 import SonicGVPT2Result


def test_real_canonical_projection_restores_e_doublets_before_polar_rotation() -> None:
    states = ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2))
    one = np.array(((1000.3, 0.2), (0.2, 999.7)))
    two = np.array(((2015.0, 0.1, 6.0), (0.1, 2004.0, -0.2),
                    (6.0, -0.2, 2013.0)))
    blocks = tuple(
        dict(indices=indices, hamiltonian_cm=matrix,
             eigenvalues_cm=np.linalg.eigvalsh(matrix),
             eigenvectors=np.linalg.eigh(matrix)[1])
        for indices, matrix in (((1, 2), one), ((3, 4, 5), two))
    )
    result = SonicGVPT2Result(
        frequencies_cm=np.array((1000.0, 1000.0)), states=states,
        deperturbed_cm=np.array((0.0, 1000.3, 999.7, 2015.0, 2004.0, 2013.0)),
        energies_cm=np.array((0.0, *np.linalg.eigvalsh(one), *np.linalg.eigvalsh(two))),
        fundamentals_cm=np.linalg.eigvalsh(one), resonances=(), blocks=blocks,
        zero_point_cm=1000.0, report="",
    )
    angle = 2 * np.pi / 3
    rotation = np.array(((np.cos(angle), -np.sin(angle)),
                         (np.sin(angle), np.cos(angle))))
    reflection = np.diag((1.0, -1.0))
    projected, closure, invariance = _project_polyads(result, rotation, reflection)
    assert closure < 1e-12
    assert invariance < 1e-10
    np.testing.assert_allclose(projected.fundamentals_cm[0],
                               projected.fundamentals_cm[1], atol=1e-10)
    two_roots = np.asarray(projected.blocks[1]["eigenvalues_cm"])
    assert min(abs(two_roots[1] - two_roots[0]), abs(two_roots[2] - two_roots[1])) < 1e-10

    canonical = np.asarray(projected.blocks[1]["hamiltonian_cm"])
    polar = np.array(((0.5, 1 / sqrt(2), 0.5),
                      (1j / sqrt(2), 0.0, -1j / sqrt(2)),
                      (-0.5, 1 / sqrt(2), -0.5)))
    np.testing.assert_allclose(polar.conj().T @ polar, np.eye(3), atol=1e-12)
    transformed = polar.conj().T @ canonical @ polar
    np.testing.assert_allclose(np.linalg.eigvalsh(transformed),
                               np.linalg.eigvalsh(canonical), atol=1e-10)
    fock = _fock_action(rotation, states)
    np.testing.assert_allclose(fock.T @ fock, np.eye(len(states)), atol=1e-12)
