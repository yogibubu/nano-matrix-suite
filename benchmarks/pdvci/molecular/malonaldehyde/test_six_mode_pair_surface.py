"""Check that the mean-field transformation preserves the full Hamiltonian."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from six_mode_pair_surface import vscf_pair_modals
from six_mode_pair_vci import occupations, pair_matrix


def test_vscf_residual_pair_representation_is_exact_in_full_modal_space():
    one_a = np.array([[6.0, -1.2, 0.1], [-1.2, 8.0, -0.7], [0.1, -0.7, 11.0]])
    one_b = np.array([[5.0, -0.8, 0.2], [-0.8, 7.0, -0.5], [0.2, -0.5, 10.0]])
    potential = np.array([[0.3, 0.6, 0.1], [0.7, -0.2, 0.4], [0.2, 0.5, -0.1]])
    levels, modals, residual, constant, _iterations = vscf_pair_modals(
        [one_a, one_b], {(0, 1): potential}, 3,
    )
    states = occupations(2, 4)
    states = states[(states[:, 0] < 3) & (states[:, 1] < 3)]
    integral = np.einsum(
        "xa,xb,xy,yc,yd->abcd", modals[0], modals[0], residual[0, 1],
        modals[1], modals[1], optimize=True,
    )
    transformed = np.diag(
        levels[0][states[:, 0]] + levels[1][states[:, 1]] - constant,
    ) + pair_matrix(states, (0, 1), integral)
    direct = np.kron(one_a, np.eye(3)) + np.kron(np.eye(3), one_b)
    direct += np.diag(potential.ravel())
    np.testing.assert_allclose(
        np.linalg.eigvalsh(transformed), np.linalg.eigvalsh(direct),
        rtol=0, atol=1e-10,
    )
