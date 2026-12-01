"""Direct curvilinear DD vertices against Mendolicchio's effective tensors."""

from itertools import permutations

import numpy as np

from matrix_trinity.curvilinear_vpt2 import _quartic_couplings


def test_four_distinct_mode_dd_22_and_13_metric_signs() -> None:
    n = 4
    f4 = np.zeros((n,) * 4)
    g2 = np.zeros((n,) * 4)
    for indices in set(permutations(range(n))):
        f4[indices] = 12.0
    pair_values = (
        ((0, 1), (2, 3), 2.0),
        ((2, 3), (0, 1), 3.0),
        ((0, 2), (1, 3), 5.0),
        ((1, 3), (0, 2), 7.0),
        ((0, 3), (1, 2), 11.0),
        ((1, 2), (0, 3), 13.0),
    )
    for left, right, value in pair_values:
        for i, j in set(permutations(left)):
            for k, l in set(permutations(right)):
                g2[i, j, k, l] = value

    eta_22 = 12 - 2 - 3 + 5 + 7 + 11 + 13
    eta_13 = 12 + 2 + 5 + 11 - 13 - 7 - 3
    np.testing.assert_allclose(
        _quartic_couplings((0, 0, 1, 1), f4, g2)[(1, 1, 0, 0)],
        eta_22 / 4,
    )
    np.testing.assert_allclose(
        _quartic_couplings((0, 1, 1, 1), f4, g2)[(1, 0, 0, 0)],
        eta_13 / 4,
    )
