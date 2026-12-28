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


def mendolicchio_fixture():
    from matrix_gf.harmonic import CM_PER_HARTREE
    from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
    from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input

    frequencies = np.array([500., 530., 560., 591., 1510., 1723.])
    gamma = np.sqrt(frequencies * CM_PER_HARTREE) / HESSIAN_EIGENVALUE_TO_CM
    metric_scale = HESSIAN_EIGENVALUE_TO_CM**2 / CM_PER_HARTREE
    f2 = np.diag((frequencies / HESSIAN_EIGENVALUE_TO_CM)**2)
    f3 = np.zeros((6,)*3)
    f4 = np.zeros((6,)*4)
    g1 = np.zeros_like(f3)
    g2 = np.zeros_like(f4)
    for indices, value in (((0, 0, 0), 30.), ((0, 0, 4), 50.)):
        for idx in set(permutations(indices)):
            f3[idx] = value * np.prod(gamma[list(idx)]) / CM_PER_HARTREE
    for idx in set(permutations((0, 0, 0, 4))):
        f4[idx] = 96. * np.prod(gamma[list(idx)]) / CM_PER_HARTREE
    for i, j, k, value in ((0, 0, 0, 40.), (0, 4, 0, 24.), (4, 0, 0, 24.)):
        g1[i, j, k] = value * gamma[k] / (metric_scale * gamma[i] * gamma[j])
    for left, right, value in (((0, 1), (2, 2), 32.), ((0, 3), (1, 2), 20.)):
        for i, j in set(permutations(left)):
            for k, l in set(permutations(right)):
                g2[i, j, k, l] = (value * gamma[k] * gamma[l]
                                  / (metric_scale * gamma[i] * gamma[j]))
    return SonicVPT2Input(f2, f3, f4, np.eye(6), g1, g2, 0.,
                          quartic_coverage="semidiagonal")


def test_gdv_curvilinear_darling_dennison():
    from matrix_trinity.curvilinear_vpt2 import solve_sonic_gvpt2
    from matrix_trinity.gvpt2_operator import GVPT2EffectiveOperator

    field = mendolicchio_fixture()
    operator = GVPT2EffectiveOperator(
        field, resonance_policy="auto", allow_missing_quartic_dd=True,
    )

    def occupation(modes):
        return tuple(modes.count(i) for i in range(1, 7))

    pairs = (
        ((1,), (2,), "1-1", 4.),
        ((1, 4), (2, 3), "2-2", -5.),
        ((5,), (1, 1, 1), "1-3", 12.335562435805),
        ((1, 3), (2, 3), "1-1", 12.),
        ((1, 3, 3), (2, 3, 3), "1-1", 20.),
    )
    for left, right, kind, expected in pairs:
        left, right = occupation(left), occupation(right)
        np.testing.assert_allclose(operator.dd_coupling(left, right, kind),
                                   expected, rtol=0, atol=1e-10)
    mixed = frozenset((occupation((1, 4)), occupation((2, 3))))
    for threshold, decision in ((3., "accepted"), (6., "coupling test")):
        result = solve_sonic_gvpt2(
            field, allow_missing_quartic_dd=True, dd_coupling_threshold_cm=threshold,
        )
        edge = next(row for row in result.resonances
                    if frozenset((result.states[row["i"]], result.states[row["j"]])) == mixed)
        assert edge["decision"] == decision
        assert edge["partial_quartic"]


def test_auto_polyad_does_not_restore_subthreshold_edge():
    from dataclasses import replace
    from matrix_gf.harmonic import CM_PER_HARTREE
    from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
    from matrix_trinity.curvilinear_vpt2 import solve_sonic_gvpt2

    field = mendolicchio_fixture()
    frequencies = np.sqrt(field.harmonic_sonic.diagonal()) * HESSIAN_EIGENVALUE_TO_CM
    gamma = np.sqrt(frequencies * CM_PER_HARTREE) / HESSIAN_EIGENVALUE_TO_CM
    metric_scale = HESSIAN_EIGENVALUE_TO_CM**2 / CM_PER_HARTREE
    g2 = np.zeros_like(field.metric_second_sonic)
    for i, j, coupling in ((0, 1, 4.), (1, 2, 4.), (0, 2, 1.)):
        g2[i, j, 4, 4] = g2[j, i, 4, 4] = (
            8*coupling * gamma[4]**2 / (metric_scale * gamma[i] * gamma[j])
        )
    field = replace(field, cubic_sonic=np.zeros_like(field.cubic_sonic),
                    quartic_sonic=np.zeros_like(field.quartic_sonic),
                    metric_first_sonic=np.zeros_like(field.metric_first_sonic),
                    metric_second_sonic=g2)
    fundamentals = tuple(tuple(int(i == j) for j in range(6)) for i in range(6))
    result = solve_sonic_gvpt2(field, candidate_states=((0,)*6, *fundamentals))
    assert len(result.blocks) == 1
    block = result.blocks[0]
    positions = [result.states[i].index(1) for i in block["indices"]]
    by_mode = np.argsort(positions)
    matrix = block["hamiltonian_cm"][np.ix_(by_mode, by_mode)]
    np.testing.assert_allclose(matrix[np.triu_indices(3, 1)], (4., 0., 4.),
                               rtol=0, atol=1e-10)
