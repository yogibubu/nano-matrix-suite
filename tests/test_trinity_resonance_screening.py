"""Independent controls of the intensity-aware resonance decisions."""

from itertools import permutations
from types import SimpleNamespace

import numpy as np
import pytest

from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from matrix_trinity import SonicVPT2Input, solve_sonic_gvpt2, solve_sonic_gvpt2_adaptive
from matrix_trinity.curvilinear_vpt2 import (
    _SelectedOperatorEvaluator, _cubic_couplings, _resonance_neighbors,
)
from matrix_trinity.gvpt2_spectroscopy import _direct_polyad_exclusions
from matrix_trinity.resonance_screening import (
    IntensityResonanceCriteria, directed_cubic_numerators, pair_decision,
)


def _field(omega, f3, f4, g1=None, g2=None):
    omega = np.array(omega)
    n = len(omega)
    gamma = np.sqrt(omega * CM_PER_HARTREE) / HESSIAN_EIGENVALUE_TO_CM
    scale = HESSIAN_EIGENVALUE_TO_CM**2 / CM_PER_HARTREE
    g1 = np.zeros_like(f3) if g1 is None else g1
    g2 = np.zeros_like(f4) if g2 is None else g2
    return SonicVPT2Input(
        np.diag((omega / HESSIAN_EIGENVALUE_TO_CM)**2),
        np.einsum("ijk,i,j,k->ijk", f3, gamma, gamma, gamma) / CM_PER_HARTREE,
        np.einsum("ijkl,i,j,k,l->ijkl", f4, gamma, gamma, gamma, gamma) / CM_PER_HARTREE,
        np.eye(n),
        np.einsum("ijk,k,i,j->ijk", g1, gamma, 1 / gamma, 1 / gamma) / scale,
        np.einsum("ijkl,k,l,i,j->ijkl", g2, gamma, gamma, 1 / gamma, 1 / gamma) / scale,
        0.0,
    )


def _decision(kind, gap, coupling, numerators=None):
    return pair_decision(
        kind=kind, gap_cm=gap, coupling_cm=coupling, numerators_cm=numerators,
        criteria=IntensityResonanceCriteria(), denominator_tolerance_cm=1e-9,
        numerical_zero_cm=1e-12)


@pytest.mark.parametrize("gap,coupling", ((100., 4.), (0.1, 2.), (10., 5.), (1e5, 0.1)))
def test_exact_pair_energy_score_and_martin_limit(gap, coupling):
    result = _decision("1-2", gap, coupling)
    roots = np.linalg.eigvalsh([[0., coupling], [coupling, gap]])
    shift = -roots[0]
    assert result["pair_shift_cm"] == pytest.approx(shift, rel=1e-12)
    assert result["energy_score_cm"] == pytest.approx(shift**2 / gap, rel=1e-12)
    if coupling / gap < 1e-4:
        assert result["energy_score_cm"] == pytest.approx(coupling**4 / gap**3, rel=1e-8)


def test_zero_and_near_degenerate_pairs_are_distinguished():
    assert _decision("1-2", 0., 0.)["decision"] != "accepted"
    selected = _decision("1-1", 0., 1e-5, (1e-5, 1e-5))
    assert selected["coefficient_pole"]
    assert selected["decision"] == "accepted"
    assert selected["coefficient_max"] is None
    assert selected["pair_shift_cm"] == pytest.approx(1e-5)


def test_directed_coefficient_recovers_yang_bloino_equation_19():
    """Explicit printed Cartesian Eq. 19, with zero Coriolis, versus operators."""
    rng = np.random.default_rng(712)
    omega = np.array((900., 951., 1435.))
    f3 = rng.normal(size=(3,) * 3) * 100
    f3 = sum(f3.transpose(p) for p in permutations(range(3))) / 6
    f4 = rng.normal(size=(3,) * 4) * 20
    f4 = sum(f4.transpose(p) for p in permutations(range(4))) / 24
    g1, g2 = np.zeros_like(f3), np.zeros_like(f4)
    op = _SelectedOperatorEvaluator(f3, f4, g1, g2)
    for i, j in ((0, 1), (1, 0), (0, 2)):
        a = tuple(int(k == i) for k in range(3))
        b = tuple(int(k == j) for k in range(3))
        forward, _reverse = directed_cubic_numerators(
            a, b, omega, _cubic_couplings(a, f3, g1, 0.),
            _cubic_couplings(b, f3, g1, 0.), lambda *args: False,
            denominator_tolerance_cm=1e-9)
        delta = omega[i] - omega[j]
        observed = (op.element(a, b, order=4) + forward) / delta
        expected = sum(f4[i, j, k, k] / (8 * delta) for k in range(3))
        for k in range(3):
            for ell in range(3):
                expected += f3[i, k, k] * f3[j, ell, ell] / 32 * (
                    -1 / (delta * omega[j]) + 1 / (delta * omega[i]))
                expected += f3[i, k, ell] * f3[j, k, ell] / 16 * (
                    -1 / (delta * (omega[j] + omega[k] + omega[ell]))
                    + 1 / (delta * (omega[i] - omega[k] - omega[ell])))
                expected += f3[i, j, ell] * f3[k, k, ell] / 16 * (
                    -1 / (delta * omega[ell])
                    + 1 / (delta * (omega[i] - omega[j] - omega[ell])))
        assert observed == pytest.approx(expected, abs=2e-13)


def test_directed_coefficients_cannot_be_replaced_by_symmetric_coupling_over_gap():
    a, b, t = (1, 0, 0), (0, 1, 0), (0, 0, 2)
    forward, reverse = directed_cubic_numerators(
        a, b, np.array((1000., 1001., 700.)), {t: 400.}, {t: 399.},
        lambda *args: False, denominator_tolerance_cm=1e-9)
    # A quartic contribution cancels the Hermitian mean, not either C2.
    quartic = -(forward + reverse) / 2
    assert quartic + (forward + reverse) / 2 == 0
    result = _decision("1-1", 1., 0., (quartic + forward, quartic + reverse))
    assert not result["energy_selected"]
    assert result["coefficient_selected"]
    assert result["coefficient_max"] == pytest.approx(0.5)


def test_folded_contribution_uses_nonresonant_channel_without_clipping():
    a, b, t = (1, 0, 0), (0, 1, 0), (0, 0, 2)
    selected = lambda s, _t, _v: s == a
    forward, reverse = directed_cubic_numerators(
        a, b, np.array((1000., 1100., 500.)), {t: 2.}, {t: 3.},
        selected, denominator_tolerance_cm=1e-9)
    assert forward == pytest.approx(0.06)
    assert reverse == pytest.approx(0.06)
    assert directed_cubic_numerators(
        a, b, np.array((1000., 1000., 500.)), {t: 2.}, {t: 3.},
        lambda *args: True, denominator_tolerance_cm=1e-9) == (0j, 0j)


def test_hot_fermi_neighbor_screen_uses_actual_occupation():
    omega = np.array((500., 950.))
    f3 = np.zeros((2,) * 3)
    f3[0, 0, 1] = f3[0, 1, 0] = f3[1, 0, 0] = 12.
    options = dict(fermi_window_cm=200., dd_window_cm=100., include_dd=False,
                   max_candidates=100, f3=f3, g1=np.zeros_like(f3),
                   resonance_policy="intensity", max_total_quanta=4, max_mode_quanta=4)
    assert (2, 0) not in _resonance_neighbors((0, 1), omega, **options)
    assert (4, 0) in _resonance_neighbors((2, 1), omega, **options)
    result = solve_sonic_gvpt2(_field(omega, f3, np.zeros((2,) * 4)),
                               resonance_policy="intensity", max_quanta=4)
    wanted = {(2, 1), (4, 0)}
    edge = next(e for e in result.resonances
                if {result.states[e["i"]], result.states[e["j"]]} == wanted)
    assert edge["decision"] == "accepted"
    assert edge["coefficient_max"] == pytest.approx(3 * np.sqrt(6) / 50)


def test_direct_zero_coupling_resonance_mask_survives_without_transitive_exclusion():
    states = ((0, 0), (1, 0), (0, 1), (2, 0))
    result = SimpleNamespace(states=states, blocks=({
        "indices": (1, 2, 3), "hamiltonian_cm": np.diag((1., 2., 3.)),
        "direct_resonance_states": ((states[1], states[2]), (states[2], states[3])),
    },))
    excluded = _direct_polyad_exclusions(result)
    assert states[2] in excluded[states[1]]
    assert states[3] not in excluded[states[1]]


def test_adaptive_profile_and_configurable_thresholds():
    f3, f4 = np.zeros((2,) * 3), np.zeros((2,) * 4)
    for p in set(permutations((0, 0, 0, 1))):
        f4[p] = 24.
    field = _field((1000., 1005.), f3, f4)
    result = solve_sonic_gvpt2_adaptive(
        field, resonance_policy="intensity", energy_tolerance_cm=.01,
        max_total_quanta=3, max_mode_quanta=3)
    edge = next(e for e in result.resonances if e["kind"] == "1-1"
                and sum(result.states[e["i"]]) == sum(result.states[e["j"]]) == 1)
    assert edge["decision"] == "accepted"
    assert edge["coefficient_max"] == pytest.approx(.6)
    assert result.diagnostics["resonance_screening"]["profile"] == "vp2td-intensity-v1"
    relaxed = solve_sonic_gvpt2(field, resonance_policy="intensity", max_quanta=2,
                               resonance_criteria={"energy_tolerance_cm": 100., "second_order_limit": 2.})
    assert not any(e["decision"] == "accepted" for e in relaxed.resonances)
    with pytest.raises(ValueError, match="positive and finite"):
        solve_sonic_gvpt2(field, resonance_policy="intensity", resonance_criteria={"second_order_limit": 0.})


@pytest.mark.parametrize("curvilinear", (False, True))
def test_all_dd_classes_and_hot_coefficients_against_independent_dense_matrices(curvilinear):
    """Build p-q-p matrices directly, without production operator helpers."""
    rng = np.random.default_rng(291)
    omega = np.array((997., 333.))
    f3 = rng.normal(size=(2,) * 3) * 40
    f3 = sum(f3.transpose(p) for p in permutations(range(3))) / 6
    f4 = rng.normal(size=(2,) * 4) * 15
    f4 = sum(f4.transpose(p) for p in permutations(range(4))) / 24
    g1 = rng.normal(size=(2,) * 3) * 4 if curvilinear else np.zeros_like(f3)
    g1 = (g1 + g1.swapaxes(0, 1)) / 2
    g2 = rng.normal(size=(2,) * 4) * 2 if curvilinear else np.zeros_like(f4)
    g2 = (g2 + g2.swapaxes(0, 1)) / 2
    g2 = (g2 + g2.swapaxes(2, 3)) / 2
    levels = 8  # hot target (1,3) plus every cubic-connected intermediate
    lowering = np.diag(np.sqrt(np.arange(1, levels)), 1)
    q0 = (lowering + lowering.T) / np.sqrt(2)
    p0 = 1j * (lowering.T - lowering) / np.sqrt(2)
    eye = np.eye(levels)
    q = (np.kron(q0, eye), np.kron(eye, q0))
    p = (np.kron(p0, eye), np.kron(eye, p0))
    h1 = np.zeros((levels**2, levels**2), complex)
    h2 = h1.copy()
    for i, j, k in np.ndindex((2,) * 3):
        h1 += f3[i, j, k] * q[i] @ q[j] @ q[k] / 6
        h1 += g1[i, j, k] * p[i] @ q[k] @ p[j] / 2
        for ell in range(2):
            h2 += f4[i, j, k, ell] * q[i] @ q[j] @ q[k] @ q[ell] / 24
            h2 += g2[i, j, k, ell] * p[i] @ q[k] @ q[ell] @ p[j] / 4
    energies = np.array([np.dot(omega, s) for s in np.ndindex((levels,) * 2)])
    op = _SelectedOperatorEvaluator(f3, f4, g1, g2)
    # 1:1, 2:2, 1:3, and 1:3 with a populated spectator.
    for a, b in (((1, 0), (0, 1)), ((2, 0), (0, 2)),
                 ((1, 0), (0, 3)), ((2, 0), (1, 3))):
        forward, reverse = directed_cubic_numerators(
            a, b, omega, _cubic_couplings(a, f3, g1, 0.),
            _cubic_couplings(b, f3, g1, 0.), lambda *args: False,
            denominator_tolerance_cm=1e-9)
        for source, target, numerator in ((a, b, forward), (b, a, reverse)):
            ia, ib = (s[0] * levels + s[1] for s in (source, target))
            denominator = energies[ia] - energies
            denominator[ia] = np.inf
            expected = (h2[ib, ia] + h1[ib] @ (h1[:, ia] / denominator))
            observed = op.element(target, source, order=4) + numerator
            assert observed == pytest.approx(expected, abs=5e-12)


def test_metric_hot_fermi_neighbors_and_solver_agree():
    omega = np.array((500., 950.))
    f3 = np.zeros((2,) * 3)
    g1 = np.zeros_like(f3)
    g1[0, 0, 1] = 8.
    a, b = (2, 1), (4, 0)
    actual = abs(_cubic_couplings(a, f3, g1, 0.)[b])
    neighbors = _resonance_neighbors(
        a, omega, fermi_window_cm=200., dd_window_cm=100., include_dd=False,
        max_candidates=100, f3=f3, g1=g1, resonance_policy="intensity",
        max_total_quanta=4, max_mode_quanta=4)
    assert (b in neighbors) == (_decision("1-2", 50., actual)["decision"] == "accepted")
    result = solve_sonic_gvpt2(_field(omega, f3, np.zeros((2,) * 4), g1=g1),
                               resonance_policy="intensity", max_quanta=4)
    edge = next(e for e in result.resonances if {result.states[e["i"]], result.states[e["j"]]} == {a, b})
    assert edge["coefficient_max"] == pytest.approx(actual / 50)


def test_yang_bloino_published_selection_scores():
    def screen(kind, gap, coupling, numerators=None):
        return pair_decision(
            kind=kind, gap_cm=gap, coupling_cm=coupling, numerators_cm=numerators,
            criteria=IntensityResonanceCriteria(), denominator_tolerance_cm=1e-9,
            numerical_zero_cm=1e-12, policy="yang_bloino",
        )

    fermi = screen("1-2", 10., 6.)
    assert fermi["energy_score_cm"] == pytest.approx(6.**4 / 10.**3)
    assert fermi["energy_selected"]
    assert not _decision("1-2", 10., 6.)["energy_selected"]
    weak_dd = screen("1-1", 5., 2., (2., 2.))
    assert weak_dd["coefficient_selected"] and not weak_dd["energy_selected"]
    dd22 = screen("2-2", 1., 12., (12., 12.))
    assert dd22["decision"] != "accepted"
    assert screen("2-2", 1., 21., (21., 21.))["energy_selected"]
    assert screen("1-3", 5., 2., (2., 2.))["coefficient_selected"]


def test_yang_bloino_hybrid_cubic_product_with_sign_and_far_limit():
    from matrix_trinity.resonance_screening import hybrid_dd_term

    gap = 0.2
    corrected = np.hypot(gap / 2, 3.) - gap / 2
    assert hybrid_dd_term(9., gap) == pytest.approx(corrected)
    assert hybrid_dd_term(-9., -gap) == pytest.approx(corrected)
    assert hybrid_dd_term(9j, gap) == pytest.approx(1j * corrected)
    assert hybrid_dd_term(9., 0.) == 0
    assert hybrid_dd_term(9., 1e6) == pytest.approx(9e-6)


def test_yang_bloino_profile_in_full_and_adaptive_solvers():
    f3, f4 = np.zeros((2,) * 3), np.zeros((2,) * 4)
    for indices in set(permutations((0, 0, 0, 1))):
        f4[indices] = 24.
    field = _field((1000., 1005.), f3, f4)
    policy = {"resonance_policy": "yang_bloino"}
    fixed = solve_sonic_gvpt2(field, max_quanta=2, **policy)
    adaptive = solve_sonic_gvpt2_adaptive(field, max_total_quanta=2, energy_tolerance_cm=0.01, **policy)
    assert np.allclose(fixed.fundamentals_cm, adaptive.fundamentals_cm, atol=1e-10)
    for result in (fixed, adaptive):
        assert result.diagnostics["resonance_screening"]["profile"] == "yang-bloino-2022"
        assert result.diagnostics["resonance_screening"]["dd11_hamiltonian_threshold_cm"] == 10.
        edge = next(row for row in result.resonances
                    if {result.states[row["i"]], result.states[row["j"]]} == {(1, 0), (0, 1)})
        assert edge["decision"] == "accepted" and edge["coefficient_selected"]
        assert not edge["energy_selected"]
        exclusions = _direct_polyad_exclusions(result)
        assert (0, 1) in exclusions[(1, 0)]
