from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from matrix_gf.harmonic import CM_PER_HARTREE
from matrix_qm import HESSIAN_EIGENVALUE_TO_CM
from matrix_trinity import (
    SonicVPT2Input, acquire_sonic_vpt2_from_cartesian_evaluator,
    acquire_sonic_vpt2_from_hessians, acquire_sonic_gvpt2_from_hessians,
    acquire_sonic_gvpt2_from_cartesian_evaluator,
    solve_sonic_vpt2, solve_sonic_gvpt2,
    sonic_rovibrational_metric,
)
from matrix_trinity.curvilinear_vpt2 import rectilinear_coriolis_metric_second


def test_rectilinear_coriolis_metric_is_exact_and_phase_covariant() -> None:
    masses = np.array([15.999, 1.008, 1.008])
    xyz = np.array([[0.0, 0.0, 0.0], [1.8, 0.0, 0.0], [-0.45, 1.74, 0.0]])
    xyz -= np.average(xyz, axis=0, weights=masses)
    rigid = np.zeros((6, 9))
    for atom, mass in enumerate(masses):
        rigid[:3, 3 * atom:3 * atom + 3] = np.sqrt(mass) * np.eye(3)
        for axis in range(3):
            rigid[3 + axis, 3 * atom:3 * atom + 3] = (
                np.sqrt(mass) * np.cross(np.eye(3)[axis], xyz[atom])
            )
    modes = np.linalg.svd(rigid, full_matrices=True)[2][6:].T
    modes /= np.sqrt(np.repeat(masses, 3))[:, None]
    analytic = rectilinear_coriolis_metric_second(xyz, masses, modes)

    def geometry(s: np.ndarray) -> np.ndarray:
        return xyz + (modes @ s).reshape(3, 3)

    def tangent(_s: np.ndarray) -> np.ndarray:
        return modes

    h = 2e-3
    zero = np.zeros(3)
    metric0 = sonic_rovibrational_metric(
        geometry, zero, masses, tangent_at_s=tangent,
    )[:3, :3]
    for k in range(3):
        for l in range(3):
            ek = np.eye(3)[k] * h
            el = np.eye(3)[l] * h
            if k == l:
                finite = (sonic_rovibrational_metric(
                    geometry, ek, masses, tangent_at_s=tangent,
                )[:3, :3] - 2 * metric0 + sonic_rovibrational_metric(
                    geometry, -ek, masses, tangent_at_s=tangent,
                )[:3, :3]) / h**2
            else:
                def value(s: np.ndarray) -> np.ndarray:
                    return sonic_rovibrational_metric(
                        geometry, s, masses, tangent_at_s=tangent,
                    )[:3, :3]
                finite = (value(ek + el) - value(ek - el)
                          - value(-ek + el) + value(-ek - el)) / (4 * h**2)
            np.testing.assert_allclose(analytic[:, :, k, l], finite, atol=3e-7)
    phases = np.array([-1, 1, -1])
    changed = rectilinear_coriolis_metric_second(xyz, masses, modes * phases)
    np.testing.assert_allclose(
        changed, analytic * np.einsum("i,j,k,l->ijkl", phases, phases, phases, phases),
        atol=1e-12,
    )


def _modal_field(frequencies: np.ndarray, f3q: np.ndarray, f4q: np.ndarray) -> SonicVPT2Input:
    gamma = np.sqrt(frequencies * CM_PER_HARTREE) / HESSIAN_EIGENVALUE_TO_CM
    return SonicVPT2Input(
        harmonic_sonic=np.diag((frequencies / HESSIAN_EIGENVALUE_TO_CM) ** 2),
        cubic_sonic=np.einsum("ijk,i,j,k->ijk", f3q, gamma, gamma, gamma) / CM_PER_HARTREE,
        quartic_sonic=np.einsum("ijkl,i,j,k,l->ijkl", f4q, gamma, gamma, gamma, gamma) / CM_PER_HARTREE,
        metric_sonic=np.eye(len(frequencies)),
        metric_first_sonic=np.zeros((len(frequencies),) * 3),
        metric_second_sonic=np.zeros((len(frequencies),) * 4),
        pseudopotential_cm=0.0,
    )


def test_gdv_darling_dennison_closed_couplings_match_independent_tars() -> None:
    from itertools import permutations

    from matrix_trinity.curvilinear_vpt2 import (
        _gdv_fundamental_dd_coupling, _gdv_overtone_dd_coupling,
    )

    frequencies = np.array([1350.0, 1450.0, 1600.0])
    cubic = np.zeros((3,) * 3)
    quartic = np.zeros((3,) * 4)
    for indices, value in (
        ((0, 0, 0), 25), ((0, 0, 1), 15), ((0, 1, 1), -20),
        ((1, 1, 1), 18), ((0, 0, 2), 11), ((1, 1, 2), -8),
        ((0, 1, 2), 13), ((2, 2, 2), 10), ((0, 2, 2), -12),
        ((1, 2, 2), 16),
    ):
        for ordered in set(permutations(indices)):
            cubic[ordered] = value
    for indices, value in (
        ((0, 0, 0, 1), 8), ((0, 1, 1, 1), -12),
        ((0, 1, 2, 2), 5), ((0, 0, 1, 1), 24),
    ):
        for ordered in set(permutations(indices)):
            quartic[ordered] = value
    g1, g2 = np.zeros_like(cubic), np.zeros_like(quartic)
    assert _gdv_fundamental_dd_coupling(
        (1, 0, 0), (0, 1, 0), frequencies, cubic, quartic, g1, g2,
    ) == pytest.approx(0.242865620063654, abs=1e-9)
    assert _gdv_overtone_dd_coupling(
        (2, 0, 0), (0, 2, 0), frequencies, cubic, quartic, g1, g2,
    ) == pytest.approx(2.853415135770957, abs=1e-9)


def test_gdv_combination_overtone_dd_matches_independent_tars() -> None:
    from itertools import permutations

    from matrix_trinity.curvilinear_vpt2 import _gdv_combination_overtone_dd_coupling

    frequencies = np.array([1000.0, 560.0, 480.0])
    cubic = np.zeros((3,) * 3)
    quartic = np.zeros((3,) * 4)
    for indices, value in (
        ((0, 0, 1), 12.0), ((0, 1, 2), 15.0),
        ((1, 1, 2), -8.0), ((0, 0, 2), 10.0), ((2, 2, 1), 5.0),
    ):
        for ordered in set(permutations(indices)):
            cubic[ordered] = value
    for ordered in set(permutations((0, 0, 1, 2))):
        quartic[ordered] = 30.0
    zeros3, zeros4 = np.zeros_like(cubic), np.zeros_like(quartic)
    # TARS _cvpt2_2_h_11_curv on the same dimensionless-normal field.
    expected = 5.24350368440922
    assert _gdv_combination_overtone_dd_coupling(
        (2, 0, 0), (0, 1, 1), frequencies,
        cubic, quartic, zeros3, zeros4,
    ) == pytest.approx(expected, abs=1e-10)
    assert _gdv_combination_overtone_dd_coupling(
        (0, 1, 1), (2, 0, 0), frequencies,
        cubic, quartic, zeros3, zeros4,
    ) == pytest.approx(expected, abs=1e-10)


def test_gdv_screening_retains_wavefunction_selected_fermi_state() -> None:
    from matrix_trinity.curvilinear_vpt2 import _tars_auto_fermi_states

    frequencies = np.array([1000.0, 1800.0])
    cubic = np.zeros((2,) * 3)
    cubic[0, 0, 1] = cubic[0, 1, 0] = cubic[1, 0, 0] = 100.0
    zero_metric = np.zeros_like(cubic)
    arguments = dict(fermi_window_cm=200.0, martin_threshold_cm=1.0,
                     numerical_zero_cm=1e-8, max_states=10)
    without_wavefunction = _tars_auto_fermi_states(
        frequencies, cubic, zero_metric, **arguments)
    with_wavefunction = _tars_auto_fermi_states(
        frequencies, cubic, zero_metric, wavefunction_threshold=0.1,
        **arguments)
    assert (2, 0) not in without_wavefunction
    assert (2, 0) in with_wavefunction


def test_gdv_screened_basis_closes_fermi_polyad_through_dd_only_state() -> None:
    from itertools import permutations

    frequencies = np.array([490.0, 500.0, 1005.0])
    cubic = np.zeros((3,) * 3)
    quartic = np.zeros((3,) * 4)
    for axes in set(permutations((1, 1, 2))):
        cubic[axes] = 120.0
    for axes in set(permutations((0, 0, 1, 1))):
        quartic[axes] = 200.0
    field = _modal_field(frequencies, cubic, quartic)
    full = solve_sonic_gvpt2(
        field, max_quanta=2, resonance_policy="gdv",
        fermi_basis_policy="complete",
    )
    screened = solve_sonic_gvpt2(
        field, max_quanta=2, resonance_policy="gdv",
        fermi_basis_policy="tars_auto",
    )
    dd_only = (2, 0, 0)
    assert dd_only in screened.states
    assert any(
        {(0, 0, 1), (0, 2, 0), dd_only}
        <= {screened.states[index] for index in block["indices"]}
        for block in screened.blocks
    )
    np.testing.assert_allclose(screened.fundamentals_cm, full.fundamentals_cm, atol=1e-9)


def test_gdv_candidate_closure_includes_spectator_one_to_one_neighbors() -> None:
    from itertools import permutations
    from matrix_trinity.curvilinear_vpt2 import _tars_auto_fermi_states

    frequencies = np.array([500.0, 510.0, 1005.0])
    cubic = np.zeros((3,) * 3)
    for axes in set(permutations((0, 0, 2))):
        cubic[axes] = 120.0
    states = _tars_auto_fermi_states(
        frequencies, cubic, np.zeros_like(cubic),
        fermi_window_cm=200.0, martin_threshold_cm=1.0,
        numerical_zero_cm=0.01, max_states=20,
        wavefunction_threshold=0.1, dd_window_cm=100.0,
    )
    assert (2, 0, 0) in states
    assert (1, 1, 0) in states


def test_adaptive_polyad_reaches_three_quantum_partner_from_fundamental() -> None:
    from itertools import permutations
    from matrix_trinity.curvilinear_vpt2 import solve_sonic_gvpt2_adaptive

    frequencies = np.array([500.0, 1495.0])
    cubic = np.zeros((2,) * 3)
    quartic = np.zeros((2,) * 4)
    for axes in set(permutations((0, 0, 0, 1))):
        quartic[axes] = 200.0
    field = _modal_field(frequencies, cubic, quartic)
    result = solve_sonic_gvpt2_adaptive(
        field,
        energy_tolerance_cm=0.01, target_max_quanta=2,
        resonance_policy="auto", max_states=100,
    )
    complete = solve_sonic_gvpt2(field, max_quanta=4,
                                 resonance_policy="auto", max_states=100)
    assert (3, 0) in result.states
    assert any(
        {(0, 1), (3, 0)} <= {result.states[index] for index in block["indices"]}
        for block in result.blocks
    )
    assert result.diagnostics["adaptive_polyad_history"]
    np.testing.assert_allclose(result.fundamentals_cm, complete.fundamentals_cm,
                               atol=1e-9)


def test_adaptive_targets_include_weak_higher_quanta_inside_spectral_window() -> None:
    from matrix_trinity.curvilinear_vpt2 import solve_sonic_gvpt2_adaptive

    frequencies = np.array([100.0, 1000.0])
    field = _modal_field(frequencies, np.zeros((2,) * 3), np.zeros((2,) * 4))
    result = solve_sonic_gvpt2_adaptive(
        field, energy_tolerance_cm=0.01,
        target_max_quanta=2, spectral_window_cm=(350.0, 450.0),
        resonance_policy="none", max_states=50,
    )
    assert (4, 0) in result.states


def test_adaptive_spectral_window_does_not_target_unrequested_bands() -> None:
    from matrix_trinity.curvilinear_vpt2 import solve_sonic_gvpt2_adaptive

    frequencies = np.array([500.0, 1000.0])
    field = _modal_field(frequencies, np.zeros((2,) * 3), np.zeros((2,) * 4))
    result = solve_sonic_gvpt2_adaptive(
        field, energy_tolerance_cm=0.01, target_max_quanta=2,
        spectral_window_cm=(900.0, 1100.0), resonance_policy="none",
        max_states=20,
    )
    assert result.diagnostics["adaptive_target_count"] == 2
    assert (2, 0) in result.states
    assert (1, 1) not in result.states


def test_adaptive_fermi_frontier_uses_the_same_resonance_screen() -> None:
    from matrix_trinity.curvilinear_vpt2 import _resonance_neighbors

    frequencies = np.array([500.0, 1000.0])
    state = (0, 1)
    empty = np.zeros((2, 2, 2))
    unscreened = _resonance_neighbors(
        state, frequencies, fermi_window_cm=200.0,
        dd_window_cm=100.0, include_dd=False, max_candidates=20,
    )
    screened = _resonance_neighbors(
        state, frequencies, fermi_window_cm=200.0,
        dd_window_cm=100.0, include_dd=False, max_candidates=20,
        f3=empty, g1=empty, resonance_policy="gdv",
    )
    assert (2, 0) in unscreened
    assert (2, 0) not in screened


def test_adaptive_polyad_excludes_torsion_and_honors_both_quantum_limits() -> None:
    from matrix_trinity.curvilinear_vpt2 import solve_sonic_gvpt2_adaptive

    frequencies = np.array([100.0, 500.0])
    field = _modal_field(frequencies, np.zeros((2,) * 3), np.zeros((2,) * 4))
    result = solve_sonic_gvpt2_adaptive(
        field, energy_tolerance_cm=0.01, target_max_quanta=2,
        spectral_window_cm=(350.0, 1050.0), resonance_policy="none",
        polyad_excluded_modes=(0,), max_total_quanta=3,
        max_mode_quanta=2, max_states=20,
    )
    assert (1, 0) in result.states  # Isolated placeholder for the DVR mode.
    assert (0, 2) in result.states
    assert all(state == (1, 0) or state[0] == 0 for state in result.states)
    assert all(sum(state) <= 3 and max(state) <= 2 for state in result.states)
    torsion_index = result.states.index((1, 0))
    assert not any(torsion_index in block["indices"] for block in result.blocks)


def test_adaptive_three_quantum_targets_are_optional() -> None:
    from matrix_trinity.curvilinear_vpt2 import solve_sonic_gvpt2_adaptive

    frequencies = np.array([400.0, 900.0])
    field = _modal_field(frequencies, np.zeros((2,) * 3), np.zeros((2,) * 4))
    two = solve_sonic_gvpt2_adaptive(
        field, energy_tolerance_cm=0.01, target_max_quanta=2,
        resonance_policy="none", max_states=30,
    )
    three = solve_sonic_gvpt2_adaptive(
        field, energy_tolerance_cm=0.01, target_max_quanta=3,
        resonance_policy="none", max_states=30,
    )
    assert (3, 0) not in two.states
    assert (3, 0) in three.states


def test_gdv_legacy_spectator_occupation_does_not_create_a_spurious_fermi_exclusion() -> None:
    from itertools import permutations

    frequencies = np.array([77.87096, 545.16616, 582.61494])
    bare_coupling = 8.27791
    cubic = np.zeros((3,) * 3)
    for indices in set(permutations((0, 1, 2))):
        cubic[indices] = bare_coupling * np.sqrt(8)
    field = _modal_field(frequencies, cubic, np.zeros((3,) * 4))
    reference = solve_sonic_gvpt2(field, max_quanta=2, resonance_policy="none")
    selected = solve_sonic_gvpt2(
        field, max_quanta=2, resonance_policy="gdv_legacy",
        fermi_basis_policy="tars_auto",
    )
    combination = (1, 1, 0)
    spectator_virtual = (2, 0, 1)
    assert spectator_virtual not in selected.states
    assert np.sqrt(2) * bare_coupling / (frequencies[0] + frequencies[2] - frequencies[1]) > 0.1
    assert bare_coupling / (frequencies[0] + frequencies[2] - frequencies[1]) < 0.1
    reference_energy = reference.deperturbed_cm[reference.states.index(combination)]
    selected_energy = selected.deperturbed_cm[selected.states.index(combination)]
    selected_gap = frequencies[0] + frequencies[1] - frequencies[2]
    assert reference_energy - selected_energy == pytest.approx(
        bare_coupling**2 / selected_gap, abs=1e-9,
    )


def test_gdv_legacy_polyad_retains_weak_fundamental_dd_inside_selected_block() -> None:
    from itertools import permutations

    frequencies = np.array([490.0, 1000.0, 1040.0])
    cubic = np.zeros((3,) * 3)
    quartic = np.zeros((3,) * 4)
    for mode in (1, 2):
        for indices in set(permutations((mode, 0, 0))):
            cubic[indices] = 25.0
    for indices in set(permutations((1, 2, 0, 0))):
        quartic[indices] = 18.0
    result = solve_sonic_gvpt2(
        _modal_field(frequencies, cubic, quartic), max_quanta=2,
        resonance_policy="gdv_legacy", fermi_basis_policy="complete",
    )
    first = result.states.index((0, 1, 0))
    second = result.states.index((0, 0, 1))
    candidate = next(item for item in result.resonances
                     if {item["i"], item["j"]} == {first, second})
    assert candidate["decision"] != "accepted"
    block = next(block for block in result.blocks
                 if {first, second} <= set(block["indices"]))
    positions = [block["indices"].index(index) for index in (first, second)]
    assert block["hamiltonian_cm"][positions[0], positions[1]] == pytest.approx(
        candidate["coupling_cm"], abs=1e-9,
    )
    assert abs(candidate["coupling_cm"]) > 1.0


def test_sonic_gvpt2_fermi_polyad_matches_operator_matrix() -> None:
    frequencies = np.array([1000.0, 1990.0])
    f3q = np.zeros((2, 2, 2))
    f3q[0, 0, 1] = f3q[0, 1, 0] = f3q[1, 0, 0] = 90.0
    field = _modal_field(frequencies, f3q, np.zeros((2,) * 4))
    result = solve_sonic_gvpt2(field, max_quanta=2)
    selected = [item for item in result.resonances if item["decision"] == "accepted"]
    assert len(selected) == 1
    assert selected[0]["kind"] == "1-2"
    assert selected[0]["coupling_cm"] == pytest.approx(22.5)
    # Independent TARS 1.10.49 curvilinear GVPT2 calculation for this field.
    assert result.fundamentals_cm == pytest.approx([998.72865266, 1970.36375793], abs=1e-7)
    assert len(result.blocks) == 1
    block = result.blocks[0]
    assert np.asarray(block["hamiltonian_cm"])[0, 1] == pytest.approx(22.5)
    assert np.diff(np.asarray(block["eigenvalues_cm"])) == pytest.approx(
        np.diff(np.linalg.eigvalsh(block["hamiltonian_cm"]))
    )
    assert "Polyad 1" in result.report
    assert "|2_1>" in result.report


def test_three_quanta_borrow_intensity_from_one_three_resonance() -> None:
    from itertools import permutations

    from matrix_trinity.gvpt2_spectroscopy import (
        SonicPropertyDerivatives, sonic_gvpt2_spectrum,
    )

    frequencies = np.array([3010.0, 1000.0])
    f4q = np.zeros((2,) * 4)
    for indices in set(permutations((0, 1, 1, 1))):
        f4q[indices] = 150.0
    field = _modal_field(frequencies, np.zeros((2,) * 3), f4q)
    result = solve_sonic_gvpt2(field, max_quanta=3, resonance_policy="auto")
    high = result.states.index((0, 1))
    triple = result.states.index((3, 0))
    assert any(item["kind"] == "1-3" and item["decision"] == "accepted"
               for item in result.resonances)
    assert any({high, triple} <= set(block["indices"]) for block in result.blocks)
    dipole = SonicPropertyDerivatives(
        first=np.array([[0.0, 1.0], [0.0, 0.0], [0.0, 0.0]]),
        second=np.zeros((3, 2, 2)), third=np.zeros((3, 2, 2, 2)),
    )
    spectrum = sonic_gvpt2_spectrum(
        result, dipole=dipole, field=field, transition_order="second",
    )
    assert spectrum.ir_intensities_km_mol[triple] > 0

    hot_dipole = SonicPropertyDerivatives(
        first=np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 0.0]]),
        second=np.zeros((3, 2, 2)), third=np.zeros((3, 2, 2, 2)),
    )
    hot = sonic_gvpt2_spectrum(
        result, dipole=hot_dipole, field=field, transition_order="second",
        initial_state=(0, 1),
    )
    final = result.states.index((1, 1))
    block = next(block for block in result.blocks if high in block["indices"])
    row = block["indices"].index(high)
    column = int(np.argmax(abs(block["eigenvectors"][row]) ** 2))
    expected = block["eigenvectors"][row, column] / np.sqrt(2)
    assert hot.dipole_moment_orders_au[0, final, 0] == pytest.approx(expected)
    assert hot.ir_intensities_km_mol[final] > 0


def test_tars_automatic_fermi_polyads_use_selected_edges_not_energy_window_alone() -> None:
    from matrix_trinity.keymaker_esalci_gvpt2 import _fundamental_polyad_spectrum_states

    frequencies = np.array([1000.0, 1990.0, 2050.0])
    f3q = np.zeros((3, 3, 3))
    f3q[0, 0, 1] = f3q[0, 1, 0] = f3q[1, 0, 0] = 90.0
    field = _modal_field(frequencies, f3q, np.zeros((3,) * 4))
    result = solve_sonic_gvpt2(
        field,
        max_quanta=2, resonance_policy="fermi_auto",
    )
    strong = (2, 0, 0)
    weak = (0, 0, 1)
    assert any(strong in {result.states[i] for i in block["indices"]}
               for block in result.blocks)
    assert all(weak not in {result.states[i] for i in block["indices"]}
               for block in result.blocks)
    selected = _fundamental_polyad_spectrum_states(result)
    assert selected.states[0] == (0, 0, 0)
    assert selected.states[1] == (1, 0, 0)
    assert selected.states[2] == (0, 1, 0)
    assert selected.states[3] == weak
    assert strong in selected.states
    assert len(selected.states) == 5
    assert all(item["i"] < len(selected.states) and item["j"] < len(selected.states)
               for item in selected.resonances)
    from matrix_trinity.gvpt2_spectroscopy import SonicPropertyDerivatives, sonic_gvpt2_spectrum

    dipole = SonicPropertyDerivatives(
        first=np.ones((3, 3)) * 0.01,
        second=np.zeros((3, 3, 3)),
        third=np.zeros((3, 3, 3, 3)),
    )
    spectrum = sonic_gvpt2_spectrum(
        selected, dipole=dipole, field=field, transition_order="second",
    )
    full_spectrum = sonic_gvpt2_spectrum(
        result, dipole=dipole, field=field, transition_order="second",
    )
    assert len(spectrum.ir_intensities_km_mol[1:4]) == 3
    assert np.all(np.isfinite(spectrum.ir_intensities_km_mol[1:4]))
    np.testing.assert_allclose(
        spectrum.ir_intensities_km_mol[1:4],
        full_spectrum.ir_intensities_km_mol[1:4], atol=1e-9,
    )


def test_tars_fermi_state_screening_matches_complete_basis_for_all_fundamentals() -> None:
    frequencies = np.array([980.0, 1510.0, 1960.0, 3010.0])
    f3q = np.zeros((4, 4, 4))
    for axes in set(__import__("itertools").permutations((0, 0, 2))):
        f3q[axes] = 90.0
    for axes in set(__import__("itertools").permutations((1, 1, 3))):
        f3q[axes] = 70.0
    field = _modal_field(frequencies, f3q, np.zeros((4,) * 4))
    full = solve_sonic_gvpt2(field, max_quanta=2, resonance_policy="fermi_auto")
    screened = solve_sonic_gvpt2(
        field, max_quanta=2, resonance_policy="fermi_auto",
        fermi_basis_policy="tars_auto",
    )
    assert len(screened.states) < len(full.states)
    assert len(screened.blocks) == 2
    assert all(len(block["indices"]) == 2 for block in screened.blocks)
    np.testing.assert_allclose(screened.fundamentals_cm, full.fundamentals_cm, atol=1e-9)
    assert screened.zero_point_cm == pytest.approx(full.zero_point_cm, abs=1e-9)
    assert len(screened.blocks) == len(full.blocks)
    for reduced_block, full_block in zip(screened.blocks, full.blocks, strict=True):
        np.testing.assert_allclose(
            reduced_block["eigenvalues_cm"], full_block["eigenvalues_cm"], atol=1e-9,
        )


def test_sonic_gvpt2_darling_dennison_quartic_coupling() -> None:
    frequencies = np.array([1000.0, 1005.0])
    f4q = np.zeros((2,) * 4)
    for axes in set(__import__("itertools").permutations((0, 0, 0, 1))):
        f4q[axes] = 40.0
    result = solve_sonic_gvpt2(_modal_field(frequencies, np.zeros((2,) * 3), f4q),
                               max_quanta=2)
    selected = [item for item in result.resonances if item["decision"] == "accepted"
                and item["kind"] == "1-1"]
    fundamental_pair = [item for item in selected if {
        result.states[item["i"]], result.states[item["j"]]
    } == {(1, 0), (0, 1)}]
    assert len(fundamental_pair) == 1
    assert fundamental_pair[0]["coupling_cm"] == pytest.approx(5.0)
    assert result.fundamentals_cm[0] != pytest.approx(result.deperturbed_cm[
        result.states.index((1, 0))
    ])


def test_sonic_gvpt2_without_selected_resonances_matches_vpt2() -> None:
    frequencies = np.array([1000.0, 2200.0])
    f3q = np.zeros((2,) * 3)
    f3q[0, 0, 1] = f3q[0, 1, 0] = f3q[1, 0, 0] = 30.0
    f4q = np.zeros((2,) * 4)
    f4q[0, 0, 0, 0] = 40.0
    field = _modal_field(frequencies, f3q, f4q)
    vpt2 = solve_sonic_vpt2(field)
    gvpt2 = solve_sonic_gvpt2(field, max_quanta=2)
    assert not gvpt2.blocks
    assert gvpt2.zero_point_cm == pytest.approx(vpt2.zero_point_cm)
    assert gvpt2.fundamentals_cm == pytest.approx(vpt2.fundamentals_cm)


def test_complete_hessian_stencil_acquires_four_distinct_quartic_indices() -> None:
    from itertools import permutations

    n = 4
    f2 = np.diag([0.03, 0.04, 0.05, 0.06])
    f4 = np.zeros((n,) * 4)
    for indices in set(permutations((0, 1, 2, 3))):
        f4[indices] = 0.001
    metric2 = np.zeros((n,) * 4)
    metric2[0, 1, 2, 3] = metric2[1, 0, 2, 3] = 0.002
    metric2[0, 1, 3, 2] = metric2[1, 0, 3, 2] = 0.002

    def hessian(s: np.ndarray) -> np.ndarray:
        return f2 + 0.5 * np.einsum("ijkl,k,l->ij", f4, s, s)

    def metric(s: np.ndarray) -> np.ndarray:
        full = np.eye(n + 3)
        full[:n, :n] += 0.5 * np.einsum("ijkl,k,l->ij", metric2, s, s)
        return full

    acquired = acquire_sonic_vpt2_from_hessians(
        hessian_at_s=hessian, metric_at_s=metric, coordinate_count=n,
        complete_quartic=True, return_field=True,
    )
    assert acquired.acquisition["hessian_evaluations"] == 33
    assert acquired.acquisition["quartic_coverage"] == "complete F_ijkl"
    assert acquired.field.quartic_sonic[0, 1, 2, 3] == pytest.approx(0.001)
    assert acquired.field.metric_second_sonic[0, 1, 2, 3] == pytest.approx(0.002)
    solved = acquire_sonic_gvpt2_from_hessians(
        hessian_at_s=hessian, metric_at_s=metric, coordinate_count=n,
        max_quanta=3,
    )
    assert solved.acquisition["hessian_evaluations"] == 33
    assert np.all(np.isfinite(solved.fundamentals_cm))


def test_semidiagonal_quartic_uses_only_single_mode_hessians() -> None:
    from itertools import permutations

    n = 4
    f2 = np.diag([0.03, 0.04, 0.05, 0.06])
    f4 = np.zeros((n,) * 4)
    for indices in set(permutations((0, 1, 2, 3))):
        f4[indices] = 0.004
    calls = []

    def hessian(s):
        calls.append(np.asarray(s).copy())
        return f2 + 0.5 * np.einsum("ijkl,k,l->ij", f4, s, s)

    def metric(_s):
        return np.eye(n + 3)

    acquired = acquire_sonic_vpt2_from_hessians(
        hessian_at_s=hessian, metric_at_s=metric, coordinate_count=n,
        step_dimensionless=0.16, complete_quartic=False,
        fermi_only=True, single_mode_only=True, return_field=True,
    )
    assert acquired.acquisition["hessian_evaluations"] == 1 + 2 * n
    assert acquired.acquisition["quartic_coverage"] == "semidiagonal F_ijkk"
    assert acquired.field.quartic_coverage == "semidiagonal"
    gdv = solve_sonic_gvpt2(
        acquired.field, max_quanta=2, resonance_policy="gdv",
    )
    assert np.all(np.isfinite(gdv.fundamentals_cm))
    assert any(
        item["decision"] == "not_acquired" and item["kind"] == "2-2"
        for item in gdv.resonances
    )
    with pytest.raises(ValueError, match="complete quartic coverage"):
        solve_sonic_gvpt2(acquired.field, max_quanta=2, resonance_policy="all")
    assert np.all(np.isfinite(solve_sonic_gvpt2(
        acquired.field, max_quanta=2, resonance_policy="fermi_auto",
    ).fundamentals_cm))
    assert acquired.acquisition["metric_evaluations"] == 1 + 2 * n
    assert len(calls) == 1 + 2 * n
    assert all(np.count_nonzero(abs(s) > 1e-14) <= 1 for s in calls)
    assert acquired.field.quartic_sonic[0, 1, 2, 3] == 0.0


def test_direct_sonic_hessian_is_symmetrized_before_gf() -> None:
    raw = np.array([[0.03, 2e-9], [-1e-9, 0.04]])
    symmetric = 0.5 * (raw + raw.T)
    def acquire(hessian):
        return acquire_sonic_vpt2_from_hessians(
            hessian_at_s=lambda _s: hessian,
            metric_at_s=lambda _s: np.eye(5), coordinate_count=2,
            complete_quartic=True, return_field=True,
        ).field
    actual, expected = acquire(raw), acquire(symmetric)
    np.testing.assert_array_equal(actual.harmonic_sonic, expected.harmonic_sonic)
    np.testing.assert_array_equal(actual.cubic_sonic, expected.cubic_sonic)
    assert actual.quartic_coverage == "complete"


def test_mass_weighted_step_uses_frequency_dependent_modal_displacements() -> None:
    from matrix_chem import BOHR_TO_ANGSTROM

    f2 = np.diag([0.03, 0.05])
    calls = []

    def hessian(s):
        calls.append(np.asarray(s).copy())
        return f2 + np.diag([0.002 * s[0] + 0.003 * s[0] ** 2,
                             -0.001 * s[1] + 0.004 * s[1] ** 2])

    acquired = acquire_sonic_vpt2_from_hessians(
        hessian_at_s=hessian, metric_at_s=lambda _s: np.eye(5),
        coordinate_count=2, step_mass_weighted_angstrom=0.01,
        single_mode_only=True, fermi_only=True, return_field=True,
    )
    steps = np.asarray(acquired.acquisition["mode_steps_dimensionless"])
    frequencies = np.sqrt(np.diag(f2)) * HESSIAN_EIGENVALUE_TO_CM
    expected = (0.01 / BOHR_TO_ANGSTROM
                * np.sqrt(frequencies * CM_PER_HARTREE)
                / HESSIAN_EIGENVALUE_TO_CM)
    np.testing.assert_allclose(steps, expected)
    np.testing.assert_allclose(acquired.field.cubic_sonic[0, 0, 0], 0.002)
    np.testing.assert_allclose(acquired.field.quartic_sonic[1, 1, 1, 1], 0.008)
    assert len(calls) == 5


def test_semidiagonal_quartic_averages_both_displacement_directions() -> None:
    reference = np.diag([0.03, 0.04])

    def hessian(s):
        result = reference.copy()
        result[1, 1] += 0.012 * s[0] ** 2
        result[0, 0] += 0.018 * s[1] ** 2
        return result

    acquired = acquire_sonic_vpt2_from_hessians(
        hessian_at_s=hessian, metric_at_s=lambda _: np.eye(5),
        coordinate_count=2, step_dimensionless=0.16,
        single_mode_only=True, fermi_only=True, return_field=True,
    )
    assert acquired.field.quartic_sonic[0, 0, 1, 1] == pytest.approx(0.03)


def test_quartic_mean_is_screened_again_after_directional_cutoff() -> None:
    def hessian(s):
        result = np.diag([0.03, 0.04])
        result[1, 1] += 0.025 * s[0] ** 2
        return result

    raw = acquire_sonic_vpt2_from_hessians(
        hessian_at_s=hessian, metric_at_s=lambda _: np.eye(5),
        coordinate_count=2, step_dimensionless=0.16,
        single_mode_only=True, fermi_only=True, return_field=True,
    )
    assert raw.field.quartic_sonic[0, 0, 1, 1] == pytest.approx(0.025)
    mean_au = raw.field.quartic_sonic[0, 0, 1, 1]
    cutoff_au = 1.5 * mean_au
    assert mean_au < cutoff_au < 2 * mean_au
    screened = acquire_sonic_vpt2_from_hessians(
        hessian_at_s=hessian, metric_at_s=lambda _: np.eye(5),
        coordinate_count=2, step_dimensionless=0.16,
        single_mode_only=True, fermi_only=True,
        force_constant_cutoff_au=cutoff_au, return_field=True,
    )
    assert screened.field.quartic_sonic[0, 0, 1, 1] == 0.0
    assert screened.acquisition["final_force_constant_cutoff_au"] == pytest.approx(cutoff_au)
    retained = acquire_sonic_vpt2_from_hessians(
        hessian_at_s=hessian, metric_at_s=lambda _: np.eye(5),
        coordinate_count=2, step_dimensionless=0.16,
        single_mode_only=True, fermi_only=True,
        force_constant_cutoff_au=cutoff_au,
        final_force_constant_cutoff_au=0.0, return_field=True,
    )
    assert retained.field.quartic_sonic[0, 0, 1, 1] == pytest.approx(mean_au)
    assert retained.acquisition["final_force_constant_cutoff_au"] == 0.0
    lower_cutoff = acquire_sonic_vpt2_from_hessians(
        hessian_at_s=hessian, metric_at_s=lambda _: np.eye(5),
        coordinate_count=2, step_dimensionless=0.16,
        single_mode_only=True, fermi_only=True,
        force_constant_cutoff_au=cutoff_au,
        final_force_constant_cutoff_au=0.5 * mean_au, return_field=True,
    )
    assert lower_cutoff.field.quartic_sonic[0, 0, 1, 1] == pytest.approx(mean_au)
    with pytest.raises(ValueError, match="final force-constant cutoff"):
        acquire_sonic_vpt2_from_hessians(
            hessian_at_s=hessian, metric_at_s=lambda _: np.eye(5),
            coordinate_count=2, final_force_constant_cutoff_au=-1.0,
        )


def test_cubic_mean_uses_the_same_configurable_final_cutoff() -> None:
    def hessian(s):
        result = np.diag([0.03, 0.04])
        result[0, 0] += 0.002 * s[1] + 0.00078125 * s[1] ** 3
        result[0, 1] = result[1, 0] = 0.002 * s[0]
        return result

    options = dict(
        hessian_at_s=hessian, metric_at_s=lambda _: np.eye(5),
        coordinate_count=2, step_dimensionless=0.16,
        single_mode_only=True, fermi_only=True, return_field=True,
    )
    raw = acquire_sonic_vpt2_from_hessians(**options)
    mean_au = raw.field.cubic_sonic[0, 0, 1]
    assert mean_au > 0
    cutoff_au = 1.00025 * mean_au
    screened = acquire_sonic_vpt2_from_hessians(
        **options, force_constant_cutoff_au=cutoff_au,
    )
    assert screened.field.cubic_sonic[0, 0, 1] == 0.0
    retained = acquire_sonic_vpt2_from_hessians(
        **options, force_constant_cutoff_au=cutoff_au,
        final_force_constant_cutoff_au=0.0,
    )
    assert retained.field.cubic_sonic[0, 0, 1] > 0


def test_repeated_index_cubic_uses_equal_estimate_weights() -> None:
    cubic = 0.006

    def hessian(s):
        result = np.diag([0.03, 0.04])
        result[0, 0] += 1.005 * cubic * s[1]
        result[0, 1] = result[1, 0] = cubic * s[0]
        return result

    def gradient(s):
        return np.array([0.03 * s[0], 0.04 * s[1]
                         + 0.995 * cubic * s[0] ** 2 / 2])

    acquired = acquire_sonic_vpt2_from_hessians(
        hessian_at_s=hessian, gradient_at_s=gradient,
        metric_at_s=lambda _: np.eye(5), coordinate_count=2,
        step_dimensionless=0.16, single_mode_only=True,
        fermi_only=True, return_field=True,
    )
    assert acquired.field.cubic_sonic[0, 0, 1] == pytest.approx(cubic)
    gdv_mean = acquire_sonic_vpt2_from_hessians(
        hessian_at_s=hessian, gradient_at_s=gradient,
        metric_at_s=lambda _: np.eye(5), coordinate_count=2,
        step_dimensionless=0.16, single_mode_only=True,
        fermi_only=True, cubic_estimator_policy="hessian_mean",
        return_field=True,
    )
    assert gdv_mean.field.cubic_sonic[0, 0, 1] == pytest.approx(1.0025 * cubic)
    cutoff = acquire_sonic_vpt2_from_hessians(
        hessian_at_s=hessian, metric_at_s=lambda _: np.eye(5),
        coordinate_count=2, step_dimensionless=0.16,
        single_mode_only=True, fermi_only=True,
        cubic_estimator_policy="hessian_mean",
        force_constant_cutoff_au=1e6, return_field=True,
    )
    assert np.count_nonzero(cutoff.field.cubic_sonic) == 0
    assert cutoff.acquisition["force_constant_cutoff_au"] == 1e6


def test_energy_gradient_cubic_mean_uses_existing_hessian_points(tmp_path) -> None:
    from matrix_trinity.sparse_stencil import SparseModeContributionCache

    cubic, quartic = 0.006, 0.008

    def energy(s):
        x, y = s
        return (0.015 * x**2 + 0.02 * y**2
                + cubic * x**2 * y / 2 + quartic * x**4 / 24)

    def gradient(s):
        x, y = s
        return np.array([
            0.03 * x + cubic * x * y + quartic * x**3 / 6,
            0.04 * y + cubic * x**2 / 2,
        ])

    def hessian(s):
        x, y = s
        return np.array([
            [0.03 + cubic * y + quartic * x**2 / 2, cubic * x],
            [cubic * x, 0.04],
        ])

    calls = []

    def observed_hessian(s):
        calls.append(tuple(s))
        return hessian(s)

    options = dict(
        hessian_at_s=observed_hessian, gradient_at_s=gradient,
        energy_at_s=energy, metric_at_s=lambda _: np.eye(5),
        coordinate_count=2, step_dimensionless=0.16,
        single_mode_only=True, fermi_only=True, return_field=True,
        mode_contribution_cache=SparseModeContributionCache(
            tmp_path, namespace="energy-gradient-mean-v1"),
    )
    first = acquire_sonic_vpt2_from_hessians(**options)
    assert len(calls) == 5
    assert first.acquisition["gradient_cubic_estimates"]
    assert first.field.cubic_sonic[0, 0, 1] == pytest.approx(cubic)
    assert np.isfinite(first.acquisition["energy_gradient_diagonal_quartic_cm"]).all()
    calls.clear()
    second = acquire_sonic_vpt2_from_hessians(**options)
    assert len(calls) == 1
    np.testing.assert_allclose(second.field.cubic_sonic, first.field.cubic_sonic)


def test_single_mode_sparse_restart_skips_displaced_hessians(tmp_path) -> None:
    from matrix_trinity.sparse_stencil import SparseModeContributionCache

    f2 = np.diag([0.03, 0.04])
    calls = []
    def hessian(s):
        calls.append(np.asarray(s).copy())
        return f2 + np.diag([0.001 * s[0], 0.002 * s[1]])
    cache = SparseModeContributionCache(tmp_path, namespace="synthetic-v1")
    options = dict(hessian_at_s=hessian, metric_at_s=lambda _: np.eye(5),
                   coordinate_count=2, step_dimensionless=0.16,
                   single_mode_only=True, fermi_only=True, return_field=True,
                   mode_contribution_cache=cache)
    first = acquire_sonic_vpt2_from_hessians(**options)
    assert len(calls) == 5
    calls.clear()
    second = acquire_sonic_vpt2_from_hessians(**options)
    assert len(calls) == 1
    assert second.acquisition["cached_mode_contributions"] == 2
    for name in ("cubic_sonic", "quartic_sonic", "metric_first_sonic", "metric_second_sonic"):
        np.testing.assert_array_equal(getattr(first.field, name), getattr(second.field, name))


def test_selected_operator_element_matches_complete_virtual_couplings() -> None:
    from itertools import permutations
    from matrix_trinity.curvilinear_vpt2 import (
        _cubic_couplings, _operator_element, _quartic_couplings,
    )
    rng = np.random.default_rng(51)
    n = 3
    f3, g1 = rng.normal(size=(2, n, n, n))
    f3 = sum(np.transpose(f3, axes) for axes in permutations(range(3))) / 6
    f4, g2 = rng.normal(size=(2, n, n, n, n))
    source = (1, 0, 2)
    for order, all_couplings in (
        (3, _cubic_couplings(source, f3, g1, 0.0)),
        (4, _quartic_couplings(source, f4, g2)),
    ):
        for target, expected in all_couplings.items():
            actual = _operator_element(source, target, f3, f4, g1, g2, order=order)
            assert actual == pytest.approx(expected, abs=1e-11)


def test_compiled_selected_operator_matches_ordered_curvilinear_contractions() -> None:
    from matrix_trinity.curvilinear_vpt2 import (
        _SelectedOperatorEvaluator, _operator_element,
    )

    rng = np.random.default_rng(907)
    n = 4
    f3 = rng.normal(size=(n,) * 3)
    f4 = rng.normal(size=(n,) * 4)
    g1 = rng.normal(size=(n,) * 3)
    g2 = rng.normal(size=(n,) * 4)
    compiled = _SelectedOperatorEvaluator(f3, f4, g1, g2)
    states = ((0, 0, 0, 0), (1, 0, 2, 0), (0, 1, 1, 1), (2, 0, 0, 2))
    for source in states:
        for target in states:
            for order in (3, 4):
                expected = _operator_element(source, target, f3, f4, g1, g2, order=order)
                assert compiled.element(source, target, order=order) == pytest.approx(
                    expected, abs=1e-11,
                )


def test_property_stencil_accepts_optical_rotation_and_dipole_quadrupole_components() -> None:
    from matrix_trinity.gvpt2_spectroscopy import acquire_modal_property_derivatives_from_gradients

    for components in (9, 18):
        reference = np.arange(components * 2, dtype=float).reshape(components, 2) / 100
        acquired = acquire_modal_property_derivatives_from_gradients(
            lambda _s: reference, np.eye(2), component_count=components,
            single_mode_only=True,
        )
        np.testing.assert_array_equal(acquired.first, reference)
        assert acquired.second.shape == (components, 2, 2)
        assert acquired.third.shape == (components, 2, 2, 2)


def test_property_stencil_accepts_distinct_modal_steps() -> None:
    from matrix_trinity.gvpt2_spectroscopy import acquire_modal_property_derivatives_from_gradients

    def jacobian(s):
        return np.array([[1 + 2 * s[0] + 3 * s[0] ** 2,
                          4 - 5 * s[1] + 6 * s[1] ** 2]])

    acquired = acquire_modal_property_derivatives_from_gradients(
        jacobian, np.eye(2), component_count=1,
        step_dimensionless=np.array([0.05, 0.20]), single_mode_only=True,
    )
    np.testing.assert_allclose(acquired.second[0].diagonal(), [2, -5])
    np.testing.assert_allclose([acquired.third[0, 0, 0, 0],
                                acquired.third[0, 1, 1, 1]], [6, 12])


def test_selected_property_element_matches_full_d1_d2_couplings() -> None:
    from matrix_trinity.gvpt2_spectroscopy import (
        SonicPropertyDerivatives, _property_couplings, _selected_property_element,
    )
    rng = np.random.default_rng(77)
    first = rng.normal(size=(3, 3))
    second = rng.normal(size=(3, 3, 3))
    derivatives = SonicPropertyDerivatives(first, second)
    source = (1, 0, 2)
    for rank, tensor in ((1, first), (2, second)):
        complete = _property_couplings(source, derivatives, 3, ranks=(rank,))
        for target, expected in complete.items():
            actual = _selected_property_element(source, target, tensor, rank=rank)
            np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_sparse_polyad_mixing_supports_complex_optical_property_tensors() -> None:
    from matrix_trinity.gvpt2_spectroscopy import mix_sonic_polyad_property_moments

    frequencies = np.array([1000.0, 1990.0])
    cubic = np.zeros((2,) * 3)
    cubic[0, 0, 1] = cubic[0, 1, 0] = cubic[1, 0, 0] = 90.0
    result = solve_sonic_gvpt2(
        _modal_field(frequencies, cubic, np.zeros((2,) * 4)), max_quanta=2,
        resonance_policy="fermi_auto", fermi_basis_policy="tars_auto",
    )
    values = np.arange(len(result.states) * 18, dtype=float).reshape(len(result.states), 3, 6)
    values = values + 1j * values[::-1]
    mixed = mix_sonic_polyad_property_moments(result, values)
    dense = np.eye(len(result.states))
    for block in result.blocks:
        members = tuple(block["indices"])
        dense[np.ix_(members, members)] = block["eigenvectors"]
    np.testing.assert_allclose(mixed, (dense.T @ values.reshape(len(result.states), -1)).reshape(values.shape))


def test_analytic_gprime_recovers_mixed_gdoubleprime_without_pair_points() -> None:
    n = 2
    f2 = np.diag((0.03, 0.04))
    mixed = np.zeros((n + 3, n + 3))
    mixed[0, 1] = mixed[1, 0] = 0.002
    metric_calls = []
    derivative_calls = []
    hessian_calls = []

    def hessian(s):
        hessian_calls.append(np.asarray(s).copy())
        return f2

    def metric(s):
        metric_calls.append(np.asarray(s).copy())
        return np.eye(n + 3) + mixed * s[0] * s[1]

    def first(s):
        derivative_calls.append(np.asarray(s).copy())
        return np.stack((mixed * s[1], mixed * s[0]), axis=2)

    analytic = acquire_sonic_vpt2_from_hessians(
        hessian_at_s=hessian, metric_at_s=metric, metric_first_at_s=first,
        coordinate_count=n, step_dimensionless=0.16, fermi_only=True,
        single_mode_only=True, return_field=True,
    )
    assert len(hessian_calls) == len(metric_calls) == len(derivative_calls) == 5
    assert all(np.count_nonzero(s) <= 1 for s in derivative_calls)
    assert analytic.acquisition["metric_second_coverage"] == (
        "complete G_ij,kl from G' single-mode differences"
    )
    paired = acquire_sonic_vpt2_from_hessians(
        hessian_at_s=lambda _: f2, metric_at_s=metric,
        coordinate_count=n, step_dimensionless=0.16, fermi_only=True,
        single_mode_only=False, return_field=True,
    )
    np.testing.assert_allclose(analytic.field.metric_second_sonic,
                               paired.field.metric_second_sonic, atol=1e-10)


def test_wilson_gprime_is_derived_analytically_from_bprime() -> None:
    from matrix_trinity import wilson_metric_first_from_b_prime

    b = np.zeros((1, 6))
    b[0, 0] = 2.0
    b_prime = np.zeros((1, 6, 6))
    b_prime[0, 0, 0] = 1.0
    tangent = np.zeros((6, 1))
    tangent[0, 0] = 0.5
    derivative = wilson_metric_first_from_b_prime(
        b, b_prime, tangent, np.array((1.0, 2.0)))
    np.testing.assert_allclose(derivative, np.array([[[2.0]]]))


def test_general_hessian_acquisition_accepts_b_and_bprime_providers() -> None:
    slope = 0.1
    points = []

    def geometry(s):
        return np.array(((float(s[0]), 0.0, 0.0), (0.0, 1.0, 0.0)))

    def b_matrix(s):
        points.append(float(s[0]))
        row = np.zeros((1, 6))
        row[0, 0] = 1.0 + slope * s[0]
        return row

    def b_prime(_s):
        value = np.zeros((1, 6, 6))
        value[0, 0, 0] = slope
        return value

    def metric(s):
        return np.diag(((1.0 + slope * s[0]) ** 2, 1.0, 1.0))

    options = dict(
        hessian_at_s=lambda _: np.array([[0.03]]), metric_at_s=metric,
        geometry_at_s=geometry, masses_amu=np.ones(2), coordinate_count=1,
        rotational_dof=2, step_dimensionless=0.16, fermi_only=True,
        single_mode_only=True, return_field=True,
    )
    from_bprime = acquire_sonic_vpt2_from_hessians(
        **options, b_matrix_at_s=b_matrix, b_prime_cartesian_at_s=b_prime,
    )
    from_gprime = acquire_sonic_vpt2_from_hessians(
        **options,
        metric_first_at_s=lambda s: np.array([[[
            2 * slope * (1.0 + slope * s[0])
        ]]]),
    )
    np.testing.assert_allclose(
        from_bprime.field.metric_second_sonic,
        from_gprime.field.metric_second_sonic,
        atol=1e-10,
    )
    assert len(points) == 3
    assert from_bprime.acquisition["metric_first_evaluations"] == 3


def test_sparse_gvpt2_candidates_equal_exhaustive_classification() -> None:
    from matrix_trinity.curvilinear_vpt2 import (
        _candidate_state_pairs, _gvpt2_states, _resonance_kind,
    )

    states = _gvpt2_states(4, 3, 100)
    sparse = set(_candidate_state_pairs(states, 3))
    exhaustive = {
        (i, j, kind)
        for i, left in enumerate(states)
        for j, right in enumerate(states)
        if j > i
        for kind in (_resonance_kind(left, right),)
        if kind is not None
    }
    assert sparse == exhaustive


def test_tars_canonical_operator_terms_preserve_curvilinear_couplings() -> None:
    from itertools import permutations

    from matrix_trinity.curvilinear_vpt2 import (
        _canonical_cubic_terms, _canonical_quartic_terms,
        _cubic_couplings, _quartic_couplings,
    )

    rng = np.random.default_rng(1803)
    n = 3
    f3 = rng.normal(size=(n,) * 3)
    f3 = sum(np.transpose(f3, axes) for axes in permutations(range(3))) / 6
    f4 = rng.normal(size=(n,) * 4)
    f4 = sum(np.transpose(f4, axes) for axes in permutations(range(4))) / 24
    g1 = rng.normal(size=(n,) * 3)
    g2 = rng.normal(size=(n,) * 4)
    cubic_terms = _canonical_cubic_terms(f3, g1, 0.0)
    quartic_terms = _canonical_quartic_terms(f4, g2)
    for state in ((0, 0, 0), (1, 0, 2), (2, 1, 0)):
        for reference, compiled in (
            (_cubic_couplings(state, f3, g1, 0.0),
             _cubic_couplings(state, f3, g1, 0.0, terms=cubic_terms)),
            (_quartic_couplings(state, f4, g2),
             _quartic_couplings(state, f4, g2, terms=quartic_terms)),
        ):
            for target in reference.keys() | compiled.keys():
                assert compiled.get(target, 0j) == pytest.approx(
                    reference.get(target, 0j), abs=1e-11,
                )


def test_tars_style_polyad_diagnostics_count_only_selected_edges() -> None:
    frequencies = np.array([1000.0, 1990.0])
    cubic = np.zeros((2,) * 3)
    cubic[0, 0, 1] = cubic[0, 1, 0] = cubic[1, 0, 0] = 90.0
    result = solve_sonic_gvpt2(
        _modal_field(frequencies, cubic, np.zeros((2,) * 4)),
        max_quanta=2, resonance_policy="fermi_auto",
        fermi_basis_policy="tars_auto",
    )
    info = result.diagnostics
    assert info["candidate_pair_count"] >= info["accepted_pair_count"] == 1
    assert info["resonant_block_count"] == 1
    assert info["largest_polyad_dimension"] == 2
    assert info["canonical_cubic_term_count"] > 0
    assert info["canonical_quartic_term_count"] == 0
    assert all(value >= 0 for value in info["timings_s"].values())


def test_complete_gvpt2_field_restart_roundtrip(tmp_path) -> None:
    from matrix_trinity import (
        SonicAcquiredField, read_sonic_gvpt2_restart, write_sonic_gvpt2_restart,
    )

    field = _modal_field(np.array([1000.0, 1400.0]), np.zeros((2,) * 3),
                         np.zeros((2,) * 4))
    acquired = SonicAcquiredField(field, {"quartic_coverage": "complete F_ijkl",
                                          "hessian_evaluations": 9})
    path = write_sonic_gvpt2_restart(tmp_path / "field.npz", acquired)
    loaded = read_sonic_gvpt2_restart(path)
    assert loaded.acquisition == acquired.acquisition
    assert loaded.field.pseudopotential_cm == field.pseudopotential_cm
    assert np.array_equal(loaded.field.harmonic_sonic, field.harmonic_sonic)
    assert solve_sonic_gvpt2(loaded.field).fundamentals_cm == pytest.approx(
        solve_sonic_gvpt2(field).fundamentals_cm
    )


def test_gvpt2_ir_and_raman_intensity_borrowing() -> None:
    from matrix_trinity import SonicPropertyDerivatives, sonic_gvpt2_spectrum

    frequencies = np.array([1000.0, 1990.0])
    f3q = np.zeros((2,) * 3)
    f3q[0, 0, 1] = f3q[0, 1, 0] = f3q[1, 0, 0] = 90.0
    result = solve_sonic_gvpt2(_modal_field(frequencies, f3q, np.zeros((2,) * 4)),
                               max_quanta=2)
    dipole = np.zeros((3, 2))
    dipole[0, 1] = 1.0
    polarizability = np.zeros((6, 2))
    polarizability[0, 1] = 1.0
    spectrum = sonic_gvpt2_spectrum(
        result, dipole=SonicPropertyDerivatives(dipole),
        polarizability=SonicPropertyDerivatives(polarizability),
        transition_order="first",
    )
    overtone = spectrum.states.index((2, 0))
    fundamental = spectrum.states.index((0, 1))
    assert spectrum.ir_intensities_km_mol[overtone] > 0.0
    assert spectrum.ir_intensities_km_mol[fundamental] > 0.0
    assert spectrum.raman_strength_ang6[overtone] > 0.0
    assert spectrum.raman_strength_ang6[fundamental] > 0.0
    assert np.sum(spectrum.dipole_moments_au**2) == pytest.approx(0.5)


def test_gvpt2_cubic_mechanical_intensity_borrowing() -> None:
    from matrix_trinity import SonicPropertyDerivatives, sonic_gvpt2_spectrum

    frequencies = np.array([1000.0, 2300.0])
    cubic = np.zeros((2,) * 3)
    cubic[0, 0, 1] = cubic[0, 1, 0] = cubic[1, 0, 0] = 90.0
    field = _modal_field(frequencies, cubic, np.zeros((2,) * 4))
    result = solve_sonic_gvpt2(field, max_quanta=2)
    assert not result.blocks
    dipole = np.zeros((3, 2))
    dipole[0, 1] = 1.0
    property_field = SonicPropertyDerivatives(dipole)
    direct = sonic_gvpt2_spectrum(result, dipole=property_field, transition_order="first")
    corrected = sonic_gvpt2_spectrum(result, dipole=property_field, field=field,
                                     transition_order="first")
    overtone = corrected.states.index((2, 0))
    assert direct.ir_intensities_km_mol[overtone] == pytest.approx(0.0)
    assert corrected.ir_intensities_km_mol[overtone] > 0.0
    assert corrected.mechanical_correction == "cubic-first-order"


def test_gvpt2_harmonic_ir_limit_uses_matrix_conversion() -> None:
    from matrix_trinity import SonicPropertyDerivatives, sonic_gvpt2_spectrum

    frequency = 1000.0
    field = _modal_field(np.array([frequency]), np.zeros((1,) * 3), np.zeros((1,) * 4))
    result = solve_sonic_gvpt2(field, max_quanta=2)
    gamma = np.sqrt(frequency * CM_PER_HARTREE) / HESSIAN_EIGENVALUE_TO_CM
    dipole = SonicPropertyDerivatives(np.array([[1 / gamma], [0.0], [0.0]]))
    spectrum = sonic_gvpt2_spectrum(result, dipole=dipole, transition_order="first")
    index = spectrum.states.index((1,))
    assert spectrum.ir_intensities_km_mol[index] == pytest.approx(974.8802)


def test_property_gradient_stencil_recovers_all_distinct_third_derivative() -> None:
    from itertools import permutations

    from matrix_trinity import acquire_modal_property_derivatives_from_gradients

    first = np.arange(9.0).reshape((3, 3)) / 10
    second = np.zeros((3, 3, 3))
    second[0, 0, 1] = second[0, 1, 0] = 0.2
    third = np.zeros((3, 3, 3, 3))
    for indices in permutations((0, 1, 2)):
        third[(0, *indices)] = 0.15
    calls = []

    def gradient(s: np.ndarray) -> np.ndarray:
        calls.append(s.copy())
        return first + np.einsum("cij,j->ci", second, s) + 0.5 * np.einsum(
            "cijk,j,k->ci", third, s, s
        )

    acquired = acquire_modal_property_derivatives_from_gradients(
        gradient, np.eye(3), component_count=3,
    )
    assert len(calls) == 19
    assert acquired.first == pytest.approx(first)
    assert acquired.second == pytest.approx(second)
    assert acquired.third == pytest.approx(third)


def test_single_mode_property_gradient_stencil_keeps_semidiagonal_cubic() -> None:
    from itertools import permutations

    from matrix_trinity import acquire_modal_property_derivatives_from_gradients

    third = np.zeros((3, 3, 3, 3))
    for indices in set(permutations((0, 1, 1))):
        third[(0, *indices)] = 0.15
    for indices in permutations((0, 1, 2)):
        third[(0, *indices)] = 0.20
    calls = []

    def gradient(s):
        calls.append(np.asarray(s).copy())
        return 0.5 * np.einsum("cijk,j,k->ci", third, s, s)

    acquired = acquire_modal_property_derivatives_from_gradients(
        gradient, np.eye(3), component_count=3, single_mode_only=True,
    )
    assert len(calls) == 7
    assert all(np.count_nonzero(abs(s) > 1e-14) <= 1 for s in calls)
    for indices in set(permutations((0, 1, 1))):
        assert acquired.third[(0, *indices)] == pytest.approx(0.15)
    assert acquired.third[0, 0, 1, 2] == 0.0


def test_sonic_hdcpt2_thermochemistry_includes_vg_in_absolute_partition() -> None:
    from dataclasses import replace

    from matrix_trinity import solve_sonic_hdcpt2

    field = _modal_field(np.array([1000.0]), np.zeros((1,) * 3), np.zeros((1,) * 4))
    baseline = solve_sonic_hdcpt2(field, temperatures_K=(298.15,))
    shifted = solve_sonic_hdcpt2(replace(field, pseudopotential_cm=7.0),
                                  temperatures_K=(298.15,))
    assert baseline.fundamentals_cm == pytest.approx([1000.0])
    assert shifted.fundamentals_cm == pytest.approx(baseline.fundamentals_cm)
    assert shifted.zero_point_cm - baseline.zero_point_cm == pytest.approx(7.0)
    assert shifted.log_partition_vibrational[0] < baseline.log_partition_vibrational[0]
    assert shifted.internal_energy_kj_mol[0] > baseline.internal_energy_kj_mol[0]
    assert shifted.entropy_j_mol_K == pytest.approx(baseline.entropy_j_mol_K)


def test_sonic_hdcpt2_smooths_fermi_denominator_with_kinetic_cubic() -> None:
    from dataclasses import replace

    from matrix_trinity import solve_sonic_hdcpt2

    frequencies = np.array([1000.0, 2000.0])
    field = _modal_field(frequencies, np.zeros((2,) * 3), np.zeros((2,) * 4))
    kinetic = np.zeros((2,) * 3)
    kinetic[0, 0, 1] = 30.0
    gamma = np.sqrt(frequencies * CM_PER_HARTREE) / HESSIAN_EIGENVALUE_TO_CM
    scale = HESSIAN_EIGENVALUE_TO_CM**2 / CM_PER_HARTREE
    kinetic_s = np.einsum("ijk,k,i,j->ijk", kinetic, gamma, 1 / gamma, 1 / gamma) / scale
    coupled = replace(field, metric_first_sonic=kinetic_s)
    result = solve_sonic_hdcpt2(coupled, temperatures_K=(298.15,))
    assert np.all(np.isfinite(result.fundamentals_cm))
    assert np.all(np.isfinite(result.x_matrix_cm))
    assert result.zero_point_cm != pytest.approx(1500.0)


def test_sonic_hdcpt2_exact_degeneracy_uses_symmetric_principal_value() -> None:
    from matrix_trinity import solve_sonic_hdcpt2

    def solve(offset: float):
        frequencies = np.array([1000.0, 2000.0 + offset])
        cubic = np.zeros((2,) * 3)
        cubic[0, 0, 1] = cubic[0, 1, 0] = cubic[1, 0, 0] = 90.0
        return solve_sonic_hdcpt2(
            _modal_field(frequencies, cubic, np.zeros((2,) * 4)),
            partition_model="oscillator", temperatures_K=(298.15,),
        )

    below, exact, above = solve(-1e-6), solve(0.0), solve(1e-6)
    assert exact.degenerate_pair_count > 0
    assert below.degenerate_pair_count == above.degenerate_pair_count == 0
    assert exact.fundamentals_cm[1] == pytest.approx(
        (below.fundamentals_cm[1] + above.fundamentals_cm[1]) / 2, abs=1e-5,
    )
    # Diabatic state labels still exchange at a crossing; physical levels
    # require the coupled GVPT2 eigenvalues.
    assert above.fundamentals_cm[1] - below.fundamentals_cm[1] > 40.0


def test_gvpt2_adiabatic_partition_is_continuous_through_fermi_crossing() -> None:
    from matrix_trinity import solve_sonic_gvpt2_thermochemistry

    partitions = []
    for offset in (-1e-4, 0.0, 1e-4):
        frequencies = np.array([1000.0, 2000.0 + offset])
        cubic = np.zeros((2,) * 3)
        cubic[0, 0, 1] = cubic[0, 1, 0] = cubic[1, 0, 0] = 90.0
        field = _modal_field(frequencies, cubic, np.zeros((2,) * 4))
        levels = solve_sonic_gvpt2(field, max_quanta=3)
        partitions.append(solve_sonic_gvpt2_thermochemistry(
            levels, temperatures_K=(2000.0,),
        ))
    below, exact, above = partitions
    assert exact.partition_state_count == 10
    assert exact.log_partition_vibrational[0] == pytest.approx(
        (below.log_partition_vibrational[0] + above.log_partition_vibrational[0]) / 2,
        abs=1e-8,
    )
    assert 0 <= exact.highest_shell_fraction[0] <= 1


def test_sonic_hdcpt2_effective_x_partition_uses_multiquantum_levels() -> None:
    from matrix_trinity import solve_sonic_hdcpt2

    field = _one_mode_field(quartic_cm=80.0)
    result = solve_sonic_hdcpt2(
        field, temperatures_K=(2000.0,), max_total_quanta=6,
    )
    oscillator = solve_sonic_hdcpt2(
        field, temperatures_K=(2000.0,), partition_model="oscillator",
    )
    from matrix_chem import Phy, get_physical_constants

    constants = get_physical_constants()
    hc_over_k = constants[Phy.PLANCK] * constants[Phy.C_LIGHT] / constants[Phy.BOLTZMANN]
    occupations = np.arange(7, dtype=float)
    energies = (occupations * result.fundamentals_cm[0]
                + occupations * (occupations - 1) * result.x_matrix_cm[0, 0])
    weights = np.exp(-hc_over_k * energies / 2000.0)
    expected_log_q = -hc_over_k * result.zero_point_cm / 2000.0 + np.log(weights.sum())
    assert result.partition_model == "effective_x"
    assert result.partition_state_count == 7
    assert result.partition_tail_fraction[0] == pytest.approx(weights[-1] / weights.sum())
    assert result.log_partition_vibrational[0] == pytest.approx(expected_log_q)
    assert result.log_partition_vibrational[0] != pytest.approx(
        oscillator.log_partition_vibrational[0]
    )


def test_matched_spt_tail_replaces_explicit_levels_without_double_counting() -> None:
    from matrix_chem import Phy, get_physical_constants
    from matrix_trinity import solve_sonic_hdcpt2

    field = _one_mode_field(quartic_cm=80.0)
    temperatures = (600.0, 2000.0)
    spt = solve_sonic_hdcpt2(
        field, temperatures_K=temperatures,
        partition_model="matched_spt", max_total_quanta=0,
    )
    harmonic_product = solve_sonic_hdcpt2(
        field, temperatures_K=temperatures, partition_model="oscillator",
    )
    assert spt.log_partition_vibrational == pytest.approx(
        harmonic_product.log_partition_vibrational,
    )
    assert spt.partition_tail_frequencies_cm == pytest.approx(
        spt.fundamentals_cm[None, :],
    )

    matched = solve_sonic_hdcpt2(
        field, temperatures_K=temperatures,
        partition_model="matched_spt", max_total_quanta=3,
    )
    fundamentals = matched.fundamentals_cm[0]
    xii = matched.x_matrix_cm[0, 0]
    omega = fundamentals + 4 * xii
    constants = get_physical_constants()
    hc_over_k = constants[Phy.PLANCK] * constants[Phy.C_LIGHT] / constants[Phy.BOLTZMANN]
    for index, temperature in enumerate(temperatures):
        beta = hc_over_k / temperature
        occupations = np.arange(4)
        explicit = occupations * fundamentals + xii * occupations * (occupations - 1)
        expected = (
            np.exp(-beta * explicit).sum()
            + np.exp(-beta * explicit[-1]) * np.exp(-beta * omega)
            / (1 - np.exp(-beta * omega))
        )
        assert matched.log_partition_vibrational[index] == pytest.approx(
            -beta * matched.zero_point_cm + np.log(expected),
        )
        assert 0 < matched.partition_tail_fraction[index] < 1
    assert matched.partition_tail_frequencies_cm == pytest.approx(np.array([[omega]]))
    assert matched.partition_tail_anchor_states == pytest.approx(np.array([[3]]))


def test_matched_spt_disjoint_coupled_two_mode_tails() -> None:
    from matrix_chem import Phy, get_physical_constants
    from matrix_trinity import solve_sonic_hdcpt2

    quartic = np.zeros((2,) * 4)
    for axes in set(__import__("itertools").permutations((0, 0, 1, 1))):
        quartic[axes] = 40.0
    field = _modal_field(np.array([1000.0, 1500.0]), np.zeros((2,) * 3), quartic)
    result = solve_sonic_hdcpt2(
        field, partition_model="matched_spt", max_total_quanta=1,
        temperatures_K=(1200.0,),
    )
    f0, f1 = result.fundamentals_cm
    x01 = result.x_matrix_cm[0, 1]
    constants = get_physical_constants()
    beta = (constants[Phy.PLANCK] * constants[Phy.C_LIGHT]
            / (constants[Phy.BOLTZMANN] * 1200.0))
    r0, r1, coupled_r1 = np.exp(-beta * np.array((f0, f1, f1 + x01)))
    # The first cone starts at |1,0> and admits both additional modes;
    # the second starts at |0,1> and admits only the second mode.
    expected = 1 + r0 + r1 + r0 * (
        1 / ((1 - r0) * (1 - coupled_r1)) - 1
    ) + r1 * (1 / (1 - r1) - 1)
    assert result.log_partition_vibrational[0] == pytest.approx(
        -beta * result.zero_point_cm + np.log(expected),
    )
    assert result.partition_state_count == 3
    assert result.partition_tail_anchor_states == pytest.approx(
        np.array([[1, 0], [0, 1]]),
    )


def test_water_sonic_field_matches_independent_tars_vpt2_and_gvpt2() -> None:
    import json
    from pathlib import Path

    source = json.loads((Path(__file__).parent / "fixtures/trinity/water_gfn2_sonic_tars.json").read_text())
    field = SonicVPT2Input(
        **{name: np.asarray(value) for name, value in source["field"].items()},
        pseudopotential_cm=source["pseudopotential_cm"],
    )
    reference = source["tars_reference"]
    assert np.max(abs(field.metric_first_sonic)) > 0
    assert np.max(abs(field.metric_second_sonic)) > 0
    assert field.pseudopotential_cm != 0
    vpt2 = solve_sonic_vpt2(field)
    gvpt2 = solve_sonic_gvpt2(field, max_quanta=3)
    assert vpt2.fundamentals_cm == pytest.approx(reference["vpt2_fundamentals_cm"], abs=1e-6)
    assert gvpt2.fundamentals_cm == pytest.approx(reference["gvpt2_fundamentals_cm"], abs=1e-6)
    assert len([item for item in gvpt2.resonances if item["decision"] == "accepted"]) == reference["accepted_resonances"]
    for block in gvpt2.blocks:
        states = sorted(list(gvpt2.states[index]) for index in block["indices"])
        matching = [item for item in reference["gvpt2_blocks"]
                    if sorted(item["states"]) == states]
        assert len(matching) == 1
        assert block["eigenvalues_cm"] == pytest.approx(matching[0]["eigenvalues_cm"], abs=2e-5)


def test_water_strong_polyad_intensity_borrowing_against_tars() -> None:
    import json
    from pathlib import Path

    from matrix_trinity import SonicPropertyDerivatives, sonic_gvpt2_spectrum
    from matrix_trinity.gvpt2_spectroscopy import IR_TRANSITION_FACTOR, _raman_strength

    source = json.loads((Path(__file__).parent / "fixtures/trinity/water_gfn2_sonic_tars.json").read_text())
    field = SonicVPT2Input(
        **{name: np.asarray(value) for name, value in source["field"].items()},
        pseudopotential_cm=source["pseudopotential_cm"],
    )
    result = solve_sonic_gvpt2(field, max_quanta=3)
    reference = source["tars_reference"]
    assert [list(state) for state in result.states] == reference["state_order"]
    properties = source["property_derivatives"]
    dipole = SonicPropertyDerivatives(**{key: np.asarray(value) for key, value in properties["dipole"].items()})
    polarizability = SonicPropertyDerivatives(**{key: np.asarray(value) for key, value in properties["polarizability"].items()})
    spectrum = sonic_gvpt2_spectrum(result, dipole=dipole, polarizability=polarizability,
                                     field=field, transition_order="first")
    tars_dipole = spectrum.polyad_eigenvectors.T @ np.asarray(reference["dipole_basis_moments_au"])
    tars_raman = spectrum.polyad_eigenvectors.T @ np.asarray(reference["raman_basis_tensors_au"])
    tars_ir = IR_TRANSITION_FACTOR * spectrum.transition_energies_cm * np.sum(tars_dipole**2, axis=1)
    tars_raman_strength = _raman_strength(tars_raman)
    for state in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
        index = result.states.index(state)
        assert spectrum.ir_intensities_km_mol[index] == pytest.approx(tars_ir[index], rel=0.04)
        assert spectrum.raman_strength_ang6[index] == pytest.approx(tars_raman_strength[index], rel=0.02)
    borrowed = result.states.index((0, 2, 0))
    assert spectrum.ir_intensities_km_mol[borrowed] == pytest.approx(tars_ir[borrowed], rel=0.12)


def _one_mode_field(
    *, frequency_cm: float = 1000.0, cubic_cm: float = 0.0,
    quartic_cm: float = 0.0, metric_first_cm: float = 0.0,
    metric_second_cm: float = 0.0, pseudopotential_cm: float = 0.0,
) -> SonicVPT2Input:
    # The SONIC coordinate is already mass-normalized (G = 1 amu^-1),
    # but is not dimensionless; all higher derivatives are converted below.
    f2 = (frequency_cm / HESSIAN_EIGENVALUE_TO_CM) ** 2
    gamma = np.sqrt(frequency_cm * CM_PER_HARTREE) / HESSIAN_EIGENVALUE_TO_CM
    metric_scale = HESSIAN_EIGENVALUE_TO_CM**2 / CM_PER_HARTREE
    return SonicVPT2Input(
        harmonic_sonic=np.array([[f2]]),
        cubic_sonic=np.array([[[cubic_cm * gamma**3 / CM_PER_HARTREE]]]),
        quartic_sonic=np.array([[[[quartic_cm * gamma**4 / CM_PER_HARTREE]]]]),
        metric_sonic=np.array([[1.0]]),
        metric_first_sonic=np.array([[[metric_first_cm / (metric_scale * gamma)]]]),
        metric_second_sonic=np.array([[[[metric_second_cm / metric_scale]]]]),
        pseudopotential_cm=pseudopotential_cm,
    )


def test_sonic_vpt2_harmonic_limit_and_pseudopotential() -> None:
    result = solve_sonic_vpt2(_one_mode_field(pseudopotential_cm=3.5))
    assert result.representation == "nonredundant-sonic-gf"
    assert result.frequencies_cm == pytest.approx([1000.0])
    assert result.zero_point_cm == pytest.approx(503.5)
    assert result.fundamentals_cm == pytest.approx([1000.0])


def test_sonic_vpt2_quartic_and_kinetic_terms() -> None:
    result = solve_sonic_vpt2(_one_mode_field(
        quartic_cm=80.0, metric_second_cm=16.0, pseudopotential_cm=2.0,
    ))
    # <0|q^4|0> = 3/4, <1|q^4|1> = 15/4;
    # <0|p q^2 p|0> = 3/4, <1|p q^2 p|1> = 7/4.
    assert result.quartic_kinetic_energies_cm[0] == pytest.approx(
        80.0 * 3 / 96 + 16.0 * 3 / 16 + 2.0
    )
    assert result.fundamentals_cm[0] == pytest.approx(
        1000.0 + 80.0 / 8 + 16.0 / 4
    )


def test_sonic_vpt2_kinetic_cubic_changes_second_order_energy() -> None:
    potential = solve_sonic_vpt2(_one_mode_field(cubic_cm=60.0))
    combined = solve_sonic_vpt2(_one_mode_field(
        cubic_cm=60.0, metric_first_cm=18.0,
    ))
    assert combined.zero_point_cm != pytest.approx(potential.zero_point_cm)
    assert combined.fundamentals_cm[0] != pytest.approx(potential.fundamentals_cm[0])


def test_sonic_vpt2_matches_independent_oscillator_matrix_perturbation() -> None:
    frequency, cubic, quartic, first, second, vg = 900.0, 55.0, 40.0, 17.0, 6.0, 2.5
    field = _one_mode_field(
        frequency_cm=frequency, cubic_cm=cubic, quartic_cm=quartic,
        metric_first_cm=first, metric_second_cm=second, pseudopotential_cm=vg,
    )
    actual = solve_sonic_vpt2(field)
    size = 10
    annihilation = np.diag(np.sqrt(np.arange(1, size)), 1)
    creation = annihilation.T
    q = (creation + annihilation) / np.sqrt(2)
    p = 1j * (creation - annihilation) / np.sqrt(2)
    h1 = cubic * np.linalg.matrix_power(q, 3) / 6 + first * p @ q @ p / 2
    h2 = (
        quartic * np.linalg.matrix_power(q, 4) / 24
        + second * p @ q @ q @ p / 4
        + vg * np.eye(size)
    )
    energies = []
    for state in (0, 1):
        correction = sum(
            abs(h1[other, state]) ** 2 / ((state - other) * frequency)
            for other in range(size) if other != state
        )
        energies.append(
            frequency * (state + 0.5) + h2[state, state].real + correction
        )
    assert actual.zero_point_cm == pytest.approx(energies[0])
    assert actual.fundamentals_cm[0] == pytest.approx(energies[1] - energies[0])


def test_sonic_vpt2_is_invariant_under_linear_sonic_rescaling() -> None:
    original = _one_mode_field(
        cubic_cm=50.0, quartic_cm=70.0,
        metric_first_cm=12.0, metric_second_cm=5.0,
    )
    scale = 1.7
    rescaled = SonicVPT2Input(
        harmonic_sonic=original.harmonic_sonic / scale**2,
        cubic_sonic=original.cubic_sonic / scale**3,
        quartic_sonic=original.quartic_sonic / scale**4,
        metric_sonic=original.metric_sonic * scale**2,
        metric_first_sonic=original.metric_first_sonic * scale,
        metric_second_sonic=original.metric_second_sonic,
        pseudopotential_cm=original.pseudopotential_cm,
    )
    actual = solve_sonic_vpt2(original)
    equivalent = solve_sonic_vpt2(rescaled)
    assert equivalent.zero_point_cm == pytest.approx(actual.zero_point_cm)
    assert equivalent.fundamentals_cm == pytest.approx(actual.fundamentals_cm)


def test_sonic_vpt2_requires_complete_kinetic_field() -> None:
    original = _one_mode_field()
    with pytest.raises(ValueError, match="complete F2/F3/F4 and G/G'/G''"):
        solve_sonic_vpt2(SonicVPT2Input(
            harmonic_sonic=original.harmonic_sonic,
            cubic_sonic=original.cubic_sonic,
            quartic_sonic=original.quartic_sonic,
            metric_sonic=original.metric_sonic,
            metric_first_sonic=original.metric_first_sonic,
            metric_second_sonic=np.zeros((1, 1, 1)),
            pseudopotential_cm=0.0,
        ))


def test_hessian_acquisition_also_derives_kinetics_and_podolsky_term() -> None:
    source = _one_mode_field(
        cubic_cm=45.0, quartic_cm=70.0,
        metric_first_cm=12.0, metric_second_cm=4.0,
    )
    f2 = source.harmonic_sonic[0, 0]
    f3 = source.cubic_sonic[0, 0, 0]
    f4 = source.quartic_sonic[0, 0, 0, 0]
    g1 = source.metric_first_sonic[0, 0, 0]
    g2 = source.metric_second_sonic[0, 0, 0, 0]

    def hessian(displacement: np.ndarray) -> np.ndarray:
        s = displacement[0]
        return np.array([[f2 + f3 * s + 0.5 * f4 * s**2]])

    def metric(displacement: np.ndarray) -> np.ndarray:
        s = displacement[0]
        return np.diag([1.0 + g1 * s + 0.5 * g2 * s**2, 1.0, 1.0, 1.0])

    acquired = acquire_sonic_vpt2_from_hessians(
        hessian_at_s=hessian, metric_at_s=metric, coordinate_count=1,
        step_dimensionless=0.01,
    )
    frequency = acquired.frequencies_cm[0]
    gamma = np.sqrt(frequency * CM_PER_HARTREE) / HESSIAN_EIGENVALUE_TO_CM
    metric_scale = HESSIAN_EIGENVALUE_TO_CM**2 / CM_PER_HARTREE
    first_q = metric_scale * gamma * g1
    second_q = metric_scale * g2
    expected_vg = (first_q**2 / frequency - 4 * second_q) / 32
    direct = solve_sonic_vpt2(SonicVPT2Input(
        harmonic_sonic=source.harmonic_sonic,
        cubic_sonic=source.cubic_sonic,
        quartic_sonic=source.quartic_sonic,
        metric_sonic=source.metric_sonic,
        metric_first_sonic=source.metric_first_sonic,
        metric_second_sonic=source.metric_second_sonic,
        pseudopotential_cm=expected_vg,
    ))
    assert acquired.acquisition["hessian_evaluations"] == 3
    assert acquired.acquisition["metric_evaluations"] == 3
    assert acquired.acquisition["pseudopotential_cm"] == pytest.approx(expected_vg, abs=1e-5)
    assert acquired.zero_point_cm == pytest.approx(direct.zero_point_cm, abs=1e-5)
    assert acquired.fundamentals_cm == pytest.approx(direct.fundamentals_cm, abs=1e-5)


def test_hessian_acquisition_uses_sonic_gf_modes_and_mixed_metric_points() -> None:
    f2 = np.array([[0.045, 0.006], [0.006, 0.027]])
    f3 = np.zeros((2, 2, 2))
    f3[0, 0, 1] = f3[0, 1, 0] = f3[1, 0, 0] = 0.003
    f4 = np.zeros((2, 2, 2, 2))
    for axes in set(__import__("itertools").permutations((0, 0, 1, 1))):
        f4[axes] = 0.002
    full_metric = np.diag([1.0, 1.0, 1.0, 1.0, 1.0])
    full_metric[:2, :2] = np.array([[1.0, 0.12], [0.12, 1.2]])

    def hessian(displacement: np.ndarray) -> np.ndarray:
        return f2 + np.einsum("ijk,k->ij", f3, displacement) + 0.5 * np.einsum(
            "ijkl,k,l->ij", f4, displacement, displacement
        )

    def metric(displacement: np.ndarray) -> np.ndarray:
        result = full_metric.copy()
        result[0, 1] += 0.08 * displacement[0] * displacement[1]
        result[1, 0] = result[0, 1]
        return result

    acquired = acquire_sonic_vpt2_from_hessians(
        hessian_at_s=hessian, metric_at_s=metric, coordinate_count=2,
    )
    assert acquired.acquisition["hessian_evaluations"] == 5
    assert acquired.acquisition["metric_evaluations"] == 9
    assert not np.allclose(acquired.sonic_modes, np.eye(2))
    assert np.all(np.isfinite(acquired.fundamentals_cm))


def test_mixed_metric_derivative_enters_sonic_vpt2_energy() -> None:
    f2 = np.diag([0.04, 0.07])
    metric2 = np.zeros((2, 2, 2, 2))
    for i, j in ((0, 1), (1, 0)):
        for k, l in ((0, 1), (1, 0)):
            metric2[i, j, k, l] = 0.02

    def full_metric(displacement: np.ndarray) -> np.ndarray:
        result = np.eye(5)
        result[0, 1] = result[1, 0] = 0.02 * displacement[0] * displacement[1]
        return result

    acquired = acquire_sonic_vpt2_from_hessians(
        hessian_at_s=lambda _: f2,
        metric_at_s=full_metric,
        coordinate_count=2,
    )
    direct = solve_sonic_vpt2(SonicVPT2Input(
        harmonic_sonic=f2,
        cubic_sonic=np.zeros((2, 2, 2)),
        quartic_sonic=np.zeros((2, 2, 2, 2)),
        metric_sonic=np.eye(2),
        metric_first_sonic=np.zeros((2, 2, 2)),
        metric_second_sonic=metric2,
        pseudopotential_cm=0.0,
    ))
    assert abs(acquired.zero_point_cm - sum(acquired.frequencies_cm) / 2) > 1e-4
    assert acquired.zero_point_cm == pytest.approx(direct.zero_point_cm, abs=1e-6)
    assert acquired.fundamentals_cm == pytest.approx(direct.fundamentals_cm, abs=1e-6)


def test_hessian_acquisition_requires_full_rovibrational_metric() -> None:
    with pytest.raises(ValueError, match="full rovibrational metric"):
        acquire_sonic_vpt2_from_hessians(
            hessian_at_s=lambda _: np.eye(1),
            metric_at_s=lambda _: np.eye(1),
            coordinate_count=1,
        )


def test_trinity_builds_full_metric_from_body_fixed_sonic_geometry() -> None:
    reference = np.array([
        [0.0, 0.0, 0.0],
        [0.0, 1.4, 1.1],
        [0.0, -1.4, 1.1],
    ])
    tangents = np.zeros((3, 3, 3))
    tangents[0, 1] = [0.0, 1.4, 1.1]
    tangents[1, 2] = [0.0, -1.4, 1.1]
    tangents[2, 1] = [0.0, -1.1, 1.4]
    tangents[2, 2] = [0.0, 1.1, 1.4]

    def geometry(displacement: np.ndarray) -> np.ndarray:
        return reference + np.einsum("i,ijk->jk", displacement, tangents)

    metric = sonic_rovibrational_metric(
        geometry, np.zeros(3), np.array([16.0, 1.0, 1.0]),
    )
    assert metric.shape == (6, 6)
    assert np.min(np.linalg.eigvalsh(metric)) > 0
    result = acquire_sonic_vpt2_from_hessians(
        hessian_at_s=lambda _: np.diag([0.05, 0.06, 0.08]),
        geometry_at_s=geometry,
        masses_amu=np.array([16.0, 1.0, 1.0]),
        coordinate_count=3,
    )
    assert result.acquisition["metric_source"] == "body-fixed geometry t-vectors"
    assert np.all(np.isfinite(result.fundamentals_cm))


def test_cartesian_hessian_adapter_transforms_at_every_sonic_point() -> None:
    reference = np.array([
        [0.0, 0.0, 0.0], [0.0, 1.4, 1.1], [0.0, -1.4, 1.1],
    ])
    tangents = np.zeros((3, 3, 3))
    tangents[0, 1] = [0.0, 1.4, 1.1]
    tangents[1, 2] = [0.0, -1.4, 1.1]
    tangents[2, 1] = [0.0, -1.1, 1.4]
    tangents[2, 2] = [0.0, 1.1, 1.4]
    transform = tangents.reshape((3, 9)).T
    force = np.diag([0.05, 0.06, 0.08])
    inverse = np.linalg.pinv(transform)
    cartesian_hessian = inverse.T @ force @ inverse
    calls = []

    def geometry(displacement: np.ndarray) -> np.ndarray:
        return reference + np.einsum("i,ijk->jk", displacement, tangents)

    def evaluate(xyz_angstrom: np.ndarray) -> SimpleNamespace:
        from matrix_chem import BOHR_TO_ANGSTROM

        xyz = xyz_angstrom / BOHR_TO_ANGSTROM
        calls.append(xyz.copy())
        displacement = (xyz - reference).reshape(-1)
        gradient = cartesian_hessian @ displacement
        return SimpleNamespace(
            energy_hartree=0.5 * displacement @ gradient,
            gradient_hartree_per_bohr=gradient,
            hessian_hartree_per_bohr2=cartesian_hessian,
        )

    direct = acquire_sonic_vpt2_from_hessians(
        hessian_at_s=lambda _: force,
        geometry_at_s=geometry,
        masses_amu=np.array([16.0, 1.0, 1.0]),
        coordinate_count=3,
    )
    adapted = acquire_sonic_vpt2_from_cartesian_evaluator(
        geometry_at_s=geometry,
        masses_amu=np.array([16.0, 1.0, 1.0]),
        evaluator=evaluate,
        coordinate_count=3,
        geometry_derivative_step_s=1e-3,
    )
    assert len(calls) == adapted.acquisition["hessian_evaluations"] == 7
    assert adapted.acquisition["gradient_cubic_estimates"]
    assert max(abs(value) for value in adapted.acquisition[
        "energy_gradient_diagonal_quartic_cm"]) < 1e-4
    assert adapted.zero_point_cm == pytest.approx(direct.zero_point_cm, abs=1e-5)
    assert adapted.fundamentals_cm == pytest.approx(direct.fundamentals_cm, abs=3e-5)
    gvpt2 = acquire_sonic_gvpt2_from_cartesian_evaluator(
        geometry_at_s=geometry, masses_amu=np.array([16.0, 1.0, 1.0]),
        evaluator=evaluate, coordinate_count=3, resonance_policy="none",
        geometry_derivative_step_s=1e-3,
    )
    assert gvpt2.acquisition["hessian_evaluations"] == 19
    assert len(calls) == 7 + 19
    assert gvpt2.fundamentals_cm == pytest.approx(adapted.fundamentals_cm, abs=1e-5)


def test_cartesian_adapter_keeps_gradient_curvature_off_equilibrium() -> None:
    reference = np.array([
        [0.0, 0.0, 0.0], [0.0, 1.4, 1.1], [0.0, -1.4, 1.1],
    ])
    tangents = np.zeros((3, 3, 3))
    tangents[0, 1] = [0.0, 1.4, 1.1]
    tangents[1, 2] = [0.0, -1.4, 1.1]
    tangents[2, 1] = [0.0, -1.1, 1.4]
    tangents[2, 2] = [0.0, 1.1, 1.4]
    transform = tangents.reshape((3, 9)).T
    force = np.diag([0.05, 0.06, 0.08])
    inverse = np.linalg.pinv(transform)
    cartesian_hessian = inverse.T @ force @ inverse
    curvature = 0.08

    def geometry(displacement: np.ndarray) -> np.ndarray:
        internal = np.asarray(displacement).copy()
        internal[0] += 0.5 * curvature * internal[0] ** 2
        return reference + np.einsum("i,ijk->jk", internal, tangents)

    def evaluate(xyz_angstrom: np.ndarray) -> SimpleNamespace:
        from matrix_chem import BOHR_TO_ANGSTROM

        xyz = xyz_angstrom / BOHR_TO_ANGSTROM
        return SimpleNamespace(
            gradient_hartree_per_bohr=cartesian_hessian @ (xyz - reference).reshape(-1),
            hessian_hartree_per_bohr2=cartesian_hessian,
        )

    def exact_internal_hessian(displacement: np.ndarray) -> np.ndarray:
        s = displacement[0]
        result = force.copy()
        result[0, 0] = force[0, 0] * (1 + 3 * curvature * s + 1.5 * curvature**2 * s**2)
        return result

    exact = acquire_sonic_vpt2_from_hessians(
        hessian_at_s=exact_internal_hessian,
        geometry_at_s=geometry,
        masses_amu=np.array([16.0, 1.0, 1.0]),
        coordinate_count=3,
    )
    adapted = acquire_sonic_vpt2_from_cartesian_evaluator(
        geometry_at_s=geometry,
        masses_amu=np.array([16.0, 1.0, 1.0]),
        evaluator=evaluate,
        coordinate_count=3,
        geometry_derivative_step_s=1e-3,
    )
    assert adapted.zero_point_cm == pytest.approx(exact.zero_point_cm, abs=3e-5)
    assert adapted.fundamentals_cm == pytest.approx(exact.fundamentals_cm, abs=1e-4)


def test_quartic_expectation_even_index_contraction_matches_full_scan():
    from matrix_trinity.curvilinear_vpt2 import _apply, _quartic_expectation

    rng = np.random.default_rng(71)
    n = 4
    g2 = rng.normal(size=(n,) * 4)
    f4 = np.zeros((n,) * 4)
    for state in ((0, 0, 0, 0), (1, 0, 2, 0), (2, 1, 0, 1)):
        reference = 0.3
        for i, j, k, l in np.argwhere(g2 != 0):
            if np.any(np.bincount((i, j, k, l), minlength=n) % 2):
                continue
            reference += float(g2[i, j, k, l]) * _apply(
                state, (("p", int(i)), ("q", int(k)),
                        ("q", int(l)), ("p", int(j))),
            ).get(state, 0j).real / 4
        assert _quartic_expectation(state, f4, g2, 0.3, 0.0) == pytest.approx(
            reference, abs=1e-12,
        )


def test_dd_deperturbs_only_the_resonant_denominator() -> None:
    from itertools import permutations

    from matrix_trinity.gvpt2_operator import GVPT2EffectiveOperator

    frequencies = np.array([500.0, 980.0, 1060.0])
    cubic = np.zeros((3,) * 3)
    for mode, derivative in ((1, 60.0), (2, 18.0)):
        for axes in set(permutations((0, 0, mode))):
            cubic[axes] = derivative
    field = _modal_field(frequencies, cubic, np.zeros((3,) * 4))
    a, b, overtone = (0, 1, 0), (0, 0, 1), (2, 0, 0)
    for policy in ("auto", "gdv"):
        one_leg = GVPT2EffectiveOperator(
            field, resonance_policy=policy, martin_threshold_cm=0.1)
        both_legs = GVPT2EffectiveOperator(
            field, resonance_policy=policy, martin_threshold_cm=0.001)
        va, vb = one_leg.cubic(a)[overtone], one_leg.cubic(b)[overtone]
        product = (va.conjugate() * vb).real
        assert one_leg.resonant_fermi(a, overtone, va)
        assert not one_leg.resonant_fermi(b, overtone, vb)
        assert both_legs.resonant_fermi(a, overtone, va)
        assert both_legs.resonant_fermi(b, overtone, vb)

        def one_intermediate(state, *, retain=True):
            return {overtone: {a: va, b: vb}[state]}

        one_leg.cubic = both_legs.cubic = one_intermediate
        assert one_leg.dd_coupling(a, b, "1-1") == pytest.approx(
            0.5 * product / 60.0)
        assert both_legs.dd_coupling(a, b, "1-1") == pytest.approx(0.0)


def test_automatic_dd_screens_the_normalized_overtone_combination_element() -> None:
    from itertools import permutations

    frequencies = np.array([930.0, 1000.0, 1040.0])
    overtone, combination = (0, 2, 0), (1, 0, 1)
    for coupling in (-2.80269, -2.87871):
        quartic = np.zeros((3,) * 4)
        for indices in set(permutations((1, 1, 0, 2))):
            quartic[indices] = 4 * np.sqrt(2.0) * coupling
        field = _modal_field(frequencies, np.zeros((3,) * 3), quartic)
        for policy in ("auto", "gdv"):
            for threshold, selected in ((3.0, False), (2.7, True)):
                result = solve_sonic_gvpt2(
                    field, max_quanta=2, resonance_policy=policy,
                    dd_coupling_threshold_cm=threshold,
                )
                i, j = sorted(result.states.index(state) for state in (overtone, combination))
                pair = next(record for record in result.resonances
                            if (record["i"], record["j"]) == (i, j))
                assert pair["coupling_cm"] == pytest.approx(coupling)
                assert pair["screening_coupling_cm"] == pytest.approx(abs(coupling))
                assert (pair["decision"] == "accepted") == selected
                assert any({i, j} <= set(block["indices"]) for block in result.blocks) == selected
