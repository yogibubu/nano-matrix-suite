import numpy as np

from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
from matrix_trinity.vibronic_vpt2 import SAMVPT2Field
from matrix_trinity.vibronic_variational import (
    FiniteVibrationalStates, embed_variational_states, solve_quartic_variational,
    variational_vibronic_transitions, harmonic_overlap_matrix,
)
from matrix_trinity.vibronic_spectator_rates import (
    VariationalSpectatorObservable, variational_spectator_nonradiative_rate,
)
from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR


def example(anharmonic=True):
    wi, wf = np.array([100.0, 125.0]), np.array([110.0, 140.0])
    angle = .25
    j = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    model = HarmonicVibronicModel(wi, wf, j, np.array([.7, .4]), 400.0,
                                 np.zeros(3), np.zeros((3, 2)))
    states = []
    for frequencies in (wi, wf):
        field = SAMVPT2Field(frequencies[:1], np.full((1,)*3, 10.0 if anharmonic else 0),
                            np.full((1,)*4, 6.0 if anharmonic else 0))
        solution = solve_quartic_variational(field, maximum_total_quanta=16, level_count=10)
        states.append(embed_variational_states(solution, frequencies, [0]))
    return model, *states


def test_spectator_observable_matches_explicit_excited_spectator_transitions():
    model, s0, t1 = example()
    observable = VariationalSpectatorObservable(model, s0, t1, [0.001])
    for n in (0, 1, 3):
        basis = s0.basis.copy()
        basis[:, 1] = n
        excited = FiniteVibrationalStates(basis, s0.energies_cm+125*n, s0.eigenvectors,
                                          s0.frequencies_cm, s0.diagnostics)
        exact = variational_vibronic_transitions(model, excited, t1, [0.001])
        sampled = observable.anharmonic(np.array([[n]]))[0]*GOLDEN_RULE_FACTOR
        assert np.isclose(sampled, exact['selected_rate_s_1'][0], rtol=1e-12)


def test_harmonic_limit_agrees_for_every_spectator_configuration():
    model, s0, t1 = example(anharmonic=False)
    # All active HO levels are needed for an exactly matched finite reference.
    def complete(states):
        energies = (states.basis+.5) @ states.frequencies_cm
        order = np.argsort(energies)
        return FiniteVibrationalStates(states.basis, energies[order], np.eye(len(energies))[:, order],
                                       states.frequencies_cm, states.diagnostics)
    observable = VariationalSpectatorObservable(model, complete(s0), complete(t1), [0.001])
    states = np.arange(7)[:, None]
    assert np.allclose(observable.anharmonic(states), observable.harmonic(states), rtol=1e-12, atol=1e-30)


def test_importance_sum_matches_explicit_finite_spectator_sum_and_paired_ratio():
    model, s0, t1 = example()
    exact = VariationalSpectatorObservable(model, s0, t1, [0.001])
    spectators = np.arange(5)[:, None]  # E_s<600 includes n=0,...,4 for nu=125.
    true_anh = float(exact.anharmonic(spectators).sum()*GOLDEN_RULE_FACTOR)
    true_harm = float(exact.harmonic(spectators).sum()*GOLDEN_RULE_FACTOR)
    result = variational_spectator_nonradiative_rate(
        model, s0, t1, [0.001], max_spectator_quanta=6, energy_max_cm=600,
        samples_per_replica=10000, replicas=8, pilot_rounds=1, pilot_samples_per_replica=64,
    )
    for name, true in (('anharmonic', true_anh), ('harmonic', true_harm)):
        estimate = result['rates'][name]
        assert abs(estimate['rate_s_1']-true) < 5*estimate['standard_error_s_1']
    assert abs(result['anharmonic_to_harmonic_ratio']-true_anh/true_harm) < 5*result['paired_ratio_standard_error']
    assert result['diagnostics']['active_levels_summed_explicitly']
    assert not result['diagnostics']['pilot_samples_used_in_rate']


def test_factored_kernel_keeps_vacuum_normalization_and_reports_approximation():
    model, s0, t1 = example()
    observable = VariationalSpectatorObservable(model, s0, t1, [0.001])
    final_basis = s0.basis.copy()
    final_basis[:, 1] = 2
    dense, _ = harmonic_overlap_matrix(model.emission_model(), t1.basis, final_basis)
    factored = observable.kernel.evaluate(np.array([1]), np.array([2]))
    assert np.allclose(dense, factored, atol=1e-13)
    thresholded = VariationalSpectatorObservable(model, s0, t1, [0.001], matrix_zero_tolerance=1e-12)
    assert np.allclose(thresholded.anharmonic(np.array([[2]])), observable.anharmonic(np.array([[2]])), rtol=1e-11)
    assert thresholded.diagnostics['gaussian_matrix_zero_tolerance'] == 1e-12


def test_independent_gaussian_components_share_only_one_vacuum_prefactor():
    m, s0, t1 = example()
    m = HarmonicVibronicModel(m.initial_frequencies_cm, m.final_frequencies_cm,
                              np.eye(2), m.final_shift_dimensionless, m.electronic_gap_cm,
                              np.zeros(3), np.zeros((3, 2)))
    observable = VariationalSpectatorObservable(m, s0, t1, [0.001])
    basis = s0.basis.copy()
    basis[:, 1] = 2
    dense, _ = harmonic_overlap_matrix(m.emission_model(), t1.basis, basis)
    factored = observable.kernel.evaluate(np.array([1]), np.array([2]))
    assert np.allclose(dense, factored, atol=1e-13)
    assert observable.diagnostics['gaussian_grid_evaluations'] == 2


def test_spectator_sum_preserves_coupled_active_eigenvectors():
    from itertools import permutations

    wi, wf = np.array([100., 120., 150.]), np.array([105., 135., 160.])
    theta = .2
    rotation = np.array([[np.cos(theta), 0, -np.sin(theta)], [0, 1, 0],
                         [np.sin(theta), 0, np.cos(theta)]])
    model = HarmonicVibronicModel(wi, wf, rotation, np.array([.5, .4, .3]),
                                 400., np.zeros(3), np.zeros((3, 3)))
    cubic, quartic = np.zeros((2,)*3), np.zeros((2,)*4)
    for row in set(permutations((0, 0, 1))):
        cubic[row] = 3.
    for row in set(permutations((0, 0, 1, 1))):
        quartic[row] = 2.
    quartic[0, 0, 0, 0] = quartic[1, 1, 1, 1] = 6.
    states = [embed_variational_states(solve_quartic_variational(
        SAMVPT2Field(w[:2], cubic, quartic), maximum_total_quanta=6, level_count=20), w, [0, 1])
        for w in (wi, wf)]
    observable = VariationalSpectatorObservable(model, *states, [0.001])
    basis = states[0].basis.copy()
    basis[:, 2] = 2
    excited = FiniteVibrationalStates(basis, states[0].energies_cm+300,
                                      states[0].eigenvectors, wi, states[0].diagnostics)
    exact = variational_vibronic_transitions(model, excited, states[1], [0.001])
    assert np.isclose(observable.anharmonic(np.array([[2]]))[0]*GOLDEN_RULE_FACTOR,
                      exact['selected_rate_s_1'][0], rtol=1e-12)
