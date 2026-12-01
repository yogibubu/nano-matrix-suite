import numpy as np
from scipy.special import factorial, voigt_profile

from matrix_sentinel.quantum_importance import sample_integer_occupation_importance
from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
from matrix_trinity.vibronic_rates import GOLDEN_RULE_FACTOR, harmonic_nonradiative_rate
from matrix_trinity.vibronic_wang_landau import importance_nonradiative_rate


def test_mixture_weights_and_rejected_draws_recover_exact_finite_sum():
    # The observable has known sum; rejected proposals must still count in N.
    estimate = sample_integer_occupation_importance(
        [100.0], np.zeros((1, 1)), proposal_means=[2.0],
        observables={"probability": lambda n: 0.5 ** (n[:, 0] + 1)},
        max_total_quanta=8, energy_max_cm=450.0,
        defensive_means=[0.25], defensive_fraction=0.25,
        samples_per_replica=10000, replicas=8, seed=237,
    )
    value = estimate["estimates"]["probability"]
    assert abs(value["mean"] - (1 - 0.5 ** 5)) < 5 * value["standard_error"]
    assert estimate["diagnostics"]["domain_rejection_fraction"] > 0.05
    assert estimate["diagnostics"]["total_proposals"] == 80000
    exact_occupation_mean = sum(n * 0.5 ** (n + 1) for n in range(5)) / (1 - 0.5 ** 5)
    assert abs(value["weighted_occupation_means"][0] - exact_occupation_mean) < 0.03


def test_importance_rate_matches_exact_displaced_oscillator_finite_sum():
    shift = 1.5
    model = HarmonicVibronicModel(
        np.array([100.0]), np.array([100.0]), np.eye(1), np.array([shift]),
        400.0, np.zeros(3), np.zeros((3, 1)),
    )
    result = importance_nonradiative_rate(
        model, [100.0], np.zeros((1, 1)), [0.001, 0.0, 0.0],
        gaussian_sigma_cm=35.0,
        sampler_controls={"energy_max_cm": 1000.0, "max_total_quanta": 12},
        importance_controls={"samples_per_replica": 10000, "replicas": 8, "seed": 783},
    )
    n = np.arange(10)
    mean = shift * shift / 2
    exact = GOLDEN_RULE_FACTOR * 1e-6 * np.sum(
        np.exp(-mean) * mean ** n / factorial(n) * voigt_profile(400 - 100 * n, 35, 0)
    )
    assert abs(result["rate_s_1"] - exact) < 5 * result["rate_standard_error_s_1"]
    assert abs(result["rate_s_1"] / exact - 1) < 0.05
    assert np.allclose(result["diagnostics"]["harmonic_occupation_means"], [mean])
    assert result["diagnostics"]["finite_domain_precision_passed"]
    assert not result["diagnostics"]["transition_rate_converged"]
    assert not result["diagnostics"]["pilot_samples_used_in_rate"]
    assert len(result["diagnostics"]["pilot_history"]) == 2


def test_occupation_means_include_frequency_squeezing():
    model = HarmonicVibronicModel(
        np.array([100.0]), np.array([200.0]), np.eye(1), np.zeros(1),
        400.0, np.zeros(3), np.zeros((3, 1)),
    )
    result = importance_nonradiative_rate(
        model, [100.0], np.zeros((1, 1)), [0.001, 0, 0],
        sampler_controls={"energy_max_cm": 700.0, "max_total_quanta": 8},
        importance_controls={"samples_per_replica": 1000, "replicas": 4},
    )
    assert np.allclose(result["diagnostics"]["harmonic_occupation_means"], [0.125])


def test_importance_matches_explicit_ti_with_rotated_unequal_frequency_modes():
    angle = 0.35
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    model = HarmonicVibronicModel(
        np.array([90.0, 125.0]), np.array([110.0, 150.0]), rotation,
        np.array([0.8, -0.5]), 330.0, np.zeros(3), np.zeros((3, 2)),
    )
    exact = harmonic_nonradiative_rate(
        model, [0.001, 0, 0], kind="emission", method="TI", gaussian_sigma_cm=40.0,
        maximum_final_quanta=18, maximum_class=2, maximum_states=2000,
        maximum_transitions=2000, maximum_integrals=50000,
    )
    estimate = importance_nonradiative_rate(
        model, model.initial_frequencies_cm, np.zeros((2, 2)), [0.001, 0, 0],
        gaussian_sigma_cm=40.0,
        sampler_controls={"energy_max_cm": 2200.0, "max_total_quanta": 18},
        importance_controls={"samples_per_replica": 10000, "replicas": 8, "seed": 971},
    )
    assert abs(estimate["rate_s_1"] - exact["rate_s_1"]) < 5 * estimate["rate_standard_error_s_1"]
    assert abs(estimate["rate_s_1"] / exact["rate_s_1"] - 1) < 0.05
