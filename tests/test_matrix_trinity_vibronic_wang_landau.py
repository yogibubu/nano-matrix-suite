import numpy as np

from matrix_trinity.vibronic_harmonic import HarmonicVibronicModel
from matrix_trinity.vibronic_rates import harmonic_nonradiative_rate
from matrix_trinity.vibronic_vpt2 import SAMVPT2Field
from matrix_trinity.vibronic_wang_landau import (
    diagonal_anharmonicity_from_assigned_levels,
    sam_vpt2_transition_strength_callback,
    wang_landau_nonradiative_rate,
)


def test_harmonic_wang_landau_fgr_matches_explicit_ti():
    frequencies = np.array([100.0, 113.0])
    model = HarmonicVibronicModel(
        frequencies,
        frequencies,
        np.eye(2),
        np.array([0.35, -0.2]),
        400.0,
        np.zeros(3),
        np.zeros((3, 2)),
    )
    coupling = np.array([0.001, 0.0, 0.0])
    sigma = 35.0
    ti = harmonic_nonradiative_rate(
        model,
        coupling,
        kind="emission",
        method="TI",
        gaussian_sigma_cm=sigma,
        maximum_final_quanta=30,
        maximum_class=2,
        maximum_states=50000,
        maximum_transitions=50000,
        maximum_integrals=100000,
    )

    rates = []
    for bins in (128, 256):
        estimate = wang_landau_nonradiative_rate(
            model,
            frequencies,
            np.zeros((2, 2)),
            coupling,
            gaussian_sigma_cm=sigma,
            inverse_temperatures=(0.05, 0.1),
            sampler_controls={
                "energy_max_cm": 700.0,
                "max_total_quanta": 12,
                "energy_bins": bins,
                "ladders": 4,
                "adaptation_steps": 1_000_000,
                "measurement_steps": 1_000_000,
                "burn_in_steps": 20_000,
                "block_steps": 4096,
                "minimum_visits_per_bin": 3,
                "flatness_fraction": 0.6,
                "target_log_modification_factor": 0.002,
                "partition_relative_standard_error": 0.05,
                "seed": 2201,
            },
        )
        assert estimate["diagnostics"]["converged"]
        assert estimate["diagnostics"]["sampling_converged"]
        rates.append(estimate["rate_s_1"])

    assert max(abs(rate / ti["rate_s_1"] - 1.0) for rate in rates) < 0.01
    assert abs(rates[0] / rates[1] - 1.0) < 0.01


def test_sam_vpt2_strength_callback_accepts_sampled_occupation_batches():
    frequencies = np.array([100.0])
    model = HarmonicVibronicModel(
        frequencies,
        frequencies,
        np.eye(1),
        np.array([0.2]),
        300.0,
        np.zeros(3),
        np.zeros((3, 1)),
    )
    cubic = np.zeros((1, 1, 1))
    cubic[0, 0, 0] = 0.01
    quartic = np.zeros((1, 1, 1, 1))
    quartic[0, 0, 0, 0] = 0.001
    field = SAMVPT2Field(frequencies, cubic, quartic)
    callback = sam_vpt2_transition_strength_callback(
        model,
        field,
        field,
        [0.001, 0.0, 0.0],
        ti_controls={"maximum_correction_norm": 10.0},
    )
    strengths = callback(np.array([[0], [1], [2], [1]]))

    assert strengths.shape == (4,)
    assert np.all(np.isfinite(strengths))
    assert np.all(strengths >= 0)
    assert strengths[1] == strengths[3]


def test_assigned_two_quantum_levels_recover_effective_x_matrix():
    fundamentals = np.array([100.0, 150.0])
    expected_x = np.array([[-3.0, 5.0], [5.0, -4.0]])
    states = np.array([[0, 0], [1, 0], [0, 1], [2, 0], [0, 2], [1, 1]])
    energies = np.array([
        fundamentals @ state
        + np.diag(expected_x) @ (state * (state - 1))
        + 0.5 * state @ (expected_x - np.diag(np.diag(expected_x))) @ state
        for state in states
    ])

    actual_x = diagonal_anharmonicity_from_assigned_levels(states, energies, fundamentals)

    np.testing.assert_allclose(actual_x, expected_x, atol=1e-12, rtol=0.0)
