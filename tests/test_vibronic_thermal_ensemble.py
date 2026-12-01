import numpy as np

from matrix_dvr.thermal_ensemble import (
    sample_coordinate_ensemble,
    thermal_coordinate_probabilities,
)
from matrix_trinity.vibronic_product_trace import (
    active_dipole_traces,
    prepare_active_dipole_state_traces,
    reweight_active_dipole_state_traces,
)


def test_state_traces_match_independent_signed_contractions():
    rng = np.random.default_rng(39)
    initial = [0., 2.6, 5.]
    final = [0., .3, 3.2, 5.3, 7.1]
    overlap = rng.normal(size=(5, 3))
    dipoles = rng.normal(size=(3, 5, 3))
    times = np.linspace(0, 200, 31)
    populations = [[1., 0., 0.], [.55, .2, .1], [.1, .8, .1]]
    for width in (.1, .3, 1., 2.):
        inputs = (initial, final, overlap, dipoles)
        prepared = prepare_active_dipole_state_traces(*inputs, times, energy_bin_cm=width)
        direct = np.stack([
            active_dipole_traces(*inputs, p, times, energy_bin_cm=width)[0]
            for p in populations
        ])
        np.testing.assert_allclose(
            reweight_active_dipole_state_traces(prepared, populations), direct, atol=1e-12)


def test_ensemble_samples_joint_density_and_preserves_retained_mass():
    waves = [[1j, 0.], [0., 0.], [0., 0.], [0., 1.]]
    probability = thermal_coordinate_probabilities(waves, [.3, .6])
    np.testing.assert_allclose(probability, [.3, 0., 0., .6])
    points, indices = sample_coordinate_ensemble(
        [[0., 0.], [0., 1.], [1., 0.], [1., 1.]], probability,
        1000, np.random.default_rng(11))
    assert np.all(points[:, 0] == points[:, 1])
    assert abs(np.mean(indices == 0) - 1 / 3) < .05
