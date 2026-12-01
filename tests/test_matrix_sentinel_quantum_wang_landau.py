"""SENTINEL owns discrete DOS sampling independently of TRINITY."""

import numpy as np
import pytest

from matrix_sentinel import sample_integer_quadratic_wang_landau


def test_integer_quadratic_dos_has_exact_finite_domain_normalization() -> None:
    result = sample_integer_quadratic_wang_landau(
        np.array([1000.0, 1000.0]), np.zeros((2, 2)),
        max_total_quanta=2, inverse_temperatures=np.array([0.001]),
        energy_bins=3, steps=30_000, seed=7,
    )
    assert result.state_count == 6
    assert np.sum(result.density_of_states) == pytest.approx(6)
    assert result.density_of_states == pytest.approx([1, 2, 3], rel=0.08)
    assert result.partition_sums[0] == pytest.approx(
        1 + 2 * np.exp(-1) + 3 * np.exp(-2), rel=0.05,
    )
    assert result.max_total_quanta == 2


def test_tabulated_dvr_levels_enter_dos_and_cut_off_nonmonotone_tail() -> None:
    levels = np.array([[0.0, 100.0, 230.0, 400.0, 390.0]])
    result = sample_integer_quadratic_wang_landau(
        np.array([100.0]), np.zeros((1, 1)),
        mode_levels_cm=levels, max_total_quanta=4,
        inverse_temperatures=np.array([0.01]),
        energy_bins=5, steps=30_000, seed=7,
    )
    assert result.max_total_quanta == 3
    assert result.state_count == 4
    assert result.truncated_by_positive_energy
    assert np.sum(result.density_of_states) == pytest.approx(4)
    assert result.partition_sums[0] == pytest.approx(
        np.exp(-0.01 * levels[0, :4]).sum(), rel=0.05,
    )
