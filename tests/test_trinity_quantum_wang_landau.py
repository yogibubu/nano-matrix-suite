"""Finite integer Wang--Landau sampling of the HDCPT2 effective-x field."""

from types import SimpleNamespace

import numpy as np
import pytest

from matrix_chem import Phy, get_physical_constants
from matrix_trinity import sample_hdcpt2_quantum_wang_landau


def _model(fundamentals: list[float], x_matrix: list[list[float]]) -> SimpleNamespace:
    return SimpleNamespace(
        fundamentals_cm=np.asarray(fundamentals, dtype=float),
        x_matrix_cm=np.asarray(x_matrix, dtype=float),
        zero_point_cm=600.0,
    )


def test_quantum_wang_landau_normalizes_degenerate_integer_dos() -> None:
    result = sample_hdcpt2_quantum_wang_landau(
        _model([1000.0, 1000.0], [[0.0, 0.0], [0.0, 0.0]]),
        max_total_quanta=4, energy_bins=5, steps=200_000,
        temperatures_K=(1000.0,), seed=3,
    )
    assert result.state_count == 15
    assert np.sum(result.density_of_states) == pytest.approx(15.0)
    assert result.density_of_states == pytest.approx([1, 2, 3, 4, 5], rel=0.05)
    assert result.ground_bin_isolated
    assert result.ground_bin_state_count == pytest.approx(1, rel=0.05)
    assert result.one_over_t_active
    constants = get_physical_constants()
    inverse_temperature = (
        constants[Phy.PLANCK] * constants[Phy.C_LIGHT]
        / (constants[Phy.BOLTZMANN] * 1000.0)
    )
    exact = np.sum(np.arange(1, 6) * np.exp(-inverse_temperature * 1000 * np.arange(5)))
    assert result.log_partition_vibrational[0] == pytest.approx(
        -inverse_temperature * 600.0 + np.log(exact), abs=0.02,
    )


def test_quantum_wang_landau_cuts_off_negative_high_quanta() -> None:
    result = sample_hdcpt2_quantum_wang_landau(
        _model([100.0], [[-20.0]]),
        max_total_quanta=20, energy_bins=6, steps=10_000,
        temperatures_K=(500.0,), seed=4,
    )
    assert result.requested_max_total_quanta == 20
    assert result.max_total_quanta == 3
    assert result.truncated_by_positive_energy
    assert result.state_count == 4
    assert np.sum(result.density_of_states) == pytest.approx(4.0)
    assert np.all(np.isfinite(result.log_partition_vibrational))


def test_quantum_wang_landau_rejects_invalid_finite_domain() -> None:
    with pytest.raises(ValueError, match="fundamental|effective-x"):
        sample_hdcpt2_quantum_wang_landau(
            _model([-100.0], [[0.0]]), max_total_quanta=2,
        )


def test_parallel_integer_walkers_normalize_each_independent_dos() -> None:
    pytest.importorskip("torch")
    result = sample_hdcpt2_quantum_wang_landau(
        _model([1000.0, 1000.0], [[0.0, 0.0], [0.0, 0.0]]),
        max_total_quanta=4, energy_bins=5, steps=20_000,
        temperatures_K=(1000.0,), walkers=32, device="cpu", seed=3,
    )
    assert result.walkers == 32
    assert result.device == "cpu"
    assert result.density_of_states == pytest.approx([1, 2, 3, 4, 5], rel=0.06)
    assert np.sum(result.density_of_states) == pytest.approx(result.state_count)
    assert result.ground_bin_state_count == pytest.approx(1, rel=0.06)


def test_mps_fp32_integer_walkers_include_highest_energy_shell() -> None:
    torch = pytest.importorskip("torch")
    if not torch.backends.mps.is_available():
        pytest.skip("MPS is unavailable")
    result = sample_hdcpt2_quantum_wang_landau(
        _model([1000.0, 1000.0], [[0.0, 0.0], [0.0, 0.0]]),
        max_total_quanta=4, energy_bins=5, steps=10_000,
        temperatures_K=(1000.0,), walkers=32, device="mps",
        precision="float32", seed=3,
    )
    assert result.device == "mps"
    assert result.precision == "float32"
    assert result.visited_bins[-1]
    assert result.density_of_states == pytest.approx([1, 2, 3, 4, 5], rel=0.06)
    assert np.sum(result.density_of_states) == pytest.approx(result.state_count)


def test_parallel_incremental_energy_for_many_coupled_modes() -> None:
    pytest.importorskip("torch")
    modes = 9  # Exercises the linear-cost local energy update.
    x_matrix = np.full((modes, modes), -2.0)
    np.fill_diagonal(x_matrix, -5.0)
    result = sample_hdcpt2_quantum_wang_landau(
        _model([1000.0] * modes, x_matrix.tolist()),
        max_total_quanta=2, energy_bins=4, steps=10_000,
        walkers=256, device="cpu", precision="float32",
        temperatures_K=(1000.0,), seed=12,
    )
    assert result.state_count == 55
    assert result.density_of_states == pytest.approx([1, 9, 0, 45], rel=0.05, abs=1e-12)
    constants = get_physical_constants()
    beta = (
        constants[Phy.PLANCK] * constants[Phy.C_LIGHT]
        / (constants[Phy.BOLTZMANN] * 1000.0)
    )
    exact = 1 + 9 * np.exp(-beta * 1000) + 9 * np.exp(-beta * 1990) + 36 * np.exp(-beta * 1998)
    assert result.log_partition_vibrational[0] == pytest.approx(
        -beta * 600 + np.log(exact), abs=0.03,
    )


def test_parallel_incremental_energy_accepts_a_dvr_level_table() -> None:
    pytest.importorskip("torch")
    fundamentals = np.full(9, 1000.0)
    fundamentals[0] = 100.0
    levels = np.arange(4)[None, :] * fundamentals[:, None]
    levels[0, 2:] = (230.0, 390.0)
    result = sample_hdcpt2_quantum_wang_landau(
        _model(fundamentals.tolist(), np.zeros((9, 9)).tolist()),
        mode_levels_cm=levels, max_total_quanta=3,
        energy_bins=12, steps=2000, walkers=32,
        device="cpu", precision="float32", seed=14,
        temperatures_K=(500.0,),
    )
    assert result.state_count == 220
    assert np.isfinite(result.log_partition_vibrational[0])
    assert np.sum(result.density_of_states) == pytest.approx(220)
