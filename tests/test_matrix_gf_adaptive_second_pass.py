from __future__ import annotations

import numpy as np

from matrix_gf import adaptive_second_pass_validation


def _three_coordinate_fields() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    low = np.array(
        [
            [1.0, 0.12, 0.02],
            [0.12, 4.0, 0.18],
            [0.02, 0.18, 9.0],
        ]
    )
    high = np.array(
        [
            [1.21, 0.20, 0.01],
            [0.20, 4.84, 0.30],
            [0.01, 0.30, 10.24],
        ]
    )
    return low, np.eye(3), high


def test_adaptive_second_pass_keeps_the_first_sonic_pass_complete():
    low, metric, high = _three_coordinate_fields()
    result = adaptive_second_pass_validation(
        low,
        metric,
        high,
        rms_change_threshold_cm=0.0,
        max_change_threshold_cm=0.0,
    )

    np.testing.assert_allclose(
        np.diag(result.first_pass_force_constants),
        np.diag(high),
    )
    assert result.stop_reason == "ALL_ACQUIRED"
    assert set(result.selected_mode_indices) == {0, 1, 2}
    assert result.cycles[-1].reference_residual_rms_cm == 0.0
    assert result.cycles[-1].reference_residual_max_cm == 0.0


def test_adaptive_second_pass_supports_all_production_rankings():
    low, metric, high = _three_coordinate_fields()
    for strategy in ("mode_rotation", "off_diagonal_model_spread", "hybrid"):
        result = adaptive_second_pass_validation(
            low,
            metric,
            high,
            ranking_strategy=strategy,
            batch_size=1,
            patience=1,
            rms_change_threshold_cm=1.0e9,
            max_change_threshold_cm=1.0e9,
        )

        assert result.ranking_strategy == strategy
        assert result.selected_mode_indices
        assert result.ranking_scores.shape == (3,)
        assert result.off_diagonal_model_spread_cm.shape == (3,)
