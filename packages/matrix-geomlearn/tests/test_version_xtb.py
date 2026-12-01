import numpy as np

from matrix_geomlearn import predict_l0, predict_version_xtb


def test_version_xtb_public_component_returns_valence_and_cv_targets():
    symbols = ["O", "H", "H"]
    coordinates = np.array([
        [0.000000, 0.000000, 0.000000],
        [0.758602, 0.000000, 0.504284],
        [-0.758602, 0.000000, 0.504284],
    ])
    result = predict_version_xtb(symbols, coordinates, threads=1)
    assert result["model_id"] == "version_xtb"
    assert result["seeds"] == [7, 19, 31]
    assert len(result["bonds"]) == 2
    assert len(result["angles"]) == 1
    assert all(np.isfinite(row["corrected"]) for row in result["bonds"])


def test_l0_public_component_uses_same_output_contract():
    symbols = ["O", "H", "H"]
    coordinates = np.array([
        [0.000000, 0.000000, 0.000000],
        [0.758602, 0.000000, 0.504284],
        [-0.758602, 0.000000, 0.504284],
    ])
    result = predict_l0(symbols, coordinates, threads=1)
    assert result["model_id"] == "l0"
    assert result["seeds"] == [7, 19, 31]
    assert len(result["bonds"]) == 2
