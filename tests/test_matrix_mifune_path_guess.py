import numpy as np
from matrix_mifune import BondOrderEvent, build_path_midpoint_guess


def test_path_midpoint_uses_before_after_direction():
    frames = np.zeros((30, 2, 3)); frames[:, 1, 0] = np.arange(30)
    event = BondOrderEvent(15, ((0, 1),), (), "broken:0-1;formed:")
    guess = build_path_midpoint_guess(frames, event, sample_interval_fs=1.0, window_fs=10.0)
    assert np.isclose(guess.coordinates_bohr[1, 0], 15.0)
    assert guess.mode_cartesian[1, 0] > 0.0
