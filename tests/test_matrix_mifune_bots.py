import numpy as np

from matrix_mifune import detect_bots_events


def test_bots_detects_a_bond_order_jump():
    series = np.zeros((400, 2, 2), dtype=float)
    series[:, 0, 1] = series[:, 1, 0] = 0.8
    series[200:, 0, 1] = series[200:, 1, 0] = 0.05
    events = detect_bots_events(series, sample_interval_fs=0.5, cutoff_cm1=200.0, sigma_threshold=1.2)
    assert events
    assert events[0].pair == (0, 1)
    assert events[0].direction == "broken"


def test_bots_rejects_constant_signal():
    series = np.zeros((20, 2, 2), dtype=float)
    assert detect_bots_events(series, sample_interval_fs=1.0) == ()
