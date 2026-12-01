import numpy as np

from matrix_mifune import BondOrderEvent, build_bbfs_window_guesses


def test_bbfs_window_produces_three_guesses():
    event = BondOrderEvent(10, ((0, 1),), (), "broken:0-1;formed:")
    frames = np.zeros((30, 2, 3)); frames[:, 1, 0] = np.linspace(1.0, 2.0, 30)
    guesses = build_bbfs_window_guesses(np.zeros((2, 3)), frames, event, sample_interval_fs=1.0, window_fs=20.0, count=3)
    assert len(guesses) == 3
    assert guesses[0].event.step < guesses[1].event.step < guesses[2].event.step
