import numpy as np

from matrix_mifune import detect_bbfs_events


def test_bbfs_requires_persistent_connectivity_change():
    frames = np.zeros((6, 2, 3)); frames[:, 1, 0] = 1.0
    frames[2:, 1, 0] = 3.0
    events = detect_bbfs_events(frames, ("C", "H"), sample_interval_fs=1.0, window_fs=2.0)
    assert events and events[0].broken == ((0, 1),)
