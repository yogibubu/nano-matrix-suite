import numpy as np
from matrix_mifune import BondOrderEventDetector


def _matrix(value=0.0):
    return np.full((3, 3), value, dtype=float)


def test_persistent_bond_break_is_reported_once():
    detector = BondOrderEventDetector(("C", "S", "H"), persistence=2)
    initial = _matrix(); initial[0, 1] = initial[1, 0] = 0.8
    assert detector.observe(0, initial) is None
    broken = initial.copy(); broken[0, 1] = broken[1, 0] = 0.05
    assert detector.observe(1, broken) is None
    event = detector.observe(2, broken)
    assert event is not None
    assert event.broken == ((0, 1),)
    assert detector.observe(3, broken) is None
    assert len(detector.events) == 1


def test_formed_bond_and_matrix_validation():
    detector = BondOrderEventDetector(("C", "O"), persistence=1)
    assert detector.observe(0, np.zeros((2, 2))) is None
    formed = np.zeros((2, 2)); formed[0, 1] = formed[1, 0] = 0.5
    event = detector.observe(1, formed)
    assert event is not None and event.formed == ((0, 1),)


def test_event_state_restores_pending_persistence_and_deduplication():
    detector = BondOrderEventDetector(("H", "H"), persistence=2)
    bonded = np.array([[0.0, 0.9], [0.9, 0.0]])
    broken = np.zeros((2, 2))
    detector.observe(1, bonded)
    detector.observe(2, broken)
    restored = BondOrderEventDetector.from_state_dict(detector.state_dict())
    event = restored.observe(3, broken)
    assert event is not None and event.broken == ((0, 1),)
    continued = BondOrderEventDetector.from_state_dict(restored.state_dict())
    assert continued.observe(4, broken) is None
    assert continued.events == (event,)
