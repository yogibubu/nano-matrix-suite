import numpy as np

from matrix_mifune import BondOrderEventDetector, CartesianState, VelocityVerlet, run_dynamics
from matrix_mifune.cartesian import AnalyticEvaluation


class _Evaluator:
    def __init__(self):
        self.calls = 0

    def energy_gradient(self, coordinates_bohr):
        return AnalyticEvaluation(0.0, np.zeros_like(coordinates_bohr))

    def bond_order_matrix(self, coordinates_bohr):
        self.calls += 1
        matrix = np.zeros((2, 2))
        if self.calls >= 2:
            matrix[0, 1] = matrix[1, 0] = 0.8
        return matrix


def test_runner_collects_bond_order_events():
    state = CartesianState(np.zeros((2, 3)), np.zeros((2, 3)), np.ones(2), np.ones(2, dtype=bool))
    detector = BondOrderEventDetector(("C", "O"), persistence=1)
    trajectory = run_dynamics(state, VelocityVerlet(0.1), _Evaluator(), steps=2, event_detector=detector)
    assert len(trajectory.events) == 1
    assert trajectory.events[0].formed == ((0, 1),)
    assert len(trajectory.event_frames_bohr) == 1
