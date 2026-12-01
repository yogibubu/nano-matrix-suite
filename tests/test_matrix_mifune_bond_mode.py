import numpy as np
from matrix_mifune import BondOrderEvent, build_bond_reaction_mode_guess


def test_bond_reaction_mode_separates_broken_pair():
    event = BondOrderEvent(1, ((0, 1),), (), "broken:0-1;formed:")
    coordinates = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    guess = build_bond_reaction_mode_guess(coordinates, event)
    assert guess.mode_cartesian[1, 0] > 0.0
    assert guess.mode_cartesian[0, 0] < 0.0
