import numpy as np

from matrix_mifune import BondOrderEvent, build_transition_state_guess, write_transition_state_guess


def test_build_and_write_ts_guess(tmp_path):
    event = BondOrderEvent(4, ((0, 1),), ((1, 2),), "broken:0-1;formed:1-2")
    reactant = np.zeros((3, 3))
    sampled = reactant.copy(); sampled[0, 0] = 1.0
    guess = build_transition_state_guess(reactant, sampled, event)
    assert np.isclose(np.linalg.norm(guess.mode_cartesian), 1.0)
    path = write_transition_state_guess(tmp_path / "guess.xyz", ("C", "O", "H"), guess)
    assert path.is_file()
    assert path.with_suffix(path.suffix + ".mode.npy").is_file()
