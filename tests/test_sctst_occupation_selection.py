import numpy as np
import pytest

from matrix_kinetics.occupation_selection import select_saddle_occupation_channels


def test_user_policy_omits_states_without_removing_modes_or_changing_order():
    states = np.array([[0, 0], [1, 0], [0, 1], [2, 0]])
    slopes = np.array([10., 1., 0., -2.])
    result = select_saddle_occupation_channels(states, slopes,
        invalid_channel_policy='omit_nonpositive_saddle_slope')
    np.testing.assert_array_equal(result['retained_mask'], [True, True, False, False])
    np.testing.assert_array_equal(result['retained_occupations'], states[:2])
    np.testing.assert_array_equal(result['omitted_occupations'], states[2:])
    np.testing.assert_array_equal(slopes, [10., 1., 0., -2.])
    assert result['number_of_transverse_modes'] == 2
    assert not result['transverse_modes_removed']
    assert not result['finite_action_monotonicity_certified']
    assert not result['weights_renormalized']


def test_reject_policy_preserves_strict_behavior():
    with pytest.raises(ValueError, match='explicit omission'):
        select_saddle_occupation_channels([[0], [1]], [1., -1.], invalid_channel_policy='reject')


def test_policy_must_be_explicit_and_keeps_small_positive_slopes():
    with pytest.raises(TypeError):
        select_saddle_occupation_channels([[0]], [1.])
    result = select_saddle_occupation_channels([[0]], [1e-15], invalid_channel_policy='reject')
    assert result['retained_mask'][0]


@pytest.mark.parametrize('states,slopes', [([[0], [0]], [1., 2.]), ([[0.5]], [1.]),
    ([[-1]], [1.]), ([[0]], [np.nan]), ([[0]], [1j]), ([[0]], [0.])])
def test_invalid_inputs_and_empty_retained_space_fail(states, slopes):
    with pytest.raises(ValueError):
        select_saddle_occupation_channels(states, slopes, invalid_channel_policy='omit_nonpositive_saddle_slope')
