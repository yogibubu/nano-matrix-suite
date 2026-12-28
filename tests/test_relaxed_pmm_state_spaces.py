"""Independent two-level check of relaxed diagonals and perturbed S0."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

path = Path(__file__).parents[1]/'examples/indole_explicit_solvent/compare_relaxed_pmm_state_spaces.py'
if not path.exists():
    path = Path(__file__).parents[1]/'code/compare_relaxed_pmm_state_spaces.py'
spec = importlib.util.spec_from_file_location('state_spaces_test', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_relaxed_diagonal_replaces_unrelaxed_and_ground_is_subtracted():
    base, relaxed, coupling = 2., .3, .4
    matrix = np.array([[0., coupling], [coupling, 99.]])
    result, weights = module.spectrum(np.array([base]), matrix, np.array([relaxed]))
    assert result[0] == pytest.approx(np.sqrt((base+relaxed)**2+4*coupling**2))
    assert np.all(weights > .9)
    np.testing.assert_array_equal(matrix, [[0., coupling], [coupling, 99.]])


def test_schur_extension_closes_and_separates_ground_response():
    small = np.diag([0., 2.])
    large = np.array([[0., 0., .1], [0., 2., .3], [.1, .3, 4.]])
    result = module.diagnose_extension(small, large, 1)
    values = np.linalg.eigvalsh(large)
    assert result['excitation_shift_ev'] == pytest.approx((values[1]-values[0]-2.)*module.EV)
    assert result['ground_shift_ev'] == pytest.approx(values[0]*module.EV)
    assert result['self_energy_ev']+result['old_space_reorientation_ev'] == pytest.approx(result['excited_shift_ev'])
    assert abs(result['schur_residual_hartree']) < 1e-12
    assert result['best_overlap_assigned_root'] == 1
    assert result['added_space_weight'] > 0
    assert result['added_block_modes'][0]['reference_root_weights'] == {'2': 1.}
