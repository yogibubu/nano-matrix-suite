"""Complex endpoint phases and oscillator strength under polyad enlargement."""
import importlib.util
from pathlib import Path
import sys

import numpy as np

directory = Path(__file__).resolve().parents[1] / 'benchmarks/mode_blocks'
sys.path.insert(0, str(directory))
spec = importlib.util.spec_from_file_location('saved_polyad_lines', directory / 'compare_saved_polyad_lines.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_both_endpoint_rotations_preserve_total_strength():
    ids = np.arange(2)
    rotation = np.array([[1, 1j], [1j, 1]], complex) / np.sqrt(2)
    orders = {(0,0):np.zeros((3,6),complex), (1,1):np.zeros((3,6),complex),
              (0,1):np.zeros((3,6),complex)}
    orders[(0,1)][2,0] = 2 + 3j
    original = module.contract((ids,np.eye(2)), (ids,np.eye(2)), orders)
    actual = module.contract((ids,rotation), (ids,rotation), orders)
    np.testing.assert_allclose(actual[:,:,0], rotation.conj().T @ original[:,:,0] @ rotation)
    np.testing.assert_allclose(np.sum(abs(actual)**2), np.sum(abs(original)**2))


def test_overlap_mapping_retains_split_partner_and_complex_phase():
    old = {'states':np.zeros((2,1)), 'block_count':0}
    rotation = np.array([[1, 1j], [1j, 1]],complex) / np.sqrt(2)
    new = {'states':np.zeros((2,1)), 'block_count':1,
           'indices_0':np.arange(2), 'c_0':rotation}
    _, _, report = module.match_endpoint(old, new, 0)
    assert len(report['matched_roots']) == 2
    np.testing.assert_allclose(report['overlap_probabilities'], [.5,.5])
    np.testing.assert_allclose(report['captured_overlap'], 1.)


def test_complex_phase_does_not_change_endpoint_matching():
    ids = np.arange(2)
    column = np.array([[1,1j],[1j,1]],complex)/np.sqrt(2)
    old = {'states':np.zeros((2,1)), 'block_count':1,'indices_0':ids,'c_0':column}
    new = dict(old, c_0=column*np.exp(.7j))
    _, _, report = module.match_endpoint(old, new, 0)
    assert report['matched_roots'] == [0]
    np.testing.assert_allclose(report['captured_overlap'], 1.)
