from pathlib import Path
import sys
from itertools import product
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'benchmarks/gvpt2_rates'))
from enumerate_low_backgrounds import enumerate_lower_shell


def test_exact_lower_shell_matches_exhaustive_products_without_duplicates():
    w = np.array([100., 150.]); X = np.zeros((2, 2))
    states, info = enumerate_lower_shell(w, w, X, 2750., (w, 1000.))
    expected = [n for n in product(range(5), repeat=2) if 0 <= np.dot(n, w) < 350.]
    assert list(map(tuple, states)) == sorted(expected)
    assert info['exact_lower_state_count'] == len(expected)
    assert info['sample_importance_weights'] == [1.]*len(expected)


def test_low_shell_contains_only_ground_state_and_requires_certificate():
    w = np.array([150., 200.]); X = np.zeros((2, 2))
    states, _ = enumerate_lower_shell(w, w, X, 2500., (w, 1000.))
    np.testing.assert_array_equal(states, [[0, 0]])
    with pytest.raises(ValueError, match='certified'):
        enumerate_lower_shell(w, w, X, 2500., None)
