"""Variable task granularity must preserve every pair and complex result."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
import sys
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'benchmarks/mode_blocks'))
from extend_cached_cascade import native_pair_batches


@pytest.mark.parametrize('batch_size', [1, 4, 16])
@pytest.mark.parametrize('workers', [1, 3])
@pytest.mark.parametrize('completion_order', [False, True])
def test_pair_queue_has_exact_coverage_and_values(batch_size, workers, completion_order):
    states = np.arange(200).reshape(100, 2)
    pairs = np.column_stack((np.arange(65), np.arange(65)+1))
    class Provider:
        def __init__(self):
            self.calls = []
            self.lock = Lock()
        def moments(self, initial, final):
            with self.lock:
                self.calls.append(len(initial))
            return initial+2j*final
    provider = Provider()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        batches = list(native_pair_batches(provider, states, pairs, pool if workers>1 else None,
                                            workers, completion_order=completion_order, batch_size=batch_size))
    actual_pairs = np.concatenate([p for p, _ in batches])
    actual_values = np.concatenate([v for _, v in batches])
    assert sum(provider.calls) == len(pairs)
    assert max(provider.calls) <= batch_size
    assert len({tuple(p) for p in actual_pairs}) == len(pairs)
    np.testing.assert_array_equal(actual_values, states[actual_pairs[:, 0]]+2j*states[actual_pairs[:, 1]])
    if completion_order:
        np.testing.assert_array_equal(np.sort(actual_pairs[:, 0]), pairs[:, 0])
    else:
        np.testing.assert_array_equal(actual_pairs, pairs)


@pytest.mark.parametrize('batch_size', [0, -1, True, 1.5])
def test_invalid_pair_queue_granularity_is_rejected(batch_size):
    with pytest.raises(ValueError, match='batch size'):
        list(native_pair_batches(None, np.zeros((1, 2), int), np.empty((0, 2), int), batch_size=batch_size))


def test_stopped_pair_queue_submits_no_new_work():
    with ThreadPoolExecutor(max_workers=3) as pool:
        assert list(native_pair_batches(None, np.zeros((2, 2), int), np.array([[0, 1]]), pool,
                                        3, stop=lambda: True, batch_size=4)) == []
