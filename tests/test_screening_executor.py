"""Caller-owned screening workers preserve order and remain reusable."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import time

import numpy as np


def test_screening_executor_lifetime_and_order(monkeypatch):
    import even_projector_update as module

    def numerators(pairs, states, data, memo):
        if len(pairs):
            time.sleep(.002 if pairs[0, 0] == 0 else 0)
        return np.asarray(pairs, complex)

    monkeypatch.setattr(module, '_numerators', numerators)
    provider = SimpleNamespace(data=None, _field_cache=lambda: None)
    states = np.zeros((6, 2), int)
    pairs = np.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 5]])
    expected = module.even_resonance_numerators(provider, states, pairs, workers=2, batch_size=2)
    with ThreadPoolExecutor(max_workers=3) as executor:
        for chunk in (pairs[:3], pairs[3:], pairs[:0], pairs):
            actual = module.even_resonance_numerators(provider, states, chunk,
                workers=3, batch_size=1, executor=executor)
            np.testing.assert_array_equal(actual, chunk)
        assert executor.submit(lambda: 'still usable').result() == 'still usable'
    np.testing.assert_array_equal(expected, pairs)
