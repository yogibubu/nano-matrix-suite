"""Guards for long-running, verified fixed-reference cascade acquisition."""
import importlib
from pathlib import Path

import numpy as np
import pytest


def api(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'benchmarks/mode_blocks'))
    return importlib.import_module('continue_cascade_to_threshold')


def test_threshold_requires_both_models_and_valid_probabilities(monkeypatch):
    driver = api(monkeypatch)
    assert not driver.target_met([.0009, .0011], .001)
    assert driver.target_met([.001, .0009], .001)
    assert not driver.target_met([.009, .0101], .01)
    assert driver.target_met([.009, .0099], np.nextafter(.01, 0.))
    with pytest.raises(ValueError):
        driver.target_met([np.nan, .0001], .001)
    with pytest.raises(ValueError):
        driver.target_met([-.1, 0.], .001)


def test_old_rate_columns_and_fixed_fields_are_immutable(monkeypatch, tmp_path):
    driver = api(monkeypatch)
    field = tmp_path / 'field.npz'; field.write_bytes(b'fixed field')
    source = tmp_path / 'resolved_source.npz'; source.write_bytes(b'accepted rate column')
    original = driver.fingerprint([field, source])
    driver.require_unchanged(original)
    source.write_bytes(b'altered rates')
    with pytest.raises(ValueError, match='Immutable'):
        driver.require_unchanged(original)


def test_limiting_model_priority_switches_without_altering_populations(monkeypatch):
    api(monkeypatch)
    extension=importlib.import_module('extend_cached_cascade')
    frontier=np.array([[.009,.001],[.003,.008]])
    original=frontier.copy()
    selected,model=extension.priority_frontier(frontier,frontier.sum(axis=1),'limiting-model-per-new-pair')
    assert model==1
    np.testing.assert_array_equal(selected,[.003,.008])
    selected,model=extension.priority_frontier(frontier,np.array([.010,.009]),'limiting-model-per-new-pair')
    assert model==0
    np.testing.assert_array_equal(selected,[.009,.001])
    np.testing.assert_array_equal(frontier,original)
