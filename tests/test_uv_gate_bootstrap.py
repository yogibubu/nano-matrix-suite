"""The bootstrap must preserve deterministic stratum allocation and weights."""
import importlib.util
from pathlib import Path
import numpy as np

spec = importlib.util.spec_from_file_location('uv_gate_bootstrap', Path(__file__).resolve().parents[1]/'benchmarks/gvpt2_rates/bootstrap_uv_collision_observables.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_stratified_bootstrap_preserves_allocation_and_constant_strata():
    strata = np.array([0, 0, 1, 1, 1, 2])
    weights = module.stratified_bootstrap_weights(strata, 20, np.random.default_rng(24))
    np.testing.assert_allclose(weights.sum(1), 1.)
    for group in np.unique(strata):
        np.testing.assert_allclose(weights[:, strata == group].sum(1), np.mean(strata == group))
    # Unequal stratum powers must retain the actual allocation-weighted mean.
    values = np.array([2., 2., 9., 9., 9., 1.])
    np.testing.assert_allclose(weights@values, values.mean())


def test_exact_enumerated_shell_has_no_sampling_variance():
    weights=module.stratified_bootstrap_weights([0,0,0],20,np.random.default_rng(24),exact=True)
    np.testing.assert_allclose(weights@np.array([1.,7.,40.]),16.)
