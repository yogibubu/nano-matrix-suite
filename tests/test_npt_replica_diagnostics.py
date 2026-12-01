import importlib.util
from pathlib import Path

import numpy as np


_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "benchmarks"
    / "zaff_cpcm"
    / "analyze_npt_replica_ensemble.py"
)
_SPEC = importlib.util.spec_from_file_location("npt_replica_diagnostics", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)


def test_rank_normalized_split_rhat_accepts_stationary_chains():
    rng = np.random.default_rng(17)
    chains = rng.normal(size=(4, 4000))
    assert _MODULE.rank_normalized_split_rhat(chains) < 1.01


def test_rank_normalized_split_rhat_detects_shifted_chain():
    rng = np.random.default_rng(29)
    chains = rng.normal(size=(4, 1000))
    chains[-1] += 1.5
    assert _MODULE.rank_normalized_split_rhat(chains) > 1.1
