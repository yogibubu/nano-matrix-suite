from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_real_qm_predicates_expand_deterministically():
    path = ROOT / "tools/validation/validate_lock_qm_predicates.py"
    spec = importlib.util.spec_from_file_location("lock_qm_predicates", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    report = module.build_report()
    assert report["status"] == "pass"
    assert report["expanded_predicate_count"] == 7
    assert report["deterministic_split"]
