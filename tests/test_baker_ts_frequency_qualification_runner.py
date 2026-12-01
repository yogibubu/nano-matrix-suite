from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools/qualification/baker_ts_frequency_qualification.py"


def _runner_module():
    spec = importlib.util.spec_from_file_location("baker_ts_frequency_runner", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_frequency_count_distinguishes_linear_and_nonlinear_geometries() -> None:
    runner = _runner_module()
    linear = np.asarray(((0.0, 0.0, -1.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)))
    bent = np.asarray(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)))

    assert runner._expected_frequency_count(linear) == 4
    assert runner._expected_frequency_count(bent) == 3


def test_exact_frequency_merge_accepts_complete_mac_studio_shard(tmp_path: Path) -> None:
    runner = _runner_module()
    commit = runner._repository_commit()
    contract_sha256 = runner._sha256(runner.CONTRACT_PATH)
    host = "mac-studio"
    case_ids = runner.ALL_CASE_IDS
    cases = [
            {
                "schema": runner.CASE_SCHEMA,
                "repository_commit": commit,
                "calculation_repository_commit": commit,
                "collector_repository_commit": commit,
                "host": host,
                "case_id": case_id,
                "name": f"case-{case_id:02d}",
                "imaginary_frequency_count": 1,
                "totally_symmetric_imaginary_frequency_count": 1,
                "full_space_hessian_index": 1,
                "symmetry_breaking_imaginary_frequency_count": 0,
                "artifact_checks": {"log": True},
                "acceptance_checks": {
                    "one_totally_symmetric_imaginary_frequency": True
                },
                "passed": True,
            }
        for case_id in case_ids
    ]
    payload = {
        "schema": runner.SHARD_SCHEMA,
        "repository_commit": commit,
        "collector_repository_commit": commit,
        "contract_sha256": contract_sha256,
        "host": host,
        "case_ids": list(case_ids),
        "passed": True,
        "cases": cases,
    }
    path = tmp_path / f"{host}.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    merged = runner.merge_shards((path,), tmp_path / "merged.json")

    assert merged["passed"] is True
    assert merged["passed_cases"] == merged["case_count"] == 25
    assert merged["full_space_first_order_cases"] == 25
    assert merged["symmetry_constrained_index_two_cases"] == 0
    assert [case["case_id"] for case in merged["cases"]] == list(range(1, 26))


def test_exact_frequency_merge_rejects_foreign_commit(tmp_path: Path) -> None:
    runner = _runner_module()
    payload = {
        "schema": runner.SHARD_SCHEMA,
        "repository_commit": "0" * 40,
        "collector_repository_commit": runner._repository_commit(),
        "contract_sha256": runner._sha256(runner.CONTRACT_PATH),
        "host": "mac-studio",
        "case_ids": list(runner.ALL_CASE_IDS),
        "passed": True,
        "cases": [],
    }
    path = tmp_path / "mac-studio.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    try:
        runner.merge_shards((path,), tmp_path / "merged.json")
    except RuntimeError as exc:
        assert "commit differs" in str(exc)
    else:
        raise AssertionError("foreign exact-frequency shard was accepted")
