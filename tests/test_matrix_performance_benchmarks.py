from __future__ import annotations

import importlib.util
import json
from pathlib import Path


BENCHMARK = (
    Path(__file__).resolve().parents[1]
    / "benchmarks/performance/benchmark_oracle_smith_keymaker.py"
)
BASELINES = BENCHMARK.with_name("oracle_smith_keymaker_baselines.json")


def _benchmark_module():
    specification = importlib.util.spec_from_file_location(
        "matrix_oracle_smith_keymaker_benchmark",
        BENCHMARK,
    )
    assert specification is not None and specification.loader is not None
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def test_performance_baseline_has_scientific_gates_without_wall_thresholds() -> None:
    payload = _benchmark_module().run_benchmarks(repeats=1)

    assert payload["schema"] == "matrix.performance.oracle_smith_keymaker.v1"
    assert payload["timing_policy"] == (
        "report_only_no_machine_independent_wall_thresholds"
    )
    profile = payload["machine_profile"]
    assert profile["machine"]
    assert profile["logical_cpu_count"] >= 1
    assert len(profile["tracked_diff_sha256"]) == 64
    benchmarks = payload["benchmarks"]
    minimum = benchmarks["minimum_oracle_smith_gaussian"]["scientific_gate"]
    transition_state = benchmarks["transition_state_oracle_smith"]["scientific_gate"]
    projector = benchmarks["salc_projector"]["scientific_gate"]
    startup = benchmarks["keymaker_fresh_import"]["scientific_gate"]

    assert minimum["task_regime"] == "MINIMUM"
    assert minimum["rank"] == minimum["target_rank"]
    assert minimum["export_valid"] is True
    assert transition_state["task_regime"] == "TRANSITION_STATE"
    assert transition_state["rank"] == transition_state["target_rank"]
    assert projector["rank"] == projector["target_rank"] == 114
    assert startup == {"return_code": 0, "stderr": ""}
    assert all(
        record["seconds"]["median"] > 0.0 for record in benchmarks.values()
    )


def test_host_baselines_are_explicit_and_never_cross_compared() -> None:
    payload = json.loads(BASELINES.read_text(encoding="utf-8"))

    assert payload["schema"] == "matrix.performance.oracle_smith_keymaker.baselines.v1"
    assert payload["comparison_policy"] == {
        "scientific_gates_are_mandatory": True,
        "timings_are_compared_only_within_the_same_machine_profile": True,
        "wall_time_thresholds_are_not_shared_between_hosts": True,
        "minimum_repeats": 3,
    }
    assert set(payload["hosts"]) == {"LAPTOP", "MAC-STUDIO", "ORACLE"}
    for name in ("LAPTOP", "MAC-STUDIO", "ORACLE"):
        record = payload["hosts"][name]
        assert record["status"] == "MEASURED"
        assert record["repeats"] >= 3
        assert all(value > 0.0 for value in record["median_seconds"].values())
