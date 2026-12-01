"""Run the blind gas-phase alpha-pinene-water SERAPH benchmark."""

from __future__ import annotations

import json
import os
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

SETTINGS = {
    "SERAPH_BENCHMARK_CASES": "alpha-pinene",
    "SERAPH_BENCHMARK_MAX_WATER_COUNT": "1",
    "SERAPH_BENCHMARK_PROFILE": "gas-phase",
    "SERAPH_BENCHMARK_INITIALIZATION_PROVIDER": "orientation-stratified",
    "SERAPH_BENCHMARK_ORIENTATION_COVERAGE": "1",
    "SERAPH_BENCHMARK_HBOND_SAMPLING_POLICY": "atomic+pi",
    "SERAPH_BENCHMARK_RETENTION_POLICY": "hybrid",
    "SERAPH_BENCHMARK_HANDOFF_PROTOCOL": "l0-screen",
    "SERAPH_BENCHMARK_OUTPUT": str(HERE / "results_orientation"),
}


def main() -> None:
    protocol = json.loads((HERE / "ga_input.json").read_text(encoding="utf-8"))
    pi_groups = protocol["pareto_objectives"][1][
        "pi_acceptor_atom_groups_zero_based"
    ]
    SETTINGS["SERAPH_BENCHMARK_SOLUTE_PI_GROUPS_JSON"] = json.dumps(pi_groups)
    for name, value in SETTINGS.items():
        os.environ.setdefault(name, value)
    runpy.run_path(
        str(
            ROOT
            / "benchmarks/seraph/solvator_comparison/run_sentinel_ga.py"
        ),
        run_name="__main__",
    )


if __name__ == "__main__":
    main()
