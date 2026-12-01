"""Run the frozen-kernel and multi-seed camphor--water sensitivity audit."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DRIVER = ROOT / "benchmarks/seraph/solvator_comparison/run_sentinel_ga.py"
OUTPUT = HERE / "zaff_sensitivity_summary.json"

BASE = {
    "SERAPH_BENCHMARK_CASES": "camphor",
    "SERAPH_BENCHMARK_MAX_WATER_COUNT": "3",
    "SERAPH_BENCHMARK_PROFILE": "gas-phase",
    "SERAPH_BENCHMARK_INITIALIZATION_PROVIDER": "orientation-stratified",
    "SERAPH_BENCHMARK_ORIENTATION_COVERAGE": "1",
    "SERAPH_BENCHMARK_HBOND_SAMPLING_POLICY": "atomic",
    "SERAPH_BENCHMARK_RETENTION_POLICY": "hybrid",
    "SERAPH_BENCHMARK_HANDOFF_PROTOCOL": "l0-screen",
    "SERAPH_BENCHMARK_MAXIMUM_MINIMA": "32",
    "SERAPH_BENCHMARK_MAXIMUM_EXPERIMENTAL_MINIMA": "16",
    "SERAPH_BENCHMARK_SEARCH_MODEL": "zaff-rigid",
    "SERAPH_BENCHMARK_ZAFF_PARAMETER_SOURCE": "gfnff",
    "SERAPH_BENCHMARK_ZAFF_RADIAL_EVALUATION": "analytic",
    "SERAPH_BENCHMARK_GAS_MAX_CENTROID_DISTANCE_ANGSTROM": "12.0",
    "SERAPH_BENCHMARK_GAS_NONCOVALENT_CONTACT_SCALE": "1.15",
    "SERAPH_BENCHMARK_SEED": "20260729",
}

VARIANTS = {
    "nominal": {},
    "guard_15A": {"SERAPH_BENCHMARK_GAS_MAX_CENTROID_DISTANCE_ANGSTROM": "15.0"},
    "contact_scale_1p10": {"SERAPH_BENCHMARK_GAS_NONCOVALENT_CONTACT_SCALE": "1.10"},
    "contact_scale_1p20": {"SERAPH_BENCHMARK_GAS_NONCOVALENT_CONTACT_SCALE": "1.20"},
    "radial_lookup": {"SERAPH_BENCHMARK_ZAFF_RADIAL_EVALUATION": "lookup"},
    "hbond_cutoff_2p3A": {"SERAPH_BENCHMARK_HBOND_DISTANCE_CUTOFF_ANGSTROM": "2.3"},
    "hbond_cutoff_2p7A": {"SERAPH_BENCHMARK_HBOND_DISTANCE_CUTOFF_ANGSTROM": "2.7"},
    "hbond_width_0p15A": {"SERAPH_BENCHMARK_HBOND_DISTANCE_WIDTH_ANGSTROM": "0.15"},
    "hbond_width_0p25A": {"SERAPH_BENCHMARK_HBOND_DISTANCE_WIDTH_ANGSTROM": "0.25"},
    "hbond_angle_20deg": {"SERAPH_BENCHMARK_HBOND_ANGLE_WIDTH_DEGREES": "20.0"},
    "hbond_angle_30deg": {"SERAPH_BENCHMARK_HBOND_ANGLE_WIDTH_DEGREES": "30.0"},
    "seed_20260731": {"SERAPH_BENCHMARK_SEED": "20260731"},
    "seed_20260802": {"SERAPH_BENCHMARK_SEED": "20260802"},
    "seed_20260804": {"SERAPH_BENCHMARK_SEED": "20260804"},
    "seed_20260806": {"SERAPH_BENCHMARK_SEED": "20260806"},
}
for _seed in (20260731, 20260802, 20260804, 20260806):
    for _guard in (15,):
        VARIANTS[f"guard_{_guard}A_seed_{_seed}"] = {
            "SERAPH_BENCHMARK_GAS_MAX_CENTROID_DISTANCE_ANGSTROM": str(float(_guard)),
            "SERAPH_BENCHMARK_SEED": str(_seed),
        }


def _maximum_centroid_distance(path: Path, water_count: int) -> float:
    lines = path.read_text(encoding="utf-8").splitlines()[2:]
    coordinates = [tuple(float(value) for value in line.split()[1:4]) for line in lines]
    groups = [coordinates[:27]] + [
        coordinates[27 + 3 * index : 30 + 3 * index]
        for index in range(water_count)
    ]
    centroids = [
        tuple(sum(row[axis] for row in group) / len(group) for axis in range(3))
        for group in groups
    ]
    return max(
        math.dist(left, right)
        for index, left in enumerate(centroids)
        for right in centroids[index + 1 :]
    )


def _record_summary(record: dict[str, object]) -> dict[str, object]:
    candidate_records = record.get("retained_candidate_records", [])
    motifs = sorted(
        {
            str(item.get("experimental_motif_signature", ""))
            for item in candidate_records
            if isinstance(item, dict) and item.get("experimental_motif_signature")
        }
    )
    distances = [
        _maximum_centroid_distance(Path(str(item["xyz"])), int(record["water_count"]))
        for item in candidate_records
        if isinstance(item, dict)
        and item.get("xyz")
    ]
    return {
        "water_count": int(record["water_count"]),
        "wall_seconds": float(record["wall_seconds"]),
        "evaluations": int(record["evaluations"]),
        "feasible_archive_size": int(record["feasible_archive_size"]),
        "pareto_size": int(record["pareto_size"]),
        "retained_minima": int(record["cypher_optimized_minima_retained"]),
        "physical_energy_hartree": float(record["physical_energy_hartree"]),
        "hydrogen_bond_network_score": float(record["hydrogen_bond_network_score"]),
        "maximum_retained_fragment_centroid_distance_angstrom": max(distances, default=None),
        "motif_signatures": motifs,
    }


def main() -> None:
    results: list[dict[str, object]] = []
    with tempfile.TemporaryDirectory(prefix="matrix_zaff_sensitivity_") as temporary:
        temporary_root = Path(temporary)
        for name, overrides in VARIANTS.items():
            output = temporary_root / name
            env = dict(os.environ)
            env.update(BASE)
            env.update(overrides)
            env["SERAPH_BENCHMARK_OUTPUT"] = str(output)
            started = time.perf_counter()
            completed = subprocess.run(
                [sys.executable, str(DRIVER)],
                cwd=ROOT,
                env=env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                check=False,
            )
            elapsed = time.perf_counter() - started
            if completed.returncode != 0:
                raise RuntimeError(f"{name} failed:\n{completed.stdout[-4000:]}")
            records_path = output / "camphor_gas_phase_composition_records.json"
            payload = json.loads(records_path.read_text(encoding="utf-8"))
            results.append(
                {
                    "name": name,
                    "overrides": overrides,
                    "process_wall_seconds": elapsed,
                    "records": [_record_summary(item) for item in payload["records"]],
                }
            )
            print(f"{name}: {elapsed:.3f} s", flush=True)
    summary = {
        "schema": "matrix.seraph.zaff-fixed-kernel-sensitivity.v1",
        "base_environment": BASE,
        "variants": results,
    }
    OUTPUT.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
