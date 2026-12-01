#!/usr/bin/env python3
"""Reproducible local performance baseline for ORACLE, SMITH and Keymaker."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import socket
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Callable

import numpy as np

from matrix_chem import preprocess_to_enriched_xyz, write_validation_section
from matrix_fragments import write_fragment_build_section
from matrix_gaussian import validate_gaussian_readallgic_input
from matrix_oracle import (
    write_oracle_sonic_contract_from_xyzin,
    write_oracle_transition_state_geometry_contract_from_xyzin,
)
from matrix_numerics import numerical_matrix_rank
from matrix_smith import (
    build_gic_b_matrix,
    write_gicforge_build_sections,
    write_gicforge_gaussian_input,
)


SCHEMA = "matrix.performance.oracle_smith_keymaker.v1"
ROOT = Path(__file__).resolve().parents[2]
MINIMUM_SOURCE = ROOT / "tests/fixtures/golden_corpus/formic_acid_water.xyz"
TS_SOURCE = ROOT / "benchmarks/smith/baker_ts/geometries/02_hcch.xyz"
PROJECTOR_SOURCE = ROOT / "tests/fixtures/publication/pagodane.xyz"


def _git_text(*arguments: str) -> str:
    completed = subprocess.run(
        ("git", *arguments),
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return completed.stdout.strip() if completed.returncode == 0 else "UNKNOWN"


def _machine_profile() -> dict[str, object]:
    tracked_diff = _git_text("diff", "--binary", "--", "packages", "benchmarks", "tests")
    return {
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "git_commit": _git_text("rev-parse", "HEAD"),
        "tracked_worktree": (
            "clean"
            if not _git_text("status", "--porcelain", "--untracked-files=no")
            else "modified"
        ),
        "tracked_diff_sha256": hashlib.sha256(tracked_diff.encode("utf-8")).hexdigest(),
    }


def _measure(call: Callable[[], dict[str, object]], repeats: int) -> dict[str, object]:
    samples: list[float] = []
    result: dict[str, object] = {}
    for _index in range(repeats):
        started = perf_counter()
        result = call()
        samples.append(perf_counter() - started)
    return {
        "seconds": {
            "samples": samples,
            "median": statistics.median(samples),
            "minimum": min(samples),
        },
        "scientific_gate": result,
    }


def _minimum_pipeline() -> dict[str, object]:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        xyzin = root / "minimum.xyzin"
        preprocess_to_enriched_xyz(MINIMUM_SOURCE, xyzin)
        write_fragment_build_section(xyzin)
        write_validation_section(xyzin)
        contract = write_oracle_sonic_contract_from_xyzin(xyzin)
        definition = write_gicforge_build_sections(xyzin, symmetrize=True)
        target = root / "minimum.gjf"
        write_gicforge_gaussian_input(
            xyzin,
            target,
            route="#p HF/STO-3G Opt=ReadAllGIC",
        )
        routes = validate_gaussian_readallgic_input(target)
        return {
            "task_regime": "MINIMUM",
            "fragments": len(contract.primary_topology.fragments),
            "primitive_count": len(definition.primitives),
            "coordinate_count": len(definition.gics),
            "rank": definition.rank,
            "target_rank": definition.target_rank,
            "export_valid": bool(routes),
        }


def _transition_state_pipeline() -> dict[str, object]:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        xyzin = root / "transition-state.xyzin"
        preprocess_to_enriched_xyz(TS_SOURCE, xyzin)
        write_fragment_build_section(xyzin)
        write_validation_section(xyzin)
        write_oracle_sonic_contract_from_xyzin(xyzin)
        contract = write_oracle_transition_state_geometry_contract_from_xyzin(xyzin)
        definition = write_gicforge_build_sections(
            xyzin,
            fragment_context="transition_state",
            symmetrize=True,
        )
        rows = np.asarray(build_gic_b_matrix(definition).rows, dtype=float)
        return {
            "task_regime": "TRANSITION_STATE",
            "category": contract.category_id,
            "primitive_count": len(definition.primitives),
            "coordinate_count": len(definition.gics),
            "rank": numerical_matrix_rank(rows, absolute_tolerance=1.0e-8),
            "target_rank": definition.target_rank,
        }


def _salc_projector_pipeline() -> dict[str, object]:
    with TemporaryDirectory() as directory:
        xyzin = Path(directory) / "pagodane.xyzin"
        preprocess_to_enriched_xyz(PROJECTOR_SOURCE, xyzin)
        write_validation_section(xyzin)
        definition = write_gicforge_build_sections(
            xyzin,
            symmetrize=False,
            local_salc=True,
        )
        rows = np.asarray(build_gic_b_matrix(definition).rows, dtype=float)
        return {
            "primitive_count": len(definition.primitives),
            "coordinate_count": len(definition.gics),
            "rank": numerical_matrix_rank(rows, absolute_tolerance=1.0e-8),
            "target_rank": definition.target_rank,
            "families": sorted({item.family for item in definition.gics}),
        }


def _keymaker_import() -> dict[str, object]:
    completed = subprocess.run(
        (sys.executable, "-c", "from matrix_gui.keymaker_cli import main"),
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return {
        "return_code": completed.returncode,
        "stderr": completed.stderr.strip(),
    }


def run_benchmarks(*, repeats: int = 1) -> dict[str, object]:
    if repeats < 1:
        raise ValueError("benchmark repeats must be positive")
    return {
        "schema": SCHEMA,
        "timing_policy": "report_only_no_machine_independent_wall_thresholds",
        "machine_profile": _machine_profile(),
        "repeats": repeats,
        "benchmarks": {
            "minimum_oracle_smith_gaussian": _measure(_minimum_pipeline, repeats),
            "transition_state_oracle_smith": _measure(_transition_state_pipeline, repeats),
            "salc_projector": _measure(_salc_projector_pipeline, repeats),
            "keymaker_fresh_import": _measure(_keymaker_import, repeats),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    payload = run_benchmarks(repeats=args.repeats)
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(text, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
