"""Repository test bootstrap for source-tree helper modules."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

# Numba's default OpenMP threading layer can abort while initializing after
# Torch/MPS and the other native scientific runtimes have already created
# their worker pools in the full repository suite.  The built-in workqueue
# layer preserves parallel test coverage without sharing that runtime.
os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Shared test fixtures and saved verification scripts are test-only helpers.
for _directory in (Path(ROOT) / "tests", Path(ROOT) / "scripts",
                   Path(ROOT) / "benchmarks" / "mode_blocks"):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

# A source-tree test run must not mix editable packages from other worktrees.
# Match matrix_env.sh: this checkout takes precedence over installed sources.
_SOURCE_ROOTS = [str(path) for path in sorted((Path(ROOT) / "packages").glob("*/src"))]
sys.path[:] = _SOURCE_ROOTS + [path for path in sys.path if path not in _SOURCE_ROOTS]
# CLI subprocesses must exercise the same candidate, including when their
# working directory is a temporary project. Retain external plugin paths only
# after the complete candidate source prefix.
_SOURCE_ENV_PATHS = [*_SOURCE_ROOTS, ROOT]
_SOURCE_ENV_PATHS.extend(path for path in os.environ.get("PYTHONPATH", "").split(os.pathsep)
                         if path and path not in _SOURCE_ENV_PATHS)
os.environ["PYTHONPATH"] = os.pathsep.join(_SOURCE_ENV_PATHS)


@pytest.fixture
def authorized_test_calculation_parent(tmp_path, monkeypatch):
    """Authorize one resource-bounded workflow containing only test doubles.

    Tests using this fixture may launch the repository's deterministic mock
    drivers/evaluators.  It is intentionally opt-in and does not authorize a
    real electronic-structure backend.
    """

    from matrix_core import (
        CALCULATION_AUTHORIZATION_BUNDLE_ENV,
        CalculationResources,
        authorize_calculation_launch,
        build_calculation_launch_plan,
        write_calculation_authorization_bundle,
    )

    source = tmp_path / "authorized-test-parent.inp"
    source.write_text("synthetic test workflow only\n", encoding="utf-8")
    plan = build_calculation_launch_plan(
        backend="pytest/synthetic-workflow",
        input_path=source,
        command=("pytest-synthetic-workflow", str(source)),
        resources=CalculationResources(
            process_count=1,
            threads_per_process=8,
            memory_per_job_gb=8.0,
            concurrent_jobs=8,
        ),
    )
    authorization = authorize_calculation_launch(
        plan,
        approved_plan_sha256=plan.sha256,
        authorized_by="pytest",
    )
    bundle = write_calculation_authorization_bundle(
        tmp_path / "calculation-authorization.json",
        plan,
        authorization,
    )
    monkeypatch.setenv(CALCULATION_AUTHORIZATION_BUNDLE_ENV, str(bundle))
    return plan
