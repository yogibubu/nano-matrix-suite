from __future__ import annotations

import pytest

from tools.audit.check_repository_hygiene import (
    check_canonical_structure_stack_versions,
    check_package_metadata,
    check_readme_package_inventory,
    check_resident_calculator_boundary,
    check_removed_markers,
    check_tool_layout,
    check_tracked_artifacts,
    tracked_artifact_error,
)


@pytest.mark.parametrize(
    "path",
    (
        "jobs/run/input.json",
        "packages/matrix-link/src/matrix_link/__pycache__/scan.pyc",
        "packages/matrix-link/src/matrix_link.egg-info/PKG-INFO",
        "state/keymaker-events.jsonl",
        ".pytest_cache/v/cache/nodeids",
    ),
)
def test_generated_tracked_paths_are_rejected(path: str) -> None:
    assert tracked_artifact_error(path) is not None


def test_scientific_source_paths_are_accepted() -> None:
    assert tracked_artifact_error("packages/matrix-link/src/matrix_link/scan.py") is None
    assert tracked_artifact_error("benchmarks/baker_ts/reference/results.json") is None


def test_repository_has_no_removed_routes_or_tracked_artifacts() -> None:
    assert check_removed_markers() == []
    assert check_tracked_artifacts() == []
    assert check_canonical_structure_stack_versions() == []
    assert check_package_metadata() == []
    assert check_readme_package_inventory() == []
    assert check_resident_calculator_boundary() == []
    assert check_tool_layout() == []
