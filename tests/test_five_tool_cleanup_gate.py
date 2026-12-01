"""Consolidation gates for the five-tool cleanup phase."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_switch_package_import_is_lightweight_and_lazy() -> None:
    probe = """
import sys
import matrix_switch
assert 'matrix_switch.depict' not in sys.modules
assert 'matrix_switch.geometry' not in sys.modules
assert 'PIL' not in sys.modules
matrix_switch.parse_smiles('O')
assert 'matrix_switch.parser' in sys.modules
assert 'matrix_switch.depict' not in sys.modules
assert 'PIL' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", probe], check=True, cwd=ROOT)


def test_oracle_policy_manifests_are_cached_but_caller_safe() -> None:
    from matrix_oracle.coordinate_atlas import (
        _coordinate_atlas_policy_manifest_json,
        coordinate_atlas_policy_manifest,
    )
    from matrix_oracle.perception_policy import (
        _chemical_perception_policy_manifest_json,
        chemical_perception_policy_manifest,
    )

    factories = (
        (coordinate_atlas_policy_manifest, _coordinate_atlas_policy_manifest_json),
        (chemical_perception_policy_manifest, _chemical_perception_policy_manifest_json),
    )
    for public_factory, cached_factory in factories:
        cached_factory.cache_clear()
        first = public_factory()
        digest = first["sha256"]
        first["sha256"] = "caller-mutation"
        second = public_factory()
        assert second["sha256"] == digest
        assert cached_factory.cache_info().hits == 1
        assert cached_factory.cache_info().misses == 1


def test_dead_oracle_babel_alias_has_been_removed() -> None:
    assert not (ROOT / "packages/matrix-link/src/oracle_babel/__init__.py").exists()
