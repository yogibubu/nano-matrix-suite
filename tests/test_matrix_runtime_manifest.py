from __future__ import annotations

import json

from matrix_core import runtime_manifest
from matrix_core.package_registry import PACKAGE_CAPABILITIES
from matrix_core.runtime_manifest import (
    RUNTIME_MANIFEST_SCHEMA,
    build_runtime_manifest,
    write_runtime_manifest,
)


def test_runtime_manifest_has_one_canonical_matrix_core_owner(tmp_path):
    payload = build_runtime_manifest()

    assert payload["schema"] == RUNTIME_MANIFEST_SCHEMA
    assert payload["python_abi"]
    assert payload["architecture"]
    assert payload["operating_system"]
    assert len(payload["manifest_sha256"]) == 64
    assert isinstance(payload["qualified"], bool)

    destination = tmp_path / "runtime.json"
    written = write_runtime_manifest(destination)

    assert json.loads(destination.read_text(encoding="utf-8")) == written


def test_runtime_manifest_rejects_a_retired_or_missing_distribution(monkeypatch):
    class Distribution:
        def __init__(self, name):
            self.metadata = {"Name": name}
            self.version = "0.1.0rc8"

    names = [contract.package for contract in PACKAGE_CAPABILITIES]
    names.remove("matrix-zaff")
    retired_distribution = "matrix-" + "zi" + "on"
    names.append(retired_distribution)
    monkeypatch.setattr(
        runtime_manifest.metadata,
        "distributions",
        lambda: [Distribution(name) for name in names],
    )

    payload = build_runtime_manifest()

    assert payload["qualified"] is False
    assert payload["missing_packages"] == ["matrix-zaff"]
    assert payload["unexpected_packages"] == [retired_distribution]


def test_runtime_manifest_allows_current_experimental_distributions(monkeypatch):
    class Distribution:
        def __init__(self, name):
            self.metadata = {"Name": name}
            self.version = "0.1.0rc8"

    experimental = {"matrix-fragment-ndo", "matrix-geomlearn", "matrix-pdvci"}
    names = {contract.package for contract in PACKAGE_CAPABILITIES} | experimental
    monkeypatch.setattr(
        runtime_manifest.metadata,
        "distributions",
        lambda: [Distribution(name) for name in names],
    )

    payload = build_runtime_manifest()

    assert payload["qualified"] is True
    assert payload["unexpected_packages"] == []
    assert payload["experimental_packages"] == sorted(experimental)
