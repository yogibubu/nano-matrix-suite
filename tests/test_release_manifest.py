from __future__ import annotations

import importlib.util
import re
from pathlib import Path
import tomllib


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "build" / "build_release_manifest.py"


def _load_release_manifest_module():
    spec = importlib.util.spec_from_file_location("build_release_manifest", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_release_manifest_records_the_complete_synchronized_suite():
    payload = _load_release_manifest_module().build_release_manifest(ROOT)
    package_files = sorted(
        path for path in ROOT.glob("packages/*/pyproject.toml")
        if tomllib.loads(path.read_text(encoding="utf-8"))
        .get("tool", {}).get("matrix", {}).get("release") is not False
    )

    assert payload["schema"] == "matrix.release.manifest.v1"
    assert payload["version"] == (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    assert payload["package_count"] == len(package_files) == 41
    assert len(payload["package_manifests"]) == 41
    assert len({entry["name"] for entry in payload["package_manifests"]}) == 41
    assert all(entry["version"] == payload["version"] for entry in payload["package_manifests"])
    assert all(len(entry["sha256"]) == 64 for entry in payload["package_manifests"])


def test_current_suite_documentation_cannot_drift_from_package_inventory():
    package_names = {
        path.parent.name for path in ROOT.glob("packages/*/pyproject.toml")
        if tomllib.loads(path.read_text(encoding="utf-8"))
        .get("tool", {}).get("matrix", {}).get("release") is not False
    }
    package_count = len(package_names)
    registry_path = ROOT / "docs" / "architecture" / "MATRIX_PACKAGE_CAPABILITY_REGISTRY.md"
    registry_text = registry_path.read_text(encoding="utf-8")
    documented_names = set(
        re.findall(r"^\| `(matrix-[a-z0-9-]+)` \|", registry_text, re.MULTILINE)
    )

    assert documented_names == package_names

    expected_phrases = {
        ROOT / "README.md": (
            f"contains {package_count} version-synchronized component packages",
            f"covers all {package_count} packages",
        ),
        registry_path: (f"covers all {package_count}",),
        ROOT / "docs" / "RELEASE_MATRIX.md": (
            f"all {package_count} wheels",
            f"{package_count} packages and every required native extension",
        ),
        ROOT / "docs" / "architecture" / "MATRIX_MULTI_HOST_EXECUTION.md": (
            f"with all {package_count} package definitions",
        ),
    }
    for path, phrases in expected_phrases.items():
        text = " ".join(path.read_text(encoding="utf-8").split())
        for phrase in phrases:
            assert phrase in text, f"{path.relative_to(ROOT)} is missing {phrase!r}"
