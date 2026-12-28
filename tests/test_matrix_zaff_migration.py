from __future__ import annotations

from pathlib import Path
import subprocess

import numpy as np

from matrix_architect import ZAFF_EXPANSION
from matrix_core import capability_providers, package_capability
from matrix_zaff import (
    LEGACY_ZAFF_SCHEMA_PREFIX,
    ZAFF_FORCE_FIELD_SCHEMA,
    ZAFF_SCHEMA_PREFIX,
    ZaffArtifact,
    normalize_legacy_zaff_payload,
)


def test_zaff_public_identity_and_registry_are_canonical():
    contract = package_capability("zaff")

    assert ZAFF_EXPANSION == "Zoomable Asymptotically-Correct Force Field"
    assert contract.package == "matrix-zaff"
    assert contract.import_name == "matrix_zaff"
    assert "ZAFF_ENERGY_GRADIENT_HESSIAN" in contract.capabilities
    assert capability_providers("ZAFF_EVALUATION") == (contract,)


def test_legacy_schema_adapter_is_recursive_and_does_not_mutate_input():
    legacy_prefix = "matrix." + "zi" + "on."
    payload = {
        "schema": legacy_prefix + "force_field.v1",
        "nested": [{"force_field_schema": legacy_prefix + "anharmonic.v1"}],
        "backend": "zaff",
    }

    normalized = normalize_legacy_zaff_payload(payload)

    assert LEGACY_ZAFF_SCHEMA_PREFIX == legacy_prefix
    assert ZAFF_SCHEMA_PREFIX == "matrix.zaff."
    assert payload["schema"] == legacy_prefix + "force_field.v1"
    assert normalized == {
        "schema": "matrix.zaff.force_field.v1",
        "nested": [{"force_field_schema": "matrix.zaff.anharmonic.v1"}],
        "backend": "zaff",
    }


def test_legacy_force_field_enters_the_single_zaff_runtime():
    legacy_prefix = "matrix." + "zi" + "on."
    payload = {
        "schema": legacy_prefix + "force_field.v1",
        "atoms": ["H"],
        "reference_coordinates_angstrom": [[0.0, 0.0, 0.0]],
        "energy_reference_hartree": 0.0,
        "gradient_reference_hartree_per_bohr": [0.0, 0.0, 0.0],
        "hessian_hartree_per_bohr2": np.eye(3).tolist(),
    }

    artifact = ZaffArtifact.from_dict(payload)

    assert artifact.schema == ZAFF_FORCE_FIELD_SCHEMA
    assert type(artifact).__name__ == "ZaffArtifact"


def test_only_compatibility_adapter_contains_the_retired_name():
    root = Path(__file__).resolve().parents[1]
    retired_name = "zi" + "on"
    retired_markers = (
        rf"matrix[._-]{retired_name}|MATRIX_{retired_name.upper()}|"
        rf"\b({retired_name}|{retired_name.upper()})\b|"
        rf"{retired_name.title()}[A-Z]|{retired_name}_"
    )
    completed = subprocess.run(
        (
            "git",
            "grep",
            "-n",
            "-E",
            retired_markers,
            "--",
            ".gitattributes",
            ".github",
            ".gitignore",
            "README.md",
            "benchmarks",
            "docs",
            "packages",
            "pyproject.toml",
            "tests",
            "tools",
            # Immutable before-cutover records retain actual installed names.
            ":(exclude)docs/audit/reference/release/input-runtime-versions.json",
            ":(exclude)docs/audit/reference/release/runtime-cutover-before.json",
        ),
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    matches = tuple(line for line in completed.stdout.splitlines() if line.strip())
    adapter = (
        root
        / "packages"
        / "matrix-zaff"
        / "src"
        / "matrix_zaff"
        / "compatibility.py"
    )

    assert completed.returncode in {0, 1}
    assert retired_name in adapter.read_text(encoding="utf-8").casefold()
    assert all(
        line.startswith(
            "packages/matrix-zaff/src/matrix_zaff/compatibility.py:"
        )
        for line in matches
    )
