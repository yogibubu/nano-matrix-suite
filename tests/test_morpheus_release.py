from __future__ import annotations

from pathlib import Path

from tools.audit import verify_morpheus_install
from tools.build import build_morpheus_release


ROOT = Path(__file__).resolve().parents[1]


def test_morpheus_wheelhouse_is_closed_over_runtime_dependencies() -> None:
    assert build_morpheus_release._missing_internal_dependencies(
        ROOT, build_morpheus_release.PROJECTS
    ) == []


def test_morpheus_release_contains_manual_notes_and_standalone_gate() -> None:
    version = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    assert "docs/manuals/morpheus_manual.pdf" in build_morpheus_release.RELEASE_INPUTS
    assert f"docs/releases/MORPHEUS_{version}.md" in build_morpheus_release.RELEASE_INPUTS
    assert "tools/build/build_morpheus_release.py" in build_morpheus_release.RELEASE_INPUTS
    assert "tools/audit/verify_morpheus_install.py" in build_morpheus_release.RELEASE_INPUTS
    assert {
        "cli.py",
        "cli_commands.py",
        "cli_parser.py",
        "cli_support.py",
    } <= verify_morpheus_install.EXPECTED_WHEEL_MODULES


def test_morpheus_release_builder_supports_exported_trees(tmp_path: Path) -> None:
    assert build_morpheus_release._revision(tmp_path) == "unknown"
    assert build_morpheus_release._dirty_release_inputs(tmp_path) == []


def test_morpheus_standalone_cli_has_no_matrix_cli_runtime_import() -> None:
    cli = (
        ROOT
        / "packages/matrix-morpheus/src/matrix_morpheus/cli.py"
    ).read_text(encoding="utf-8")
    commands = (
        ROOT
        / "packages/matrix-morpheus/src/matrix_morpheus/cli_commands.py"
    ).read_text(encoding="utf-8")
    assert "matrix_core.cli" not in cli
    assert "matrix_cli" not in cli
    assert "matrix_cli" not in commands
