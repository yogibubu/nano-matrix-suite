from __future__ import annotations

from pathlib import Path

from tools.audit import verify_oracle_install
from tools.build import build_oracle_release


ROOT = Path(__file__).resolve().parents[1]


def test_oracle_base_wheelhouse_is_closed_over_mandatory_matrix_dependencies():
    projects = list(build_oracle_release.BASE_PROJECTS)

    assert "matrix-qm" in projects
    assert "matrix-qm" not in build_oracle_release.GUI_PROJECTS
    assert build_oracle_release._missing_internal_dependencies(ROOT, projects) == []


def test_oracle_release_closure_reports_a_missing_matrix_dependency():
    projects = [name for name in build_oracle_release.BASE_PROJECTS if name != "matrix-qm"]

    assert build_oracle_release._missing_internal_dependencies(ROOT, projects) == [
        "matrix-apoc -> matrix-qm",
        "matrix-gfn2 -> matrix-qm",
        "matrix-oracle -> matrix-qm",
    ]


def test_oracle_gui_wheelhouse_is_closed_and_deduplicated():
    projects = list(
        dict.fromkeys(
            (*build_oracle_release.BASE_PROJECTS, *build_oracle_release.GUI_PROJECTS)
        )
    )

    assert len(projects) == len(set(projects))
    assert "matrix-kinetics" in projects
    assert "matrix-cypher" in projects
    assert "matrix-sentinel" in projects
    assert build_oracle_release._missing_internal_dependencies(ROOT, projects) == []


def test_oracle_release_includes_manual_and_release_notes():
    version = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    assert "docs/manuals/oracle_manual.pdf" in build_oracle_release.RELEASE_INPUTS
    assert f"docs/releases/ORACLE_{version}.md" in build_oracle_release.RELEASE_INPUTS
    assert "ethanol" in verify_oracle_install.EXPECTED
    assert "rings.py" in verify_oracle_install.EXPECTED_ORACLE_WHEEL_MODULES
    assert "lcb26_mapping.py" in verify_oracle_install.EXPECTED_ORACLE_WHEEL_MODULES
