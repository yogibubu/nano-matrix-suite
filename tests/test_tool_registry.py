"""Regression checks for catalog coverage and cross-directory duplicate detection."""

from __future__ import annotations

import json

from tools.audit.check_tool_registry import ROOT, check_registry


def sample(tmp_path):
    """Create a small repository with the same registry policy as production."""
    registry = json.loads((ROOT / "tools/tool_registry.json").read_text())
    registry["tools"] = {}
    registry["compatibility_entrypoints"] = {}
    registry["historical_entrypoints"] = []
    for relative, content, status, scope in (
        ("tools/audit/check.py", '"""Audit sample."""\nVALUE = 1\n', "maintained", None),
        ("scripts/example.py", '"""Script sample."""\nVALUE = 2\n', "review", None),
        ("scripts/qualify_sparks_sample.py", '"""Development sample."""\nVALUE = 3\n', "development", "sparks"),
    ):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        entry = dict(family="audit", status=status, purpose="Test sample", responsibility="repository/audit")
        if scope:
            entry["scope"] = scope
        registry["tools"][relative] = entry
    return registry


def test_repository_catalog_is_complete():
    assert check_registry() == []


def test_uncatalogued_scripts_and_stale_entries_are_rejected(tmp_path):
    registry = sample(tmp_path)
    assert check_registry(tmp_path, registry) == []
    (tmp_path / "scripts/new.py").write_text('"""New tool."""')
    (tmp_path / "scripts/example.py").unlink()
    errors = check_registry(tmp_path, registry)
    assert "uncatalogued tool: scripts/new.py" in errors
    assert "missing catalogued tool: scripts/example.py" in errors


def test_duplicates_are_detected_across_tools_and_scripts(tmp_path):
    registry = sample(tmp_path)
    (tmp_path / "scripts/example.py").write_bytes((tmp_path / "tools/audit/check.py").read_bytes())
    assert any("exact duplicate tools:" in error for error in check_registry(tmp_path, registry))
    registry["policies"]["one_canonical_tool_per_hash"] = False
    assert check_registry(tmp_path, registry) == []


def test_development_scopes_are_enforced_and_still_audited(tmp_path):
    registry = sample(tmp_path)
    entry = registry["tools"]["scripts/qualify_sparks_sample.py"]
    entry["status"] = "maintained"
    assert any("development scope misclassified" in error for error in check_registry(tmp_path, registry))
    registry["policies"]["development_scopes_are_not_consolidated"] = False
    assert check_registry(tmp_path, registry) == []


def test_missing_docstring_and_syntax_errors_are_rejected(tmp_path):
    registry = sample(tmp_path)
    (tmp_path / "scripts/example.py").write_text("VALUE = 9")
    assert any("lacks module documentation" in error for error in check_registry(tmp_path, registry))
    (tmp_path / "scripts/example.py").write_text("invalid(")
    assert any("does not parse" in error for error in check_registry(tmp_path, registry))


def test_compatibility_targets_must_exist_and_are_checked(tmp_path):
    registry = sample(tmp_path)
    registry["compatibility_entrypoints"]["scripts/example.py"] = "tools/audit/check.py"
    registry["tools"]["scripts/example.py"]["status"] = "compatibility"
    assert any("does not target canonical tool" in error for error in check_registry(tmp_path, registry))
    registry["policies"]["compatibility_wrappers_must_target_canonical_tools"] = False
    assert check_registry(tmp_path, registry) == []
    registry["compatibility_entrypoints"]["scripts/example.py"] = "../outside.py"
    assert any("unsafe canonical target" in error for error in check_registry(tmp_path, registry))
