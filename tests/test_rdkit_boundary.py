from __future__ import annotations

from pathlib import Path

from tools.audit.check_rdkit_boundary import ROOT, violations


def test_rdkit_has_one_pinned_optional_fallback_owner():
    assert violations(ROOT) == []


def test_rdkit_boundary_rejects_direct_imports(tmp_path: Path):
    forbidden = tmp_path / "packages" / "example" / "direct.py"
    forbidden.parent.mkdir(parents=True)
    forbidden.write_text("from rdkit import Chem\n", encoding="utf-8")

    found = violations(tmp_path)

    assert len(found) == 1
    assert "direct RDKit import" in found[0]


def test_rdkit_boundary_excludes_experimental_gfn2_benchmark(tmp_path: Path):
    experimental = tmp_path / "benchmarks" / "matrix_gfn2_tblite_scaling" / "reference.py"
    experimental.parent.mkdir(parents=True)
    experimental.write_text("from rdkit import Chem\n", encoding="utf-8")

    assert violations(tmp_path) == []
