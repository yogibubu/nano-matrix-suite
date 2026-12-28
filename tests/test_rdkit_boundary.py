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


def test_reference_modules_keep_the_default_shape_and_optional_bond_adapter():
    import pytest
    pytest.importorskip('rdkit')
    from matrix_switch.rdkit_fallback import rdkit_reference_modules
    standard=rdkit_reference_modules()
    extended=rdkit_reference_modules(include_bond_determination=True)
    assert len(standard)==3
    assert len(extended)==4
    assert all(a is b for a,b in zip(standard,extended[:3]))
    assert callable(extended[3].DetermineBonds)
