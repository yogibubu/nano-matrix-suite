from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "benchmarks" / "architect_zaff_publication_figures.py"


def _load_figure_module():
    if not SCRIPT.exists():
        pytest.skip("optional publication figure source is not shipped standalone")
    spec = importlib.util.spec_from_file_location("architect_zaff_publication_figures", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_force_constant_unit_families_are_chemical_and_dimensionally_separate():
    module = _load_figure_module()

    assert module._coupling_unit_family(("Stre0001:1*R(1,2)", "Stre0002:1*R(2,3)")) == (
        "stretch-stretch"
    )
    assert module._coupling_unit_family(("Stre0001:1*R(1,2)", "XAng0001:1*A(1,2,3)")) == (
        "stretch-angular"
    )
    assert module._coupling_unit_family(("RPck0001:1*U(1,2,3,4)", "OuPl0001:1*U(2,1,3,5)")) == (
        "angular-angular"
    )
