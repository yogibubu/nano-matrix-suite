from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "benchmarks" / "run_golden_matrix_workflow.py"
SPEC = importlib.util.spec_from_file_location("matrix_golden_workflow", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_golden_workflow_crosses_all_public_stage_boundaries(tmp_path):
    # Preserve the molecular numerical reference with its original field.
    # The canonical compiler hierarchy has a separate, explicitly selected prior.
    result = MODULE.run_workflow(tmp_path / "workflow", seed_reference=
        ROOT / "tests/fixtures/golden_corpus/zaff_water_b6dd.json")
    reference = json.loads(
        (ROOT / "tests" / "fixtures" / "golden_corpus" / "matrix_golden_workflow.json").read_text(
            encoding="utf-8"
        )
    )
    tolerance = float(reference["numeric_tolerance"])

    assert result["passed"] is True
    for stage, expected in reference["stages"].items():
        actual = result["stages"][stage]
        for key, value in expected.items():
            if isinstance(value, float):
                assert actual[key] == pytest.approx(value, abs=tolerance)
            else:
                assert actual[key] == value
    assert set(result["artifacts"]) == {
        "01-switch-water.xyz",
        "02-oracle-water.xyzin",
        "02-oracle-topology.json",
        "02b-switch-benzene.xyz",
        "02b-oracle-benzene.xyzin",
        "03-zaff-seed.json",
        "04-mifune-cypher-keymaker.npz",
    }
    assert all(len(digest) == 64 for digest in result["artifacts"].values())
    assert result["stages"]["apoc"] == {
        "cm5_owner": "APOC",
        "cm5_completeness": "COMPLETE",
    }
    assert result["stages"]["smith_link_soop"]["legacy_u_count"] == 0
    assert result["stages"]["smith_link_soop"]["link_converged"] is True
    assert result["stages"]["epoc"]["reaction_field_energy_hartree"] < 0.0
