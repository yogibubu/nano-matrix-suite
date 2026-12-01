from __future__ import annotations

import json
from pathlib import Path
import shutil

import pytest

from matrix_link import (
    MINIMUM_REGRESSION_CONTRACT_SCHEMA,
    MinimumRegressionContractError,
    load_minimum_regression_contract,
)


ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT / "benchmarks/link/minimum_regression_contract/manifest.json"


def test_minimum_contract_freezes_covalent_and_noncovalent_results() -> None:
    contract = load_minimum_regression_contract(CONTRACT)

    assert contract.payload["schema"] == MINIMUM_REGRESSION_CONTRACT_SCHEMA
    assert len(contract.cases) == 18
    assert sum(case["domain"] == "covalent" for case in contract.cases) == 6
    assert sum(case["domain"] == "noncovalent" for case in contract.cases) == 12
    assert all(case["link_analytic_steps"] > 0 for case in contract.cases)
    assert all(case["link_numerical_steps"] > 0 for case in contract.cases)
    assert {case["system"] for case in contract.cases if case["domain"] == "covalent"} == {
        "cubane",
        "xylose",
        "glucose",
        "fructose",
        "saccharin",
        "ferrocene",
    }


def test_minimum_contract_rejects_tampered_table(tmp_path: Path) -> None:
    copied = tmp_path / "minimum_contract"
    shutil.copytree(CONTRACT.parent, copied)
    table = copied / "noncovalent_minima.csv"
    table.write_text(table.read_text(encoding="utf-8").replace(",7,7,", ",8,7,", 1))

    with pytest.raises(MinimumRegressionContractError, match="table SHA-256"):
        load_minimum_regression_contract(copied / "manifest.json")


def test_minimum_contract_rejects_transition_state_fallback(tmp_path: Path) -> None:
    copied = tmp_path / "minimum_contract"
    shutil.copytree(CONTRACT.parent, copied)
    manifest = copied / "manifest.json"
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["acceptance_policy"]["transition_state_fallbacks_forbidden"] = False
    manifest.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(MinimumRegressionContractError, match="fallback policy"):
        load_minimum_regression_contract(manifest)
