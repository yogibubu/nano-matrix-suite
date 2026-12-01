from __future__ import annotations

import json
from pathlib import Path
import shutil

import pytest

from matrix_link import (
    BAKER_TS_REGRESSION_CONTRACT_SCHEMA,
    BakerTsRegressionContractError,
    load_baker_ts_regression_contract,
)


ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT / "benchmarks/smith/baker_ts/link_final_reference/manifest.json"


def test_baker_ts_final_contract_certifies_all_25_cases() -> None:
    contract = load_baker_ts_regression_contract(CONTRACT, repository_root=ROOT)

    assert contract.payload["schema"] == BAKER_TS_REGRESSION_CONTRACT_SCHEMA
    assert [case["case_id"] for case in contract.cases] == list(range(1, 26))
    assert contract.payload["summary"] == {
        "g16_native": {
            "converged_cases": 25,
            "mean_iterations": 14.32,
            "total_iterations": 358,
        },
        "link_gdv": {
            "converged_cases": 25,
            "mean_iterations": 9.64,
            "total_iterations": 241,
        },
        "sonic_readallgic": {
            "converged_cases": 25,
            "mean_iterations": 11.12,
            "total_iterations": 278,
        },
    }


def test_baker_ts_final_contract_certifies_exact_frequency_scope_and_ts20_source() -> None:
    contract = load_baker_ts_regression_contract(CONTRACT, repository_root=ROOT)

    assert contract.acceptance_policy["exact_frequency_validation_required"] is True
    assert all(
        case["link_gdv"]["exact_frequency_validation"][
            "totally_symmetric_imaginary_frequency_count"
        ]
        == 1
        for case in contract.cases
    )
    ts20 = contract.cases[19]
    assert ts20["link_gdv"]["exact_frequency_validation"] == {
        "performed": True,
        "final_point_group": "CS",
        "totally_symmetric_irrep": "A'",
        "imaginary_frequency_count": 2,
        "imaginary_frequencies_cm_1": [-889.8222, -34.2311],
        "imaginary_mode_irreps": ["A'", "A''"],
        "totally_symmetric_imaginary_frequency_count": 1,
        "symmetry_breaking_imaginary_frequency_count": 1,
        "full_space_hessian_index": 2,
        "classification": "symmetry_constrained_first_order_saddle",
    }
    assert ts20["link_gdv"]["optimization_steps"] == 9
    assert ts20["sonic_readallgic"]["optimization_steps"] == 9
    assert ts20["link_gdv"]["source"]["repository_commit"] == (
        "6b3a5fd2e887714ec708b40e0e26e1b322a22c24"
    )
    assert "symmetry_invariant" in ts20["link_gdv"]["source"]["artifact_path"]


def test_baker_ts_contract_rejects_a_tampered_total(tmp_path: Path) -> None:
    copied = tmp_path / "reference"
    shutil.copytree(CONTRACT.parent, copied)
    manifest = copied / "manifest.json"
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["summary"]["link_gdv"]["total_iterations"] += 1
    manifest.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(BakerTsRegressionContractError, match="link_gdv total"):
        load_baker_ts_regression_contract(manifest)


def test_baker_ts_contract_rejects_a_tampered_frequency_reference(tmp_path: Path) -> None:
    copied = tmp_path / "reference"
    shutil.copytree(CONTRACT.parent, copied)
    reference = copied / "exact_frequency_validation.json"
    payload = json.loads(reference.read_text(encoding="utf-8"))
    payload["cases"][0]["frequencies_cm-1"][0] += 1.0
    reference.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(BakerTsRegressionContractError, match="reference SHA-256"):
        load_baker_ts_regression_contract(copied / "manifest.json")
