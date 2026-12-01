"""Keep ORACLE contract construction independent of fitting/audit utilities."""

from pathlib import Path


def test_oracle_contract_builder_has_no_training_or_robustness_dependency():
    root = Path(__file__).resolve().parents[1]
    source = (
        root / "packages/matrix-oracle/src/matrix_oracle/sonic_contract_builder.py"
    ).read_text(encoding="utf-8")
    for forbidden in ("hbond_training", "perception_robustness", "robustness_dataset", "lcb26_mapping"):
        assert forbidden not in source
