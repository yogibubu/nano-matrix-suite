from __future__ import annotations

import hashlib
import json
from pathlib import Path

from matrix_oracle import (
    ORACLE_ROBUSTNESS_DATASET_SCHEMA,
    ORACLE_ROBUSTNESS_MANUSCRIPT_CLAIM,
    default_robustness_corpus,
    generate_robustness_dataset,
)


def _without_runtime(value):
    if isinstance(value, dict):
        return {
            key: _without_runtime(item)
            for key, item in value.items()
            if key not in {"ordinary_runtime_seconds", "ensemble_runtime_seconds"}
        }
    if isinstance(value, list):
        return [_without_runtime(item) for item in value]
    return value


def test_dataset_generator_is_versioned_and_semantically_fingerprinted() -> None:
    document = generate_robustness_dataset(
        amplitudes_angstrom=(1.0e-5,), perturbation_count=2
    )
    assert document["schema"] == ORACLE_ROBUSTNESS_DATASET_SCHEMA
    assert document["manuscript_claim"] == ORACLE_ROBUSTNESS_MANUSCRIPT_CLAIM
    assert len(document["rows"]) == len(default_robustness_corpus())
    assert all(item["noise_category"] == "NUMERICAL_GEOMETRIC" for item in document["rows"])
    assert all(item["temperature_kelvin"] == "" for item in document["rows"])
    unsigned = {
        key: value
        for key, value in document.items()
        if key != "semantic_sha256_excluding_runtime"
    }
    observed = hashlib.sha256(
        json.dumps(_without_runtime(unsigned), sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()
    assert observed == document["semantic_sha256_excluding_runtime"]


def test_committed_dataset_has_matching_json_and_csv_rows() -> None:
    root = (
        Path(__file__).resolve().parents[1]
        / "packages"
        / "matrix-oracle"
        / "src"
        / "matrix_oracle"
        / "data"
        / "robustness"
    )
    document = json.loads((root / "perception_robustness_v1.json").read_text())
    csv_rows = (root / "perception_robustness_v1.csv").read_text().splitlines()
    assert document["schema"] == ORACLE_ROBUSTNESS_DATASET_SCHEMA
    assert len(csv_rows) == len(document["rows"]) + 1
    assert not any(item["temperature_kelvin"] for item in document["rows"])
    assert {item["polarity"] for item in document["rows"]} == {"POSITIVE", "NEGATIVE"}
