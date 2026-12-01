import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_two_photon_corpus_has_pure_tda_parity_and_model_separation() -> None:
    report = json.loads(
        (ROOT / "docs/science/data/fast-tda-two-photon-corpus-v1.json").read_text(
            encoding="utf-8"
        )
    )
    assert report["schema"] == "matrix.fast_tda.two_photon_corpus.v1"
    assert report["keymaker"]["protocol_id"] == "fast-tda-two-photon-corpus.v1"
    assert len(report["systems"]) == 5
    assert sum(item["roots"] for item in report["systems"]) == 15
    assert report["maximum_energy_residual_ev"] < 6.0e-5
    assert report["maximum_tensor_relative_residual"] < 6.0e-5
    assert all(
        item["maximum_truncated_to_full_tensor_residual"] > 0.0
        for item in report["systems"]
    )
    assert any(item["rpa_available"] for item in report["systems"])
    assert all(
        len(item["rpa_parallel_strength_ratios"]) == 3
        for item in report["systems"]
        if item["rpa_available"]
    )
