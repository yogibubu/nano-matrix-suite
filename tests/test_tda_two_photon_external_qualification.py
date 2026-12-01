import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def test_external_two_photon_qualification_separates_parity_and_comparison() -> None:
    report = json.loads(
        (
            ROOT
            / "docs/science/data/fast-tda-two-photon-external-qualification-v1.json"
        ).read_text(encoding="utf-8")
    )
    assert report["schema"] == (
        "matrix.fast_tda.two_photon_external_qualification.v1"
    )
    assert report["keymaker"]["protocol_id"] == (
        "fast-tda-two-photon-qualification.v1"
    )
    assert report["maximum_tda_energy_residual_ev"] < 6.0e-5
    assert report["maximum_pure_tda_tensor_relative_residual"] < 3.0e-5
    assert report["external_oracle"]["sos_repeat_max_absolute_residual"] == 0.0
    assert report["external_oracle"]["response_repeat_max_absolute_residual"] == 0.0
    assert len(report["states"]) == 5
    overlap = np.asarray(report["state_character"]["overlap_matrix"])
    assert overlap.shape == (5, 5)
    assert np.min(np.diag(overlap)) > 0.96
    for item in report["states"]:
        assert item["std2_sos2pa"]["method"] == "sTD-DFT sum over states"
        assert item["std2_2pa"]["method"] == "sTD-DFT response"
        assert item["std2_tda_s2s_reconstruction"]["method"] == (
            "pure TDA sum over std2 -s2s moments"
        )
        tensor = np.asarray(item["fast_tda"]["tensor_au"], dtype=float)
        trace = float(np.trace(tensor))
        parallel = (trace**2 + 2.0 * float(np.sum(tensor * tensor))) / 15.0
        assert np.isclose(
            parallel,
            item["fast_tda"]["invariants_au"]["parallel"],
            rtol=2.0e-13,
        )
        assert item["fast_tda"]["response_residual"] < 1.0e-9
        assert abs(item["comparisons"]["tda_energy_residual_ev"]) < 6.0e-5
        assert item["comparisons"]["pure_tda_tensor_relative_residual"] < 3.0e-5
        assert abs(
            item["comparisons"]["fast_tda_to_pure_tda_parallel_ratio"] - 1.0
        ) < 5.0e-5
        assert item["fast_tda_truncated_sos"]["intermediate_states"] == 65
        assert item["comparisons"][
            "truncated_sos_to_full_response_tensor_residual"
        ] > 0.01
    # The normalization defect would make these strengths approximately four
    # times too large.  States 1 and 3 are clean anchors across TDA and RPA.
    assert abs(report["states"][0]["comparisons"]["fast_tda_to_sos_parallel_ratio"] - 1.0) < 0.02
    assert abs(report["states"][2]["comparisons"]["fast_tda_to_sos_parallel_ratio"] - 1.0) < 0.06
    assert overlap[0, 1] > 0.20
    assert overlap[1, 0] > 0.15


def test_std2_two_photon_oracle_is_frozen_to_one_thread() -> None:
    report = json.loads(
        (
            ROOT
            / "docs/science/data/fast-tda-two-photon-external-qualification-v1.json"
        ).read_text(encoding="utf-8")
    )
    oracle = report["external_oracle"]
    assert oracle["thread_policy"] == "OMP/BLAS/Accelerate fixed to one thread"
    assert {item["threads"] for item in oracle["thread_sensitivity"]} == {2, 4}
    assert all(
        item["sos_parallel_max_absolute_change_au"] > 1.0
        and item["response_parallel_max_absolute_change_au"] > 1.0
        for item in oracle["thread_sensitivity"]
    )
