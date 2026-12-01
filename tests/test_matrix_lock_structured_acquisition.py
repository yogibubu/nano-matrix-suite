from pathlib import Path
import runpy
import numpy as np
import pytest
from matrix_rovib.structured_discrepancy import (
    structured_model_discrepancy,
    spectral_block_splits,
    cross_validate_lam_blocks,
)
from matrix_rovib.qc_acquisition import select_qc_candidates, periodic_pes_qc_candidates


def test_structured_error_calibrates_without_using_final_validation():
    x = np.linspace(0, 10, 20)[:, None]
    r = 0.3 * np.sin(x[:, 0] / 3)
    cal = np.arange(0, 20, 2)
    val = np.arange(1, 20, 2)
    report = structured_model_discrepancy(
        x,
        r,
        np.eye(20) * 0.0004,
        x,
        lengthscales=[3.0],
        calibration_indices=cal,
        validation_indices=val,
    )
    assert (
        report["final_validation"]["conditional_rms_MHz"]
        < report["final_validation"]["raw_rms_MHz"] / 3
    )
    changed = r.copy()
    changed[val] += 10.0
    other = structured_model_discrepancy(
        x,
        changed,
        np.eye(20) * 0.0004,
        x,
        lengthscales=[3.0],
        calibration_indices=cal,
        validation_indices=val,
    )
    assert other["variance_MHz2"] == pytest.approx(report["variance_MHz2"])
    assert not report["physical_predictions_corrected"]


def test_block_validation_is_disjoint_and_refits_native_solver():
    splits = spectral_block_splits(["a", "a", "b", "b"])
    assert splits[0]["training"] == [2, 3]
    systems, request = runpy.run_path(
        str(Path(__file__).with_name("test_matrix_lock_joint_parallel.py"))
    )["problem"]()
    result = cross_validate_lam_blocks(systems, request, ["a", "a", "b", "b"])
    assert result["all_converged"]
    assert max(r["rms_MHz"] for r in result["folds"]) < 1.0e-7


def test_qc_selection_targets_spectroscopic_information_and_respects_correlations():
    c = np.eye(2)
    g = np.array([[1.0, 0.0]])
    candidates = [
        dict(id="irrelevant", design=[[0.0, 1.0]], noise_covariance=[[0.01]]),
        dict(id="useful", design=[[1.0, 0.0]], noise_covariance=[[0.01]]),
        dict(id="repeat", design=[[1.0, 0.0]], noise_covariance=[[0.01]]),
    ]
    result = select_qc_candidates(c, g, candidates, batch_size=2)
    assert result["selected_ids"][0] == "repeat"
    assert "irrelevant" not in result["selected_ids"]
    assert result["weighted_variance_after"] < 0.01
    noise = np.eye(3) * 0.01
    noise[1, 2] = noise[2, 1] = 0.009
    correlated = select_qc_candidates(c, g, candidates, batch_size=2, noise_covariance=noise)
    assert correlated["weighted_variance_after"] > result["weighted_variance_after"]


def test_qc_energy_gradient_design_comes_from_native_fourier_fields():
    surface, request = runpy.run_path(
        str(Path(__file__).with_name("test_matrix_lock_fit_convergence.py"))
    )["_fit_problem"]()
    request["variables"] = [dict(path="potential.scale", initial=1.0, scale=0.2)]
    candidates = periodic_pes_qc_candidates(
        surface,
        request,
        [[0.5], [2 * np.pi + 0.5]],
        reference_coordinate=[0.0],
        energy_sigma_MHz=1.0,
        gradient_sigmas_MHz=[1.0],
    )
    assert len(candidates) == 1
    np.testing.assert_allclose(
        np.array(candidates[0]["design"])[:, 0],
        [20 * (1 - np.cos(0.5)), 20 * np.sin(0.5)],
        atol=1.0e-10,
    )


def test_native_fit_attaches_discrepancy_and_qc_information_without_changing_parameters():
    from copy import deepcopy
    from matrix_rovib import fit_global_lam_spectra

    systems, request = runpy.run_path(
        str(Path(__file__).with_name("test_matrix_lock_joint_parallel.py"))
    )["problem"]()
    local = request["datasets"][0]["request"]
    seed = deepcopy(local["observations"][0])
    for i in range(6):
        row = deepcopy(seed)
        row.update(role="validation", frequency_MHz=seed["frequency_MHz"] + 0.02 * np.sin(i / 3))
        local["observations"].append(row)
    n = sum(len(d["request"]["observations"]) for d in request["datasets"])
    request["structured_discrepancy"] = dict(
        features=np.arange(n)[:, None].tolist(),
        lengthscales=[3.0],
        calibration_indices=[2, 3, 4, 5],
        validation_indices=[6, 7],
    )
    request["qc_acquisition"] = dict(
        candidates=[dict(id="qc", design=[[1.0]], noise_covariance=[[1.0]])]
    )
    result = fit_global_lam_spectra(systems, request)
    assert result["success"]
    assert result["variables"][0]["value"] == pytest.approx(0.0, abs=1.0e-6)
    assert result["structured_discrepancy"]["final_validation"]["count"] == 2
    assert result["qc_acquisition"]["selected_ids"] == ["qc"]
    request["structured_discrepancy"]["calibration_indices"] = [0, 2, 3]
    with pytest.raises(ValueError, match="withheld"):
        fit_global_lam_spectra(systems, request)
