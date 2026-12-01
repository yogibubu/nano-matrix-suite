import numpy as np
from matrix_rovib.prediction_budget import prediction_uncertainty_budget


def test_budget_separates_covariance_numerical_envelopes_and_model_discrepancy():
    predicted = np.array([10.0, 20.0])
    j = np.array([[1.0, 2.0], [2.0, 1.0]])
    covariance = np.array([[0.04, 0.01], [0.01, 0.09]])
    residuals = np.array([-0.5, 0.5, -0.4, 0.4, -0.6, 0.6])
    result = prediction_uncertainty_budget(
        predicted,
        j,
        covariance,
        numerical_checks=dict(lam=[0.01, -0.02], grid=[-0.03, 0.04]),
        validation_residuals=residuals,
        validation_residual_covariance=np.eye(6) * 0.0001,
    )
    np.testing.assert_allclose(
        result["parameter_standard_uncertainty_MHz"], np.sqrt(np.diag(j @ covariance @ j.T))
    )
    np.testing.assert_allclose(result["numerical_error_bound_MHz"], [0.04, 0.06])
    assert result["model_discrepancy"]["standard_uncertainty_MHz"] > 0.4
    assert result["complete"]


def test_training_covariance_alone_cannot_certify_predictive_accuracy():
    result = prediction_uncertainty_budget([10.0], [[1.0]], [[0.01]])
    assert not result["complete"]
    assert result["conditional_95_percent_intervals_MHz"] is None
    assert result["model_discrepancy"]["status"] == "unavailable"


def test_null_direction_does_not_become_zero_prediction_uncertainty():
    result = prediction_uncertainty_budget(
        [10.0, 20.0], [[1.0, 0.0], [0.0, 1.0]], [[0.01, 0.0], [0.0, 0.0]], null_space=[[0.0], [1.0]]
    )
    assert result["parameter_standard_uncertainty_MHz"] == [0.1, None]
    assert result["identifiable_predictions"] == [True, False]


def test_known_correlated_validation_noise_is_not_counted_as_model_error():
    residuals = np.array([0.01, -0.01, 0.01, -0.01])
    known = np.eye(4) * 0.01
    result = prediction_uncertainty_budget(
        [1.0],
        [[1.0]],
        [[0.01]],
        validation_residuals=residuals,
        validation_residual_covariance=known,
    )
    assert result["model_discrepancy"]["variance_MHz2"] == 0.0


def test_native_fit_produces_budget_and_autofills_numerical_qualification():
    from pathlib import Path
    import runpy
    from copy import deepcopy
    from matrix_rovib import fit_lam_assigned_spectrum

    surface, request = runpy.run_path(
        str(Path(__file__).with_name("test_matrix_lock_fit_convergence.py"))
    )["_fit_problem"]()
    for k in range(4):
        o = deepcopy(request["observations"][k % 2])
        o.update(label=f"validation{k}", role="validation")
        o["frequency_MHz"] += 0.02 if k % 2 else -0.02
        request["observations"].append(o)
    request["uncertainty_budget"] = {}
    request["options"]["basis_convergence"] = dict(axes=["lam_states", "grid"], maximum_rounds=3)
    result = fit_lam_assigned_spectrum(surface, request).to_dict()
    assert result["success"]
    budget = result["uncertainty_budget"]
    assert budget["complete"]
    assert len(budget["conditional_95_percent_intervals_MHz"]) == 6
    assert budget["model_discrepancy"]["validation_count"] == 4


def test_joint_fit_budget_accounts_for_correlated_training_validation_noise():
    from pathlib import Path
    import runpy
    from copy import deepcopy
    from matrix_rovib import fit_global_lam_spectra

    systems, request = runpy.run_path(
        str(Path(__file__).with_name("test_matrix_lock_joint_parallel.py"))
    )["problem"]()
    for dataset in request["datasets"]:
        for k in range(2):
            o = deepcopy(dataset["request"]["observations"][k])
            o["role"] = "validation"
            o["frequency_MHz"] += 0.02
            dataset["request"]["observations"].append(o)
    c = np.eye(8) * 0.0001
    c[0, 2] = c[2, 0] = 0.00003
    request["covariance_MHz2"] = c.tolist()
    request["uncertainty_budget"] = dict(numerical_checks=dict(grid=[0.0] * 8))
    result = fit_global_lam_spectra(systems, request)
    assert result["success"]
    assert result["uncertainty_budget"]["complete"]
