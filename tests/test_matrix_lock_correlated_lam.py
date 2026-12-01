import numpy as np
import pytest
from matrix_numerics.least_squares import svd_covariance, CovarianceWhitening


def test_svd_covariance_preserves_weak_columns_and_parameter_units():
    j = np.array([[1.0, 1.0], [2.0, 2.0001], [0.0, 0.0001]])
    c, rank, _ = svd_covariance(j)
    units = np.array([1.0e-12, 1.0e10])
    scaled, r2, _ = svd_covariance(j * units)
    assert rank == r2 == 2
    np.testing.assert_allclose(c, units[:, None] * scaled * units[None, :], rtol=1.0e-8)
    inverse = np.linalg.lstsq(j, np.eye(len(j)), rcond=1.0e-12)[0]
    np.testing.assert_allclose(c, inverse @ inverse.T, rtol=1.0e-8)


def test_correlated_whitening_agrees_with_inverse_covariance():
    c = np.array([[4.0, 1.0], [1.0, 9.0]])
    r = np.array([0.2, -0.8])
    w = CovarianceWhitening(np.sqrt(np.diag(c)), c)
    z = w.apply(r)
    assert z @ z == pytest.approx(r @ np.linalg.solve(c, r))
    np.testing.assert_allclose(w.standardized_transform @ z, r / np.sqrt(np.diag(c)))
    with pytest.raises(ValueError):
        CovarianceWhitening([1.0, 1.0], [[1.0, 2.0], [2.0, 1.0]])


@pytest.mark.parametrize("method", ["analytic", "hybrid"])
def test_lam_fit_whitens_data_predicates_and_linearization(tmp_path, method):
    import runpy
    from pathlib import Path
    from matrix_rovib import fit_lam_assigned_spectrum

    fixture = runpy.run_path(str(Path(__file__).with_name("test_matrix_lock_fit_convergence.py")))[
        "_fit_problem"
    ]
    surface, request = fixture()
    request["options"].update(
        jacobian_scheme=method, method="trust_region", linearization_path=str(tmp_path / "lin.npz")
    )
    request["covariance_MHz2"] = [[0.0001, 0.00003], [0.00003, 0.0001]]
    request["predicates"] = [
        dict(path="R.offset.0.0", value=0.0, sigma=10.0),
        dict(path="R.offset.0.0", value=0.01, sigma=20.0),
    ]
    request["predicate_covariance"] = [[100.0, 50.0], [50.0, 400.0]]
    result = fit_lam_assigned_spectrum(surface, request).to_dict()
    assert result["success"]
    residual = np.array([r["calculated_minus_observed_MHz"] for r in result["comparisons"]])
    assert result["metrics"]["data_chi_square"] == pytest.approx(
        residual @ np.linalg.solve(request["covariance_MHz2"], residual)
    )
    with np.load(result["linearization"]["path"]) as data:
        assert "data_correction_transform" in data
        assert data["residual"] @ data["residual"] == pytest.approx(result["metrics"]["chi_square"])
