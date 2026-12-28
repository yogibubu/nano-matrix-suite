import json

import numpy as np
import pytest

from matrix_dvr.analytic_surface import run_analytic_surface_request
from matrix_numerics.regularized_fit import REGULARIZED_EXPANSION_ID, fit_regularized_expansion


def test_grouped_prediction_error_matches_independent_refits():
    x = np.linspace(-1, 1, 16)
    design = np.polynomial.chebyshev.chebvander(x, 6)
    y = 2 + x**2 + 0.1 * np.sin(20 * x)
    groups = np.repeat(np.arange(8), 2)
    penalty = np.arange(7)**2
    fit = fit_regularized_expansion(design, y, penalty, groups=groups)
    errors = []
    for group in np.unique(groups):
        held = groups == group
        system = design[~held].T @ design[~held] + len(x) * fit.strength * np.diag(penalty**2)
        coefficients = np.linalg.solve(system, design[~held].T @ y[~held])
        errors.extend(design[held] @ coefficients - y[held])
    assert fit.strength > 0
    assert fit.validation_rms == pytest.approx(np.sqrt(np.mean(np.square(errors))))


@pytest.mark.parametrize("family", ["fourier", "chebyshev"])
def test_regularized_request_validates_before_generating_dvr_nodes(tmp_path, family):
    x = np.linspace(-np.pi, np.pi, 33)
    y = (np.cos(x) if family == "fourier" else (x / np.pi)**2) + 0.02 * np.sin(21 * x)
    request = {
        "schema": "matrix.dvr.analytic_surface_request.v1",
        "training_coordinates": x.tolist(),
        "energies_cm": y.tolist(),
        "family": family,
        "degree": 6,
        "sample_budget": len(x),
        "validation_indices": [5, 11, 17, 23, 29],
        "max_validation_error_cm": 0.1,
        "grid_axes": [np.linspace(-np.pi, np.pi, 75).tolist()],
    }
    path = tmp_path / "request.json"
    path.write_text(json.dumps(request))
    result = json.loads(run_analytic_surface_request(path).read_text())
    assert result["fit_regularization"]["method"] == REGULARIZED_EXPANSION_ID
    assert result["fit_regularization"]["strength"] > 0
    assert result["QM_evaluations_for_generated_grid"] == 0
    with np.load(result["artifact"]) as grid:
        assert grid["potential_cm"].shape == (75,)
        analytical = (np.cos(grid["coordinates"][:, 0]) if family == "fourier"
                      else (grid["coordinates"][:, 0] / np.pi)**2)
        assert np.sqrt(np.mean((grid["potential_cm"] - analytical)**2)) < 0.004
        assert np.max(np.abs(grid["potential_cm"] - analytical)) < 0.006

    request.update(max_validation_error_cm=1e-6, output_directory="rejected")
    path.write_text(json.dumps(request))
    with pytest.raises(ValueError, match="held-out validation"):
        run_analytic_surface_request(path)
    assert not (tmp_path / "rejected").exists()
