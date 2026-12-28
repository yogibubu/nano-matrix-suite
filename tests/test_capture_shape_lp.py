"""The signed LP must preserve actual E/G bounds and derivative inequalities."""
from pathlib import Path
import numpy as np
from scipy.optimize import linprog


def test_shape_lp_signed_coefficients_and_nonzero_negative_baseline_error(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'benchmarks/vrc_tst'))
    from solve_capture_shape_refit import assemble
    problem = dict(training_matrix=np.array([[1., 0.], [0., 1.]]),
        shape_matrix=np.array([[1., -1.]]), column_scale=np.array([2., 3.]),
        # Current errors are -8e-5 and +8e-5. A useful correction has +,- signs.
        training_lower=np.array([-2e-5, -1.8e-4]),
        training_upper=np.array([1.8e-4, 2e-5]), shape_rhs=np.array([2e-4]))
    A, b = assemble(problem)
    result = linprog(np.ones(4), A_ub=A, b_ub=b, bounds=(0., None), method='highs-ds')
    assert result.success
    c = (result.x[:2]-result.x[2:])/problem['column_scale']
    assert c[0] > 0 and c[1] < 0
    actual = np.array([-8e-5, 8e-5])+problem['training_matrix']@c
    assert abs(actual).max() <= 1e-4
    assert (problem['shape_matrix']@c >= problem['shape_rhs']-1e-15).all()
    # Constraint residuals agree after the declared split/row/column changes.
    direct = np.r_[problem['training_upper']-c,
        c-problem['training_lower'], problem['shape_matrix']@c-problem['shape_rhs']]
    np.testing.assert_allclose((b-A@result.x)*1e-4, direct, atol=1e-18)
