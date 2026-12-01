import numpy as np
import pytest
from numpy.testing import assert_allclose

from matrix_architect.joint_capture_fit import fit_joint_common_local


@pytest.mark.parametrize("method", ["trf", "lbfgsb"])
def test_common_tail_and_local_response_fitted_together_without_excluded_labels(method):
    r = np.linspace(2., 7., 12)
    # A common attraction with an unknown strength, plus a positive native core.
    tail = np.c_[-1/r**4, 4/r**5]
    core = np.c_[np.exp(-r), -np.exp(-r)][:, :, None]
    target = .8*tail+core[:, :, 0]*1.7
    train = np.arange(10)
    def common(p, indices):
        return tail[indices]*p[0], tail[indices, :, None]
    def fit(values):
        return fit_joint_common_local(values, core, common,
            training_indices=train, initial_parameters=[.2], bounds=([.01], [2.]),
            regularization=1.e-14, row_weights=np.full_like(target, 1000.), method=method)
    result = fit(target)
    assert result.report['optimizer_converged']
    assert result.report['projected_jacobian_relative_error'] < 1.e-6
    assert_allclose(result.common_parameters, [.8], atol=1.e-8)
    assert_allclose(result.local_coefficients, [1.7], atol=1.e-8)
    corrupted = target.copy()
    corrupted[10:] += 1000
    other = fit(corrupted)
    assert_allclose(result.common_parameters, other.common_parameters, atol=1.e-12)
    assert_allclose(result.local_coefficients, other.local_coefficients, atol=1.e-12)
    assert_allclose(result.predictions, target, atol=1.e-10)


def test_parameter_regularizer_and_configuration_weights():
    x = np.array([1., 2., 3.])
    design = np.ones((3, 1, 1))
    def common(p, indices):
        return (p[0]*x[indices])[:, None], x[indices, None, None]
    def penalty(p):
        return np.array([p[0]-2.]), np.ones((1, 1))
    result = fit_joint_common_local((2*x+1)[:, None], design, common,
        training_indices=[0, 1, 2], initial_parameters=[.3], bounds=([0.], [4.]),
        parameter_regularizer=penalty, regularization=1.e-12)
    assert_allclose(result.common_parameters, [2.], atol=1.e-7)
    assert_allclose(result.local_coefficients, [1.], atol=1.e-7)


def test_jacobian_check_resolves_a_nearby_penalty_boundary():
    def common(p, indices):
        return np.full((len(indices), 1), p[0]), np.ones((len(indices), 1, 1))
    threshold = .1-1.e-9
    def penalty(p):
        return np.array([100*max(p[0]-threshold, 0)]), np.array([[100. if p[0] > threshold else 0.]])
    result = fit_joint_common_local([[.1]], np.zeros((1, 1, 1)), common,
        training_indices=[0], initial_parameters=[.1], bounds=([0.], [1.]),
        parameter_regularizer=penalty, maximum_evaluations=1)
    checks = result.report['parameter_jacobian_checks']
    assert checks[0]['relative_error'] > .01
    assert all(c['relative_error'] < 1.e-4 for c in checks[-2:])


def test_incorrect_provider_jacobian_is_rejected():
    def wrong(p, indices):
        return np.full((len(indices), 1), p[0]), np.full((len(indices), 1, 1), 2.)
    with pytest.raises(ValueError, match='Jacobian failed'):
        fit_joint_common_local([[1.]], np.zeros((1, 1, 1)), wrong,
            training_indices=[0], initial_parameters=[.2], bounds=([0.], [2.]))


def test_report_separates_data_error_from_coefficient_and_parameter_penalties():
    def common(p, indices):
        return np.zeros((len(indices), 1)), np.zeros((len(indices), 1, 1))
    def penalty(p):
        return np.array([p[0]-1.]), np.ones((1, 1))
    result = fit_joint_common_local([[2.], [2.]], np.ones((2, 1, 1)), common,
        training_indices=[0, 1], initial_parameters=[.5], bounds=([0.], [2.]),
        regularization=1., parameter_regularizer=penalty)
    report = result.report
    assert_allclose(report['data_objective'], 2.)
    assert_allclose(report['linear_regularization_objective'], 2.)
    assert_allclose(report['parameter_regularization_objective'], 0., atol=1.e-14)
    assert_allclose(report['objective'], sum(report[k] for k in
        ('data_objective', 'linear_regularization_objective', 'parameter_regularization_objective')))


@pytest.mark.parametrize('method', ['trf', 'lbfgsb'])
def test_parameter_dependent_native_design_and_final_prediction(method):
    r = np.linspace(1.5, 4., 9)
    tail = np.c_[-.3/r**6, 1.8/r**7]
    def basis(p, indices):
        rr = r[indices]
        e = np.exp(-p[0]*rr)
        a = np.c_[e, -p[0]*e][:, :, None]
        da = np.c_[-rr*e, (p[0]*rr-1)*e][:, :, None, None]
        return a, da
    def common(p, indices):
        return tail[indices], np.zeros((len(indices), 2, 1))
    target = tail+2.4*basis([1.8], np.arange(len(r)))[0][:, :, 0]
    result = fit_joint_common_local(target, basis([.9], np.arange(len(r)))[0], common,
        training_indices=np.arange(len(r)), initial_parameters=[.9], bounds=([.1], [5.]),
        regularization=1.e-14, design_provider=basis, method=method)
    assert_allclose(result.common_parameters, [1.8], atol=1.e-7)
    assert_allclose(result.local_coefficients, [2.4], atol=1.e-7)
    assert_allclose(result.predictions, target, atol=1.e-9)
