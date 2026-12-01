import numpy as np
from numpy.testing import assert_allclose
from matrix_architect.partitioned_residual import ResidualJets
from matrix_architect.capture_protocol import select_saved_capture_residual


def test_excluded_values_do_not_change_fit_or_selected_metric():
    x = np.linspace(-1., 1., 8)
    jets = ResidualJets(x[:, None], np.ones((8, 1, 1)),
                        np.ones((8, 1)), np.zeros((8, 1, 1)))
    target = np.c_[.001*np.sin(x), .001*np.cos(x)]
    options = dict(length_groups=[0], initial_candidates=[[.5, 1.e-5], [1., 1.e-5]],
                   log_bounds=np.log([[.2, 2.], [1.e-7, 1.e-3]]), maximum_iterations=12)
    a, ar, ap = select_saved_capture_residual(jets, target, np.zeros_like(target), [6, 7], **options)
    altered = target.copy();altered[6:] += 1000.
    b, br, bp = select_saved_capture_residual(jets, altered, np.zeros_like(target), [6, 7], **options)
    assert_allclose(ap, bp, rtol=0, atol=0)
    assert ar['parameters'] == br['parameters']
    assert ar['conditional_configuration_exclusion_objective'] == br['conditional_configuration_exclusion_objective']
    assert not br['sample_accuracy_pass'] and not br['physical_field_qualified']



def test_training_tolerances_constrain_regularization_without_using_excluded_values():
    x = np.linspace(-1., 1., 9)
    jets = ResidualJets(x[:, None], np.ones((9, 1, 1)),
                        np.ones((9, 1)), np.zeros((9, 1, 1)))
    target = np.c_[.01*np.sin(4*x), .04*np.cos(4*x)]
    options = dict(length_groups=[0], initial_candidates=[[.5, .5], [.5, 1e-6]],
                   log_bounds=np.log([[.1, 2.], [1e-7, 1.]]), maximum_iterations=24,
                   require_training_accuracy=True, optimize_starts=2)
    _, report, prediction = select_saved_capture_residual(jets, target, np.zeros_like(target), [7, 8], **options)
    assert report['training_inaccurate_candidates_rejected'] > 0
    assert report['training_accuracy_required']
    assert report['optimization_starts'] == 2
    assert np.max(abs(prediction[:7]-target[:7])) <= 1e-4
    modified = target.copy(); modified[7:] += 1e5
    _, other, actual = select_saved_capture_residual(jets, modified, np.zeros_like(target), [7, 8], **options)
    np.testing.assert_array_equal(prediction, actual)
    assert report['parameters'] == other['parameters']
