from dataclasses import replace

import numpy as np
import pytest

from matrix_trinity.gvpt2_rates import GVPT2RateReference
from matrix_trinity.gvpt2_rate_model import _channel
from matrix_trinity.gvpt2_hybrid_rates import PolynomialQuantumEnergyModel, HybridQuantumRateModel, with_exact_energy_window
from matrix_trinity.gvpt2_conditional_rates import ConditionalQuantumRateModel
from matrix_trinity.cascade_reference import exact_cascade_frontier, refine_exact_cascade_reference


@pytest.fixture
def branching_model():
    reference = GVPT2RateReference(np.arange(4)[:, None], [0., 1000., 2000., 3000.],
        [[1, 0], [2, 0], [3, 2], [3, 1]], [2., 1., 3., 1.], np.ones(4, bool), 'toy')
    low = GVPT2RateReference(np.arange(2)[:, None], [0., 1000.], [[1, 0]], [2.], [True], 'toy')
    channels = tuple(_channel(np.array([delta]), np.array([0]), 'scalar', 'scalar') for delta in (1, 2))
    base = PolynomialQuantumEnergyModel('toy', np.array([3.]), (), (('scalar', 'reference'),),
        np.zeros(1), np.array([0., 3000., 0.]), np.ones((2, 2)), np.ones(2), channels, 1,
        np.array([3]), 3, {}, {'polynomial_selection': {}},
        np.array([[1]]), np.zeros((1, 1)), low, 1)
    head = dict(centers=[[0., 0.], [1., 1.]], alpha=[0., 0.], trend=[0.],
                trend_columns=[0], lengths=[1., 1.])
    model = HybridQuantumRateModel(ConditionalQuantumRateModel(base, {key: head for key in channels}, {}))
    model = with_exact_energy_window(model, reference, initial_energy_cm=3000., half_width_cm=0.)
    return model, reference


def test_first_hit_uses_only_acquired_rates(branching_model):
    model, reference = branching_model
    initial = [0., 0., 0., 1.]
    frontier = exact_cascade_frontier(model, reference, initial)
    np.testing.assert_allclose(frontier, [0., 0., .75, 0.])
    altered = replace(reference, rates_s_inverse=[2., 77., 3., 1.])
    np.testing.assert_array_equal(exact_cascade_frontier(model, altered, initial), frontier)


def test_refinement_acquires_intermediate_and_preserves_initial_model(branching_model):
    model, reference = branching_model
    refined, report = refine_exact_cascade_reference(model, reference, [0., 0., 0., 1.],
        maximum_unresolved_probability=0., maximum_added_sources=1)
    assert report['added_source_states'] == 1
    assert report['unresolved_first_hit_probability'] == 0.
    assert exact_cascade_frontier(model, reference, [0., 0., 0., 1.]).sum() == pytest.approx(.75)
    np.testing.assert_array_equal(exact_cascade_frontier(refined, reference, [0., 0., 0., 1.]), np.zeros(4))


def test_frontier_tolerance_stops_without_acquiring(branching_model):
    model, reference = branching_model
    _, report = refine_exact_cascade_reference(model, reference, [0., 0., 0., 1.],
                                               maximum_unresolved_probability=.8)
    assert report['added_source_states'] == 0
    assert report['unresolved_first_hit_probability'] == pytest.approx(.75)
