import numpy as np
import pytest
from matrix_kinetics.channel_matching import plan_channel_matching


def plan(order=None):
    n=np.array([[0,0],[1,0],[0,1],[2,0]])
    a=np.array([100.,200.,300.,400.]);b=np.array([100.,80.,-10.,40.]);c=np.array([10.,10.,10.,10.])
    ids=np.arange(4) if order is None else np.array(order)
    return plan_channel_matching(n[ids],a[ids],b[ids],c[ids],reference_slope_cm=100.,path_available=np.ones(4,bool))


def test_failed_saddle_is_not_absent_channel():
    p=plan()
    assert p['routes'][2]=='sct_path_only'
    assert p['nonpositive_slope_mask'][2]
    assert not p['states_removed'] and not p['slopes_modified']
    assert not p['physical_absence_inferred']


def test_positive_local_slope_through_whole_window():
    p=plan()
    assert all(g['minimum_endpoint_slope_cm']>0 for g in p['groups'])
    keep=p['local_core_mask']
    assert np.all(p['inner_drop_fraction'][keep]>0)
    assert np.all(p['inner_drop_fraction'][keep]<p['outer_drop_fraction'][keep])
    assert np.all(p['outer_drop_fraction'][keep]<1)


def test_channel_order_does_not_change_physics():
    p=plan();order=np.array([3,1,0,2]);q=plan(order)
    assert np.array_equal(q['routes'],p['routes'][order])
    assert np.allclose(q['outer_drop_fraction'],p['outer_drop_fraction'][order],equal_nan=True)


def test_no_path_remains_unresolved_not_zero():
    p=plan_channel_matching(np.array([[0],[1]]),[0,10],[10,-1],[1,1],reference_slope_cm=10.,path_available=np.array([True,False]))
    assert p['routes'][1]=='unresolved_no_path'
    assert not p['physical_absence_inferred']


def test_uncontrolled_quadratic_window_rejected():
    with pytest.raises(ValueError):
        plan_channel_matching(np.array([[0]]),[0],[1],[1],reference_slope_cm=1.,path_available=np.ones(1,bool),maximum_quadratic_ratio=.5)
