import numpy as np
from matrix_kinetics.capture_bvls_projection import least_distance_bvls
from matrix_kinetics.capture_joint_preconditioning import prepare_smoothing_coordinates,finish_smoothing_coordinates


def test_projection_with_redundant_bounds_keeps_every_inequality():
    a=np.tile(np.eye(2),(30,1));b=np.tile([1.,2.],30)
    x,r,dual=least_distance_bvls(a,b)
    assert r['numerically_converged'] and r['inequalities']==60 and r['coefficients_pruned']==0
    np.testing.assert_allclose(x,[1.,2.],atol=1e-10)
    np.testing.assert_allclose(a.T@dual,x,atol=1e-10)


def test_projection_keeps_small_coefficients_and_recovers_dual_units():
    x,r,dual=least_distance_bvls(np.array([[1e-12]]),np.array([2e-12]))
    assert r['numerically_converged']
    np.testing.assert_allclose(x,[2.],atol=1e-10)
    np.testing.assert_allclose(dual,[2e12],rtol=1e-12)


def test_incompatible_halfspaces_do_not_produce_a_fake_primal():
    x,r,dual=least_distance_bvls(np.array([[1.],[-1.]]),np.array([1.,0.]))
    assert x is None and dual is None and not r['numerically_converged']
    assert r['farkas_direction_norm']<1e-8 and r['farkas_positive_bound']>0


def test_actual_regularized_qp_reuses_shared_coordinates_and_original_gates():
    d=np.array([[1.,.1],[2.,.3],[1.,.2]]);y=d@np.array([2.,-1.])
    q=prepare_smoothing_coordinates(d,y,np.array([[1.,0.]]),np.array([1.7]),np.zeros(2),
        np.diag([100.,1e-4]),np.empty((0,2)),np.empty(0),physical_count=1)
    z,report,dual=least_distance_bvls(q['matrix'],q['lower'])
    x,report,dual=finish_smoothing_coordinates(q,z,dual,report)
    assert report['numerically_converged'] and report['actual_normalized_error']<1.
    assert x[0]>=1.7-1e-8


def test_warm_started_native_bvls_preserves_the_same_problem():
    a=np.tile(np.eye(2),(4,1));b=np.tile([1.,2.],4)
    x,r,dual=least_distance_bvls(a,b)
    row_scale=abs(a).max(1);delta=1/(1+x@x)
    saved_weights=dual*row_scale*delta
    resumed,report,_=least_distance_bvls(a,b,nnls_start=saved_weights)
    assert report['numerically_converged'] and report['warm_started']
    np.testing.assert_allclose(resumed,x,atol=1e-10)


def test_new_gates_relax_only_constraints_and_preserve_objective():
    d=np.array([[1.],[2.]]);y=np.array([2.,4.]);shape=np.array([[1.]])
    args=(d,y,shape,np.array([1.7]),np.array([2.]),np.array([[100.]]),np.empty((0,1)),np.empty(0))
    old=prepare_smoothing_coordinates(*args,physical_count=1)
    new=prepare_smoothing_coordinates(*args,physical_count=1,accuracy_limit=1.5,shape_relaxation=5e-7)
    np.testing.assert_array_equal(old['h'],new['h']);np.testing.assert_array_equal(old['c'],new['c'])
    np.testing.assert_array_equal(old['actual'],new['actual'])
    np.testing.assert_allclose(new['rhs'][:4],old['rhs'][:4]-.5)
    np.testing.assert_allclose(new['rhs'][4],old['rhs'][4]-5e-7)
    np.testing.assert_array_equal(new['rhs'][5:],old['rhs'][5:])


def test_small_relative_cost_change_is_not_false_convergence():
    a=np.eye(3);b=np.array([3e-8,1e-7,1e-6])
    x,r,_=least_distance_bvls(a,b,nnls_start=np.zeros(3),maxiter=30)
    assert r['numerically_converged']
    assert len(r['native_calls'])>1
    assert r['iterations']<=30
    np.testing.assert_allclose(x,b,atol=1e-14)
