import numpy as np
from matrix_architect.partitioned_residual import ResidualJets
from matrix_kinetics.capture_global_radial import GlobalKernelFactor
from matrix_kinetics.capture_constrained_global import (
    bending_rows,WhitenedGlobalBasis,phase_one,smooth_with_tube,solve_linear_constraints)


def test_normalized_bending_penalizes_full_slope_changes():
    r=np.array([2.,2.3,3.,4.]);span=2.;gate=1e-4;u=(r-r[0])/span
    a=np.column_stack((np.ones(len(r)),u))
    b,f=bending_rows(r,a,2*gate*u/span,gate)
    np.testing.assert_array_equal(b[:,0],0.)
    np.testing.assert_allclose(f@f,4.,atol=1e-14)
    # Cancellation between a variable field and fixed component is included.
    coef=np.array([0.,-2*gate/span])
    np.testing.assert_allclose(b@coef+f,0.,atol=1e-14)


def test_accuracy_tube_and_shape_are_constraints_not_tradeoff():
    d=np.array([[1.],[2.]]);y=np.array([2.,4.]);s=np.array([[1.]])
    initial,r,_=phase_one(d,y,s,np.array([0.]),np.array([0.]),physical_count=1)
    assert r['numerically_converged'] and r['within_accuracy_tube']
    np.testing.assert_allclose(initial,[2.],atol=1e-8)
    x,r,_=smooth_with_tube(d,y,s,np.array([1.7]),initial,np.array([[100.]]),
        np.empty((0,1)),np.empty(0),physical_count=1)
    assert r['numerically_converged']
    np.testing.assert_allclose(x,[1.7],atol=1e-8)
    assert abs(d@x-y).max()<=1.+1e-8


def test_infeasible_tube_has_independent_dual_check():
    d=np.array([[1.],[1.]]);y=np.array([-2.,2.]);s=np.array([[1.]])
    _,r,_=phase_one(d,y,s,np.array([0.]),np.array([0.]),physical_count=1)
    assert r['numerically_converged']
    np.testing.assert_allclose(r['accuracy_slack'],2.,atol=1e-8)
    assert r['infeasible_to_numerical_certificate']


def test_small_constraint_coefficients_are_scaled_and_retained():
    x,r,_=solve_linear_constraints(np.array([[1e-12]]),np.array([2e-12]),np.array([0.]),
        bound_count=0,hessian=np.eye(1))
    assert r['numerically_converged'] and r['nonzero_below_1e9']==1 and r['coefficients_pruned']==0
    np.testing.assert_allclose(x,[2.],atol=1e-8)


def test_invertible_global_coordinates_preserve_energy_and_regularizer():
    rng=np.random.default_rng(42);n=6
    jets=ResidualJets(rng.normal(size=(n,2)),np.broadcast_to(np.eye(2),(n,2,2)),np.ones((n,1)),np.zeros((n,2,1)))
    factor=GlobalKernelFactor(jets,lengths=[.5,.7],permutations=((0,1),),ridge=1e-5)
    a=rng.normal(size=(n,3,4));basis=WhitenedGlobalBasis.from_factor(factor,a)
    x=rng.normal(size=4+3*n);x[:4]=abs(x[:4]);p,c=basis.coefficients(x)
    expected=(a@p).ravel()+factor.kernel@c
    predicted=basis.data_matrix@x+(a@basis.physical_floor).ravel()*1e4
    np.testing.assert_allclose(predicted,expected*1e4,rtol=1e-12,atol=1e-11)
    actual=x@basis.regularizer@x
    desired=1e-8*(x[:4]@x[:4])+factor.ridge*factor.scale*(c@factor.kernel@c)
    np.testing.assert_allclose(actual,desired,rtol=1e-10)
