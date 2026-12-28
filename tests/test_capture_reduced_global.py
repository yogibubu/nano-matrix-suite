import numpy as np
from matrix_architect.partitioned_residual import ResidualJets
from matrix_kinetics.capture_global_radial import GlobalKernelFactor
from matrix_kinetics.capture_reduced_global import ReducedGlobalBasis,regularize_quadratic_matrix


def test_repeated_observations_reduce_terms_without_removing_data():
    z=np.array([[0.],[0.],[1.],[1.],[2.],[2.]])
    jets=ResidualJets(z,np.ones((6,1,1)),np.ones((6,1)),np.zeros((6,1,1)))
    factor=GlobalKernelFactor(jets,lengths=[1.],permutations=((0,),),ridge=1e-8)
    rng=np.random.default_rng(42);a=rng.normal(size=(6,2,4))
    reduced=ReducedGlobalBasis.from_factor(factor,a)
    assert reduced.report['retained_kernel_terms']==6
    assert reduced.report['removed_kernel_terms']==6
    assert reduced.data_matrix.shape[0]==12 and reduced.report['observations_removed']==0
    assert reduced.report['data_kernel_orthogonality_error']<1e-10
    x=rng.normal(size=reduced.data_matrix.shape[1]);x[:4]=abs(x[:4]);p,c=reduced.coefficients(x)
    actual=(a@p).ravel()+factor.kernel@c
    predicted=reduced.data_matrix@x+(a@reduced.physical_floor).ravel()*1e4
    np.testing.assert_allclose(predicted,actual*1e4,rtol=1e-11,atol=1e-10)
    desired=1e-8*(x[:4]@x[:4])+factor.ridge*factor.scale*(c@factor.kernel@c)
    np.testing.assert_allclose(x@reduced.regularizer@x,desired,rtol=1e-10)


def test_quadratic_regularization_limits_condition_and_retains_cross_terms():
    h=np.array([[1.,.2],[.2,.04]])
    out,r=regularize_quadratic_matrix(h)
    np.testing.assert_array_equal(out-np.diag(np.diag(out)),h-np.diag(np.diag(h)))
    assert r['diagonal_shift']>0
    assert np.linalg.cond(out)<=r['target_condition']*1.00001
    assert r['selected_from_target_errors'] is False
