import numpy as np
from matrix_qm.surface_fit import ArchitectLinearFitProblem,fit_architect_linear_surface,fit_architect_linear_response_columns

def test_many_response_targets_match_scalar_rank_deficient_solver():
 rng=np.random.default_rng(42);a=rng.normal(size=(17,5));a[:,4]=a[:,1]+a[:,2];a[:,0]*=1e5;b=rng.normal(size=(17,8))
 batch=fit_architect_linear_response_columns(a,b,rcond=1e-8)
 for i in range(b.shape[1]):
  scalar=fit_architect_linear_surface(ArchitectLinearFitProblem(tuple(map(str,range(5))),a,b[:,i],rcond=1e-8))
  np.testing.assert_allclose(batch[:,i],scalar.coefficients,rtol=1e-10,atol=1e-10)

def test_zero_column_batch_preserves_response_shape():
 result=fit_architect_linear_response_columns(np.zeros((3,0)),np.zeros((3,2)))
 assert result.shape==(0,2)
