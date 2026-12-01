from types import SimpleNamespace
import numpy as np
from matrix_pyscf.lagrange_response import refine_lagrange_solution


def test_compatible_redundant_response_has_small_original_residual():
    matrix=np.diag([2.,0.,-3.]);rhs=np.array([1.,0.,2.])
    response=SimpleNamespace(conv_rtol=1e-9,conv_atol=1e-9)
    result=refine_lagrange_solution(response,(False,np.zeros(3),rhs,lambda v:matrix@v,np.diag(matrix)))
    assert result[0]
    np.testing.assert_allclose(matrix@result[1],-rhs,atol=1e-9)
    assert response.response_recovery['electronic_state_changed'] is False


def test_incompatible_null_space_is_not_certified_as_a_gradient():
    matrix=np.diag([2.,0.,3.]);rhs=np.array([1.,1.,2.])
    response=SimpleNamespace(conv_rtol=1e-9,conv_atol=1e-9)
    result=refine_lagrange_solution(response,(False,np.zeros(3),rhs,lambda v:matrix@v,np.diag(matrix)))
    assert not result[0]
    assert response.response_recovery['residual_norm'] > .5


def test_minres_success_flag_requires_original_residual_refinement(monkeypatch):
    calls=[]
    def stopped(operator,rhs,**kwargs):
        calls.append(kwargs['rtol'])
        return (rhs+np.full_like(rhs,1e-7) if len(calls)==1 else rhs),0
    monkeypatch.setattr('scipy.sparse.linalg.minres',stopped)
    rhs=np.array([1.,2.]);response=SimpleNamespace(conv_rtol=1e-9,conv_atol=1e-12)
    result=refine_lagrange_solution(response,(False,np.zeros(2),rhs,lambda v:v,np.ones(2)))
    assert result[0] and len(calls)==2 and calls[1]<calls[0]
    assert response.response_recovery['attempts'][0]['residual_norm']>1e-8
    np.testing.assert_array_equal(result[1],-rhs)


def test_native_success_flag_cannot_bypass_original_residual():
    rhs=np.array([1.,2.]);response=SimpleNamespace(conv_rtol=1e-9,conv_atol=1e-12)
    result=refine_lagrange_solution(response,(True,np.zeros(2),rhs,lambda v:v,np.ones(2)))
    assert result[0] and response.response_recovery['solver'].startswith('MINRES')
    np.testing.assert_allclose(result[1],-rhs,atol=1e-12)
