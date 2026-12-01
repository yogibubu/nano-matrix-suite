from itertools import product
import numpy as np
import pytest
from scipy.special import roots_hermite
from matrix_trinity.native_tensor_projection import (plan_native_tensor_projection,
    project_native_tensor_correction)


def functions(maximum,count):
    x,w=roots_hermite(count);p=np.empty((maximum+1,count));p[0]=np.pi**(-.25)
    if maximum:p[1]=np.sqrt(2)*x*p[0]
    for n in range(2,len(p)):p[n]=np.sqrt(2/n)*x*p[n-1]-np.sqrt((n-1)/n)*p[n-2]
    return p*np.sqrt(w)

@pytest.mark.parametrize('ncore',[2,3])
def test_full_nonpolynomial_quadrature_and_subset_rows(ncore):
    core=np.array(list(product(range(3),repeat=ncore)),np.int64)
    fs=[functions(2,8) for _ in range(ncore+1)]
    plan=plan_native_tensor_projection(fs[:-1],len(core),reserved_bytes=0,maximum_workspace_bytes=10**9)
    assert plan is not None
    rng=np.random.default_rng(671);blocks=[];basis=[]
    for occupation in range(3):
        take=rng.permutation(len(core))[:len(core)-occupation*2]
        start=len(basis);basis.extend(np.column_stack([core[take],np.full(len(take),occupation)]))
        blocks.append((start,len(basis),occupation,take))
    basis=np.array(basis);shape=(8,)*(ncore+1)
    residual=rng.normal(size=shape)
    matrix=np.zeros((len(basis),len(basis)))
    project_native_tensor_correction(matrix,core,blocks,fs,residual,plan,row_batch_size=3)
    matrix=np.triu(matrix)+np.triu(matrix,1).T
    indices=np.array(list(product(range(8),repeat=ncore+1)))
    projection=np.ones((len(indices),len(basis)))
    for axis,f in enumerate(fs):projection*=f[basis[:,axis][None,:],indices[:,axis,None]]
    expected=projection.T@(residual.ravel()[:,None]*projection)
    np.testing.assert_allclose(matrix,expected,rtol=1e-12,atol=1e-12)


def test_memory_and_work_fallback():
    fs=[functions(8,16)]*3
    assert plan_native_tensor_projection(fs,1000,reserved_bytes=100,maximum_workspace_bytes=101) is None
    assert plan_native_tensor_projection(fs,1,reserved_bytes=0,maximum_workspace_bytes=10**9) is None
    assert plan_native_tensor_projection(fs[:1],1000,reserved_bytes=0,maximum_workspace_bytes=10**9) is None
