import numpy as np
from matrix_architect.native_variable_quartic import NativeVariableQuartic


def test_reference_constraints_and_off_reference_derivative_consistency():
    rng=np.random.default_rng(42);n=3
    import math
    from itertools import permutations
    tensors=[]
    for k in (2,3,4):
        raw=rng.normal(size=(n,)*k)
        tensors.append(sum(raw.transpose(p) for p in permutations(range(k)))/math.factorial(k))
    model=NativeVariableQuartic([1.,1.2,0.],*tensors,radial_indices=[0,1])
    for actual,target in zip(model.derivatives(model.reference),tensors):
        np.testing.assert_allclose(actual,target,atol=1e-12)
    point=np.array([1.08,1.13,.07]);h,c,q=model.derivatives(point);step=1e-5
    for i in range(n):
        e=np.eye(n)[i]*step
        hp,cp,_=model.derivatives(point+e);hm,cm,_=model.derivatives(point-e)
        np.testing.assert_allclose((hp-hm)/(2*step),c[:,:,i],atol=1e-7,rtol=2e-7)
        np.testing.assert_allclose((cp-cm)/(2*step),q[:,:,:,i],atol=1e-6,rtol=2e-7)
