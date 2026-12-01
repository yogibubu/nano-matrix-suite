import numpy as np
import pytest
from matrix_gf.local_lam import acquire_conditional_internal_field
from matrix_chem import BOHR_TO_ANGSTROM

def geometry(q):
    x=np.array([[float(q[0]),0.,0.]])
    return x,np.array([[1.],[0.],[0.]]),np.zeros((3,1,1))

def jet(x):
    q=x[0,0];return .5*q*q,np.array([q,0.,0.]),np.diag([1.,0.,0.])

def metric():return np.array([[BOHR_TO_ANGSTROM**2]]),np.zeros((1,)*3),np.zeros((1,)*4),0.

def test_bound_metric_reuse_matches_recalculation():
    a=acquire_conditional_internal_field(jet,geometry,1,[1.])
    b=acquire_conditional_internal_field(jet,geometry,1,[1.],metric_jet=metric())
    for k in ('hessian','cubic','quartic','G','G1','G2','scalar'):np.testing.assert_allclose(a[k],b[k])

@pytest.mark.parametrize('change',['frame','shape','finite','scalar_shape'])
def test_invalid_cached_metric_rejected(change):
    g,g1,g2,scalar=metric()
    if change=='frame':g*=2
    if change=='shape':g1=np.zeros((2,)*3)
    if change=='finite':g2[:]=np.nan
    if change=='scalar_shape':scalar=[0.]
    with pytest.raises(ValueError):acquire_conditional_internal_field(jet,geometry,1,[1.],metric_jet=(g,g1,g2,scalar))

def test_curvilinear_coupled_metric_reuse():
    def curved(q):
        x,y=q
        a=np.array([[1+.1*y,.1*x],[.4*x,1.],[0.,0.]])
        b=np.zeros((3,2,2));b[0,0,1]=b[0,1,0]=.1;b[1,0,0]=.4
        return np.array([[x+.1*x*y,y+.2*x*x,0.]]),a,b
    def quadratic(x):
        a,b,_=x[0]
        return .5*a*a+b*b,np.array([a,2*b,0.]),np.diag([1.,2.,0.])
    reference=acquire_conditional_internal_field(quadratic,curved,2,[1.])
    cached=tuple(reference[k] for k in ('G','G1','G2','scalar'))
    replay=acquire_conditional_internal_field(quadratic,curved,2,[1.],metric_jet=cached)
    for k in ('hessian','cubic','quartic','G','G1','G2','scalar'):
        np.testing.assert_allclose(replay[k],reference[k],rtol=1e-12,atol=1e-12)
