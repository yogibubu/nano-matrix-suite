import math
from itertools import permutations
import numpy as np
import pytest
from matrix_architect.native_coordinate_quartic import NativeCoordinateQuartic,stationary_composition


def symmetric(rng,n,k):
    raw=rng.normal(size=(n,)*k)
    return sum(raw.transpose(p) for p in permutations(range(k)))/math.factorial(k)


def test_general_native_coordinate_roundtrip_preserves_all_mixed_derivatives():
    rng=np.random.default_rng(122);n=3
    h,c,q=[symmetric(rng,n,k) for k in (2,3,4)]
    a=np.eye(n)+.1*rng.normal(size=(n,n))
    b=np.stack([symmetric(rng,n,2) for _ in range(n)])
    d=np.stack([symmetric(rng,n,3) for _ in range(n)])
    model=NativeCoordinateQuartic.from_stationary_jet(h,c,q,a,b,d)
    for got,expected in zip(stationary_composition(model.quadratic,model.cubic,model.quartic,a,b,d),(h,c,q)):
        np.testing.assert_allclose(got,expected,atol=2e-13)


def test_nonlinear_mixed_radial_angular_hessian_includes_gradient_curvature():
    rng=np.random.default_rng(5);n=2
    model=NativeCoordinateQuartic(*[symmetric(rng,n,k) for k in (2,3,4)])
    center=np.array([.03,-.04]);k=np.array([[.3,.12],[.12,-.2]])
    def point(x):
        # A coupled chart: inverse distance, cosine, plus mixed variables.
        y=np.array([1-1/(1+x[0])+.1*x[1]**2,np.cos(1.)-np.cos(1+x[1])+.2*x[0]*x[1]])
        a=np.array([[1/(1+x[0])**2,.2*x[1]],[.2*x[1],np.sin(1+x[1])+.2*x[0]]])
        b=np.array([[[-2/(1+x[0])**3,0],[0,.2]],[[0,.2],[.2,np.cos(1+x[1])]]])
        return model.compose_two_jet(y,a,b,correction=k,correction_center=center)
    x=np.array([.1,-.13]);e,g,h=point(x);step=1e-5
    numerical_g=[];numerical_h=[]
    for i in range(n):
        d=np.eye(n)[i]*step;ep,gp,_=point(x+d);em,gm,_=point(x-d)
        numerical_g.append((ep-em)/(2*step));numerical_h.append((gp-gm)/(2*step))
    np.testing.assert_allclose(g,numerical_g,atol=2e-10)
    np.testing.assert_allclose(h,np.array(numerical_h).T,atol=3e-10)


def test_non_symmetric_reference_is_rejected():
    with pytest.raises(ValueError,match='symmetric'):
        NativeCoordinateQuartic.from_stationary_jet([[1,2],[0,1]],np.zeros((2,)*3),np.zeros((2,)*4),np.eye(2),np.zeros((2,)*3),np.zeros((2,)*4))


def test_generic_geometry_realization_matches_analytic_inverse_distance():
    class Kernel:
        def value(self,xyz):
            x=float(xyz.flat[0]);r=1+x
            return np.array([1-1/r]),np.array([[1/r**2]]),np.array([[[-2/r**3]]])
    def geometry(q):return q.reshape(1,1),np.ones((1,1)),np.zeros((1,1,1))
    tensors=[np.full((1,)*k,v) for k,v in [(2,1.5),(3,-.8),(4,.6)]]
    model=NativeCoordinateQuartic.from_geometry_realization(*tensors,Kernel(),geometry)
    exact=NativeCoordinateQuartic.from_stationary_jet(*tensors,np.ones((1,1)),np.full((1,)*3,-2.),np.full((1,)*4,6.))
    for name in ('quadratic','cubic','quartic'):
        np.testing.assert_allclose(getattr(model,name),getattr(exact,name),atol=6e-6)


def test_zero_quadratic_completion_needs_no_third_geometry_differences():
    calls=[]
    class Kernel:
        def value(self,xyz):
            r=1+float(xyz.flat[0])
            return np.array([1-1/r]),np.array([[1/r**2]]),np.array([[[-2/r**3]]])
    def geometry(q):
        calls.append(q.copy());return q.reshape(1,1),np.ones((1,1)),np.zeros((1,1,1))
    tensors=[np.full((1,)*k,v) for k,v in [(2,0.),(3,-.8),(4,.6)]]
    model=NativeCoordinateQuartic.from_geometry_realization(*tensors,Kernel(),geometry)
    exact=NativeCoordinateQuartic.from_stationary_jet(*tensors,np.ones((1,1)),np.full((1,)*3,-2.),np.zeros((1,)*4))
    assert len(calls)==1
    np.testing.assert_allclose(model.cubic,exact.cubic,atol=1e-15)
    np.testing.assert_allclose(model.quartic,exact.quartic,atol=1e-15)


def test_stationary_fourth_chain_matches_differentiated_coupled_chart():
    rng=np.random.default_rng(71);n=2
    model=NativeCoordinateQuartic(*[symmetric(rng,n,k) for k in (2,3,4)])
    def point(x):
        u,v=x
        y=np.array([u+.1*u*u+.3*u*v+.2*v**3,v+.2*u*u-.1*u*v*v])
        a=np.array([[1+.2*u+.3*v,.3*u+.6*v*v],[.4*u-.1*v*v,1-.2*u*v]])
        b=np.array([[[.2,.3],[.3,1.2*v]],[[.4,-.2*v],[-.2*v,-.2*u]]])
        return model.compose_two_jet(y,a,b)
    b=np.array([[[.2,.3],[.3,0.]],[[.4,0.],[0.,0.]]])
    d=np.zeros((2,)*4);d[0,1,1,1]=1.2
    d[1,0,1,1]=d[1,1,0,1]=d[1,1,1,0]=-.2
    h,c,q=stationary_composition(model.quadratic,model.cubic,model.quartic,np.eye(n),b,d)
    np.testing.assert_allclose(h,point(np.zeros(n))[2],atol=1e-15)
    step=1e-4
    for i in range(n):
        e=np.eye(n)[i]*step;hp=point(e)[2];hm=point(-e)[2]
        np.testing.assert_allclose((hp-hm)/(2*step),c[:,:,i],atol=2e-7)
        np.testing.assert_allclose((hp-2*h+hm)/step**2,q[:,:,i,i],atol=2e-7)
