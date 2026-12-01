"""Covariance and serialization checks for optional periodic reflection."""
import numpy as np
from matrix_dvr.periodic_hermite_kernel import (
    periodic_hermite_covariance, PeriodicHermiteKernelField,
    fit_periodic_hermite_kernel,
)


def test_raw_periodic_derivatives_and_closure():
    x=np.array([[.23,-.47]]);y=np.array([[.71,.12]]);z=np.zeros((1,2),int);ell=np.array([.8,1.2]);step=1e-5
    cov=lambda a,b,ao,bo:periodic_hermite_covariance(a,ao,b,bo,ell,reflection_even=False)
    for axis in range(2):
        order=z.copy();order[0,axis]=1;shift=np.zeros((1,2));shift[0,axis]=step
        np.testing.assert_allclose(cov(x,y,order,z),(cov(x+shift,y,z,z)-cov(x-shift,y,z,z))/(2*step),rtol=1e-8,atol=1e-9)
        np.testing.assert_allclose(cov(x,y,z,order),(cov(x,y+shift,z,z)-cov(x,y-shift,z,z))/(2*step),rtol=1e-8,atol=1e-9)
        np.testing.assert_allclose(cov(x+shift*2*np.pi/step,y,order,z),cov(x,y,order,z),atol=1e-13)


def test_default_reflection_matches_raw_average():
    x=np.array([[.2,.4],[.6,-.3]]);y=np.array([[.9,.1]]);a=np.zeros_like(x,int);b=np.zeros_like(y,int);ell=[.7,.8]
    raw=lambda right:periodic_hermite_covariance(x,a,right,b,ell,reflection_even=False)
    np.testing.assert_allclose(periodic_hermite_covariance(x,a,y,b,ell),.5*(raw(y)+raw(-y)),atol=1e-14)


def test_unrestricted_field_roundtrip_and_exact_constraints():
    x=np.array([[.3],[.6],[1.0]]);orders=np.array([[0],[1],[0]])
    c=np.array([[0.],[0.]]);ca=np.array([[0],[1]])
    field,audit=fit_periodic_hermite_kernel(x,orders,[.2,-.1,.4],lengthscales=[.8],weights=np.ones(3),constraint_points=c,constraint_orders=ca,reflection_even=False,relative_noise=1e-10)
    restored=PeriodicHermiteKernelField.from_dict(field.to_dict())
    assert restored.reflection_even is False
    assert audit['global_reflection_even'] is False
    np.testing.assert_allclose(restored.evaluate(x),field.evaluate(x),atol=1e-14)
    np.testing.assert_allclose(field.evaluate([[0.]]),0.,atol=1e-12)
    np.testing.assert_allclose(field.evaluate([[0.]],[1]),0.,atol=1e-12)
    # Legacy records omit the flag and retain their original even policy.
    old=field.to_dict();old.pop('global_reflection_even')
    assert PeriodicHermiteKernelField.from_dict(old).reflection_even is True
