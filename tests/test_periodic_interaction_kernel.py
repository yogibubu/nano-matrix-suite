"""Exact section preservation for connected periodic interaction fields."""
import numpy as np
import pytest
from matrix_dvr.periodic_hermite_kernel import (
    periodic_hermite_covariance, PeriodicHermiteKernelField,
    fit_periodic_hermite_kernel,
)


@pytest.mark.parametrize('reflection',[False,True])
def test_interaction_covariance_positive_and_periodic(reflection):
    rng=np.random.default_rng(21)
    q=rng.uniform(-2.,2.,(15,2));orders=np.array([[0,0],[1,0],[0,1],[1,1],[2,0]]*3)
    def kernel(x,a,y,b):
        return periodic_hermite_covariance(x,a,y,b,[.8,1.1],
            reflection_even=reflection,pure_interaction=True)
    gram=kernel(q,orders,q,orders)
    np.testing.assert_allclose(gram,gram.T,atol=1e-12)
    assert np.linalg.eigvalsh((gram+gram.T)/2).min()>-1e-11
    np.testing.assert_allclose(kernel(q+2*np.pi,orders,q,orders),gram,atol=1e-11)
    section=np.column_stack([np.linspace(-3.,3.,9),np.zeros(9)])
    np.testing.assert_allclose(kernel(section,np.zeros_like(section,int),q,orders),0.,atol=1e-14)
    np.testing.assert_allclose(kernel(section,np.tile([1,0],(9,1)),q,orders),0.,atol=1e-14)


def test_interaction_mixed_derivatives():
    q=np.array([[.3,-.7]]);r=np.array([[-.8,.4]]);zero=np.zeros((1,2),int)
    def k(x,a,y,b):
        return periodic_hermite_covariance(x,a,y,b,[.8,1.1],
            reflection_even=False,pure_interaction=True)
    step=1e-5
    for axis in range(2):
        order=zero.copy();order[0,axis]=1;shift=np.zeros((1,2));shift[0,axis]=step
        np.testing.assert_allclose(k(q,order,r,zero),
            (k(q+shift,zero,r,zero)-k(q-shift,zero,r,zero))/(2*step),rtol=1e-7,atol=1e-9)
        np.testing.assert_allclose(k(q,zero,r,order),
            (k(q,zero,r+shift,zero)-k(q,zero,r-shift,zero))/(2*step),rtol=1e-7,atol=1e-9)


def test_interaction_fit_preserves_sections_and_reference_jet():
    q=np.array([[.3,.7],[.8,-.5],[-.6,.4],[1.1,.2]])
    orders=np.array([[0,0],[1,0],[0,1],[0,0]])
    constraint_orders=np.array([[0,0],[1,0],[0,1],[2,0],[1,1],[0,2]])
    field,audit=fit_periodic_hermite_kernel(q,orders,[.1,-.2,.15,.3],
        lengthscales=[.8,1.1],weights=np.ones(4),relative_noise=1e-12,
        constraint_points=np.zeros((6,2)),constraint_orders=constraint_orders,
        reflection_even=False,pure_interaction=True)
    assert audit['reference_constraints']==6
    assert audit['solved_reference_constraints']==1
    assert audit['pure_interaction'] is True
    for order in constraint_orders:
        np.testing.assert_allclose(field.evaluate([[0.,0.]],order),0.,atol=1e-11)
    angles=np.linspace(-np.pi,np.pi,13)
    for section in [np.column_stack([angles,np.zeros(13)]),np.column_stack([np.zeros(13),angles])]:
        np.testing.assert_allclose(field.evaluate(section),0.,atol=1e-13)
    restored=PeriodicHermiteKernelField.from_dict(field.to_dict())
    assert restored.pure_interaction is True
    assert field.to_dict()['schema']=='matrix.dvr.periodic_interaction_kernel.v1'
    np.testing.assert_allclose(restored.evaluate(q),field.evaluate(q),atol=1e-13)


def test_constraints_already_implied_by_the_interaction_need_no_solve():
    field,audit=fit_periodic_hermite_kernel([[.4,.7]],[[0,0]],[.3],
        lengthscales=[1.,1.],weights=[1.],constraint_points=[[0.,0.]],
        constraint_orders=[[0,0]],relative_noise=1e-12,
        reflection_even=False,pure_interaction=True)
    assert audit['solved_reference_constraints']==0
    np.testing.assert_allclose(field.evaluate([[.4,.7]]),[[.3]],atol=1e-9)
    np.testing.assert_allclose(field.evaluate([[.4,0.]]),0.,atol=1e-14)
