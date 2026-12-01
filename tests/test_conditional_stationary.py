"""Conditional scalar completion preserves the unconditioned quadratic jet."""
import numpy as np
import pytest
from matrix_architect.conditional_stationary import complete_conditional_fourjet
from matrix_architect.native_coordinate_quartic import NativeCoordinateQuartic,stationary_composition


class Kernel:
    def value(self,xyz):
        x,y=xyz.ravel();r=1+x
        u=np.array([1-1/r,y])
        j=np.diag([1/r**2,1.])
        h=np.zeros((2,2,2));h[0,0,0]=-2/r**3
        return u,j,h


def geometry(q):
    return np.array([[q[0],0.]]),np.array([[1.],[0.]]),np.zeros((2,1,1))


def test_completion_changes_only_measured_conditional_higher_jet():
    resident=NativeCoordinateQuartic(np.array([[2.,.3],[.3,4.]]),np.zeros((2,)*3),np.zeros((2,)*4))
    old_c=np.full((1,)*3,-12.);old_q=np.full((1,)*4,72.)
    target_c=old_c+.8;target_q=old_q-.6
    new=complete_conditional_fourjet(resident,Kernel(),geometry,[[1.,0.]],old_c,old_q,target_c,target_q)
    np.testing.assert_array_equal(new.quadratic,resident.quadratic)
    p=[[1.]];b=np.full((1,)*3,-2.);third=np.full((1,)*4,6.)
    got=stationary_composition(new.quadratic[:1,:1],new.cubic[:1,:1,:1],new.quartic[:1,:1,:1,:1],p,b,third)
    np.testing.assert_allclose(got[1],target_c,atol=1e-12)
    np.testing.assert_allclose(got[2],target_q,atol=1e-12)
    assert np.all(new.cubic[1]==0.) and np.all(new.quartic[1]==0.)
    e,g,h=new.potential_jet(np.zeros(2))
    assert e==0. and not np.any(g)
    np.testing.assert_array_equal(h,resident.quadratic)


def test_projection_dimension_rejected():
    zero=NativeCoordinateQuartic(np.eye(2),np.zeros((2,)*3),np.zeros((2,)*4))
    with pytest.raises(ValueError,match='projection'):
        complete_conditional_fourjet(zero,Kernel(),geometry,[[1.]],np.zeros((1,)*3),np.zeros((1,)*4),np.zeros((1,)*3),np.zeros((1,)*4))


def test_scalar_tensor_cannot_broadcast_to_a_measured_field():
    zero=NativeCoordinateQuartic(np.eye(2),np.zeros((2,)*3),np.zeros((2,)*4))
    with pytest.raises(ValueError,match='aligned conditional'):
        complete_conditional_fourjet(zero,Kernel(),geometry,[[1.,0.]],np.zeros((1,)*3),np.zeros((1,)*4),0.,np.zeros((1,)*4))
