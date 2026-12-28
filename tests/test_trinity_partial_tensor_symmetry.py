from itertools import permutations,product
import numpy as np
from matrix_trinity.partial_tensor_symmetry import complete_partial_tensor


def representations():
    theta=2*np.pi/3
    r=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    s=np.diag([1.,-1.]);g=np.asarray([np.eye(2),r,r@r,s,r@s,r@r@s])
    a=np.zeros((6,4,4));a[:,:2,:2]=g;a[:,2:,2:]=g
    return g,a


def acquire(tensor,rank):
    front=tensor.ndim-rank
    def observed(groups):
        if len(set(groups))==rank:return None
        mask=np.array([len(set(ix))<rank for ix in product(*groups)]).reshape(tuple(map(len,groups)))
        indices=groups
        if front:
            mask=np.broadcast_to(mask,(tensor.shape[0],)+mask.shape).copy();indices=(tuple(range(tensor.shape[0])),)+groups
        return tensor[np.ix_(*indices)],mask
    return observed


def test_quartic_missing_four_distinct_are_fixed_by_symmetry():
    _,a=representations();t=np.zeros((4,)*4)
    for key,v in [((0,0,2,2),4.),((1,1,3,3),4.),((0,1,2,3),2.)]:
        for p in set(permutations(key)):t[p]=v
    restored,report=complete_partial_tensor(a,((0,1),(2,3)),4,acquire(t,4))
    np.testing.assert_allclose(restored,t,atol=2e-13)
    assert report['observed_relative_residual']<1e-13
    assert report['completed_unobserved_norm']>0


def test_vector_cubic_completion_survives_independent_degenerate_rotations():
    g,a=representations();t=np.zeros((2,4,4,4))
    # mu=(A dot B) A: covariance includes mixed three-distinct derivatives.
    for axis,key,value in [(0,(0,0,2),2.),(0,(0,1,3),1.),(1,(0,1,2),1.),(1,(1,1,3),2.)]:
        for p in set(permutations(key)):t[(axis,)+p]=value
    q=np.zeros((4,4))
    for ix,angle in [(slice(0,2),.217),(slice(2,4),.731)]:
        q[ix,ix]=[[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]]
    a=np.einsum('ia,gab,jb->gij',q,a,q)
    rotated=np.einsum('aijk,li,mj,nk->almn',t,q,q,q)
    restored,report=complete_partial_tensor(a,((0,1),(2,3)),3,acquire(rotated,3),component_actions=g)
    np.testing.assert_allclose(restored,rotated,atol=2e-13)
    assert report['observed_relative_residual']<1e-13
