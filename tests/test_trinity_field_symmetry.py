"""Finite-group tensor projection, including a nonabelian real E irrep."""
import numpy as np
import pytest

from matrix_trinity.field_symmetry import canonical_actions,invariant_tensor,invariant_eigh
from matrix_trinity.curvilinear_vpt2 import SonicVPT2Input,_modalize_sonic_field


def c3v_actions():
    reflection=np.diag([1.,-1.])
    actions=[]
    for k in range(3):
        angle=2*np.pi*k/3
        rotation=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
        actions.extend((rotation,rotation@reflection))
    return canonical_actions(actions)


def act(tensor,action):
    result=tensor
    for axis in range(tensor.ndim):
        result=np.moveaxis(np.tensordot(action,result,axes=(1,axis)),0,axis)
    return result


def test_nonabelian_reynolds_projector_is_invariant_and_idempotent():
    actions=c3v_actions()
    assert np.max(abs(actions[1]@actions[2]-actions[2]@actions[1]))>.1
    tensor=np.arange(8,dtype=float).reshape(2,2,2)
    projected=invariant_tensor(tensor,actions)
    assert np.linalg.norm(projected)>0
    for action in actions:
        np.testing.assert_allclose(act(projected,action),projected,atol=1e-13)
    np.testing.assert_allclose(invariant_tensor(projected,actions),projected,atol=1e-13)
    assert projected[0,0,1]==0.


def test_projection_is_covariant_in_a_rotated_nonabelian_basis():
    actions=c3v_actions()
    angle=.381;u=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    moved=canonical_actions([u@a@u.T for a in actions])
    tensor=np.arange(16,dtype=float).reshape((2,)*4)
    np.testing.assert_allclose(invariant_tensor(act(tensor,u),moved),
        act(invariant_tensor(tensor,actions),u),atol=1e-12)


def test_structural_zero_is_not_a_force_constant_threshold():
    actions=canonical_actions([np.eye(2),np.diag([-1.,1.])])
    tensor=np.ones((2,)*3)
    tensor[0,0,1]=1e-30
    projected=invariant_tensor(tensor,actions)
    assert projected[0,0,0]==0.
    assert projected[0,0,1]==1e-30


def test_signed_permutation_repair_and_block_diagonalization():
    noise=np.array([[1.,1e-9],[-1e-9,1.]])
    actions=canonical_actions([noise,noise@np.diag([-1.,1.])],tolerance=1e-7)
    assert np.array_equal(actions[0],np.eye(2))
    values,vectors=invariant_eigh(np.array([[1.,1e-8],[1e-8,2.]]),actions)
    np.testing.assert_array_equal(values,[1.,2.])
    np.testing.assert_array_equal(vectors,np.eye(2))


def test_modalization_enforces_selection_rules_without_dropping_allowed_terms():
    tensor=np.ones((2,)*3)*1e-30
    source=SonicVPT2Input(np.array([[1.,1e-8],[1e-8,2.]]),tensor,np.zeros((2,)*4),
        np.eye(2),np.zeros((2,)*3),np.zeros((2,)*4),0.,'complete',
        (np.eye(2),np.diag([-1.,1.])))
    _,modes,f3,_,_,_=_modalize_sonic_field(source)
    np.testing.assert_array_equal(modes,np.eye(2))
    assert f3[0,0,0]==0.
    assert f3[0,0,1]!=0.


@pytest.mark.parametrize('actions',[[np.diag([1.,2.])],[np.eye(2),np.diag([-1.,1.]),np.eye(2)]])
def test_invalid_representation_is_rejected(actions):
    with pytest.raises(ValueError):
        canonical_actions(actions)
