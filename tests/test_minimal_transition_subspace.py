"""The compact CAS is fixed by transitions and is invariant to parent rotations."""
import numpy as np
import pytest
from matrix_apoc.multiconfigurational_embedding import minimal_transition_subspace


def test_joint_lone_pair_pi_departures_and_arrival_are_rotation_covariant():
    density=np.diag([2.,1.99,1.98,.02,.01])
    t=np.zeros((2,5,5));t[0,3,0]=1.;t[1,3,1]=.9;t[1,4,2]=.2
    kw=dict(parent_electrons=6,occupied_count=2,virtual_count=1,lone_pair_transition_index=0)
    a,audit=minimal_transition_subspace(density,t,**kw)
    np.testing.assert_allclose(a@a.T,np.diag([1,1,0,1,0]),atol=1e-12)
    q,_=np.linalg.qr(np.random.default_rng(42).normal(size=(5,5)))
    b,_=minimal_transition_subspace(q.T@density@q,np.asarray([q.T@x@q for x in t]),**kw)
    np.testing.assert_allclose(q@b@b.T@q.T,a@a.T,atol=1e-12)
    assert not audit['target_energies_used']
    with pytest.raises(ValueError,match='rank'):
        minimal_transition_subspace(density,t[:1],parent_electrons=6,occupied_count=2,virtual_count=1)
