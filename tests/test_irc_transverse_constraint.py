"""Coordinate-independent definition of the local IRC-transverse section."""
import numpy as np
import pytest
from scipy.linalg import null_space
from matrix_gf.tunneling_path import irc_transverse_constraint


def test_constraint_annihilates_metric_transverse_displacements():
    G=np.array([[2.,.3,0.],[.3,1.,.2],[0.,.2,1.5]])
    t=np.array([.5,.7,-.2]);c=irc_transverse_constraint(G,t)
    assert c@G@c==pytest.approx(1.)
    U=null_space(c[None,:])
    np.testing.assert_allclose(t@np.linalg.inv(G)@U,0.,atol=1e-14)


def test_full_linear_coordinate_change_preserves_the_section():
    G=np.array([[2.,.2],[.2,1.] ]);t=np.array([.3,.8])
    R=np.array([[1.,.4],[-.3,1.7]])
    c=irc_transverse_constraint(G,t)
    transformed=irc_transverse_constraint(R@G@R.T,R@t)
    np.testing.assert_allclose(transformed,np.linalg.solve(R.T,c),atol=1e-14)


def test_nonstationary_gradient_is_the_same_constraint():
    G=np.array([[1.2,.4],[.4,2.] ]);gradient=np.array([.8,-.3])
    c=irc_transverse_constraint(G,G@gradient)
    np.testing.assert_allclose(c,gradient/np.sqrt(gradient@G@gradient))


def test_ts_constraint_uses_the_unstable_Gf_mode():
    G=np.diag([.5,2.,1.]);H=np.diag([-2.,3.,4.])
    root=np.diag(np.sqrt(np.diag(G)));_,v=np.linalg.eigh(root@H@root)
    t=root@v[:,0];c=irc_transverse_constraint(G,t)
    np.testing.assert_allclose(c,np.linalg.solve(G,t))
    np.testing.assert_allclose(c@root@v[:,1:],0.,atol=1e-14)


def test_distance_difference_is_not_automatically_an_irc_constraint():
    G=np.diag([1.,2.,3.]);t=np.array([.1,.4,.9])
    c=irc_transverse_constraint(G,t)
    chemical=np.array([1.,-1.,0.])
    U=null_space(chemical[None,:])
    assert np.linalg.norm(c@U)>.1


@pytest.mark.parametrize('G,t',[(np.eye(2),[0.,0.]),
    (np.diag([-1.,1.]),[1.,0.]),(np.array([[1.,.2],[0.,1.]]),[1.,0.]),
    (np.eye(2),[float('nan'),1.]),(np.eye(2),[1.,0.,0.])])
def test_invalid_metric_or_tangent_rejected(G,t):
    with pytest.raises(ValueError):irc_transverse_constraint(G,t)
