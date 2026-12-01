"""Scalar native response: independent geometry/derivative and fitting checks."""
import itertools
import numpy as np
import pytest
from matrix_architect.distance_angular_response import (
    DistanceAngularResponse,fit_distance_angular_response,
    fit_anchored_scalar_polynomial,squared_pair_distance_jet,
)


def fixture():
    x=np.array([[0.,0.,0.],[.2,1.,0.],[1.4,0.,0.],[1.8,-.8,0.]])
    pairs=[p for p in itertools.combinations(range(4),2) if p!=(1,3)]+[(1,3)]
    def rotated(angle):
        y=x.copy();y[3,1:]=np.array([np.cos(angle)*x[3,1],np.sin(angle)*x[3,1]])
        return y
    r,_,_=squared_pair_distance_jet(x,pairs)
    end,_,_=squared_pair_distance_jet(rotated(np.pi),pairs)
    scale=(end[-1]-r[-1])/2
    # Choose reference orientation with a positive active scale.
    # The distal atom starts on the same side of the axis as the spectator.
    if scale<0:
        x[3,1]*=-1
        r,_,_=squared_pair_distance_jet(x,pairs)
        end,_,_=squared_pair_distance_jet(rotated(np.pi),pairs)
        scale=(end[-1]-r[-1])/2
    A=np.array([[2.,-1.,3.,-.5,.4],[1.,-.2,.1,.3,-.1],[-.1,.2,.1,-.1,.2]])
    model=DistanceAngularResponse(tuple(pairs),r,scale,np.array([0.,20.,2.,-.2,.01]),A,np.diag([30.,40.,50.,60.,70.]))
    return x,rotated,model


def test_cartesian_force_and_hessian_chain_rule():
    x,rotate,model=fixture();y=rotate(.7);y[1]+=[.01,-.02,.03]
    v,g,H=model.cartesian_jet(y);step=1e-5;directions=np.eye(y.size).reshape(-1,*y.shape)
    fd=np.array([(model.cartesian_jet(y+step*e)[0]-model.cartesian_jet(y-step*e)[0])/(2*step) for e in directions])
    fdH=np.array([(model.cartesian_jet(y+step*e)[1]-model.cartesian_jet(y-step*e)[1])/(2*step) for e in directions]).T
    np.testing.assert_allclose(g,fd,atol=1e-6,rtol=1e-7)
    np.testing.assert_allclose(H,fdH,atol=1e-5,rtol=1e-7)
    # At a nonstationary point the force-contracted descriptor Hessian matters.
    z,J,D=model.descriptor_jet(y);_,df,dh=model.descriptor_potential_jet(z)
    assert np.linalg.norm(H-J.T@dh@J)>1.


def test_finite_training_recovers_scalar_field_without_validation():
    x,rotate,source=fixture();train=np.array([rotate(np.pi/3),rotate(np.pi)])
    jets=[source.cartesian_jet(y) for y in train];_,g,H=source.cartesian_jet(x)
    model,audit=fit_distance_angular_response(x,g,H,pairs=source.pairs,active_scale=source.active_scale,
        reference_angular_first=20.,training_coordinates=train,training_relative_energies=[j[0] for j in jets],
        training_gradients=np.array([j[1] for j in jets]))
    np.testing.assert_allclose(model.angular_coefficients,source.angular_coefficients,atol=1e-10)
    np.testing.assert_allclose(model.force_coefficients,source.force_coefficients,atol=1e-10)
    np.testing.assert_allclose(model.passive_quadratic,source.passive_quadratic,atol=1e-10)
    assert audit['reference_hessian_max_residual']<1e-10
    assert audit['validation_observations_used'] is False
    assert audit['angular_Hermite_observations']==3
    probe=rotate(2*np.pi/3);probe[2]+=[.01,.02,-.015]
    assert abs(model.cartesian_jet(probe)[0]-source.cartesian_jet(probe)[0])<1e-10


def test_rigid_motion_and_round_trip():
    x,rotate,model=fixture();y=rotate(.8)
    Q,_=np.linalg.qr(np.array([[1.,2.,3.],[2.,-1.,1.],[.1,.5,-.2]]))
    v,g,H=model.cartesian_jet(y);vv,gg,HH=model.cartesian_jet(y@Q+np.array([1.,2.,3.]))
    T=np.kron(np.eye(4),Q.T)
    assert abs(v-vv)<1e-10
    np.testing.assert_allclose(gg,T@g,atol=1e-10)
    np.testing.assert_allclose(HH,T@H@T.T,atol=1e-9)
    clone=DistanceAngularResponse.from_dict(model.to_dict())
    assert clone.cartesian_jet(y)[0]==v
    assert not clone.angular_coefficients.flags.writeable


def test_reference_fourth_angular_anchor():
    polynomial=np.array([0.,4.,3.,2.,1.,-.1])
    rows=[(q,k,float(np.polynomial.polynomial.polyval(q,np.polynomial.polynomial.polyder(polynomial,k)))) for q,k in ((.5,0),(.5,1),(2.,0))]
    found=fit_anchored_scalar_polynomial(0.,4.,rows,reference_second=6.)
    np.testing.assert_allclose(found,polynomial,atol=1e-12)


def test_rejects_nonfrozen_and_unidentified_data():
    x,rotate,model=fixture();_,g,H=model.cartesian_jet(x)
    bad=np.array([rotate(.5),rotate(1.)]);bad[0,1,0]+=.1
    with pytest.raises(ValueError,match='passive'):
        fit_distance_angular_response(x,g,H,pairs=model.pairs,active_scale=model.active_scale,
            reference_angular_first=20.,training_coordinates=bad,training_relative_energies=[0.,0.],
            training_gradients=np.zeros((2,12)))
    with pytest.raises(ValueError,match='unidentified'):
        fit_anchored_scalar_polynomial(0,1,[(1.,0,2.),(1.,0,2.)])
    with pytest.raises(ValueError,match='duplicate'):
        squared_pair_distance_jet(x,[(0,1),(1,0)])


def test_nearly_planar_endpoint_does_not_supply_an_unidentified_slope():
    x,rotate,source=fixture();train=np.array([rotate(np.pi/3),rotate(np.pi)])
    train[1,3,2]+=1e-13
    jets=[source.cartesian_jet(y) for y in train];_,g,H=source.cartesian_jet(x)
    model,audit=fit_distance_angular_response(x,g,H,pairs=source.pairs,active_scale=source.active_scale,
        reference_angular_first=20.,training_coordinates=train,
        training_relative_energies=[j[0] for j in jets],training_gradients=np.array([j[1] for j in jets]))
    assert audit['angular_Hermite_observations']==3
    assert audit['angular_polynomial_degree']==4
    np.testing.assert_allclose(model.angular_coefficients,source.angular_coefficients,atol=1e-9)
