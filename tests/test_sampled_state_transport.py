import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from matrix_rovib.sampled_state_transport import common_grid_rovib_columns,body_frame_unitary
from matrix_rovib.native_rotor import angular_momentum_operators


@pytest.mark.parametrize('degree',(3,5))
def test_body_rotation_covariance_and_common_grid_half_density(degree):
    J=2;L=Rotation.from_rotvec([.2,-.3,.1]).as_matrix();U=body_frame_unitary(J,L);angular=angular_momentum_operators(J)
    h=sum((i+1)*a@a for i,a in enumerate(angular));rotated=sum((i+1)*sum(L[j,i]*angular[j] for j in range(3))@sum(L[j,i]*angular[j] for j in range(3)) for i in range(3))
    np.testing.assert_allclose(U@h@U.conj().T,rotated,atol=2e-14)
    a=-np.pi+(np.arange(96)+.5)*2*np.pi/96;b,wb=np.polynomial.legendre.leggauss(40);weights=np.broadcast_to(wb[None,:]/len(a),(len(a),len(b)))
    values=(np.exp(2j*a[:,None])*np.cos(np.pi*b[None,:]/2)*np.sqrt(weights)).reshape(-1,1)
    cbody=np.arange(1,6)+1j*np.arange(5);cbody=cbody/np.linalg.norm(cbody);c=(U.conj().T@cbody)[:,None]
    ta=-np.pi+(np.arange(64)+.5)*2*np.pi/64;tb,tw=np.polynomial.legendre.leggauss(31);targetw=np.broadcast_to(tw[None,:]/len(ta),(len(ta),len(tb)))
    actual=common_grid_rovib_columns(values,c,(a,b),weights,(ta,tb),targetw,J,L,periods=(2*np.pi,None),bounds=(None,(-1,1)),degree=degree)
    exact=(np.exp(2j*ta[:,None,None])*np.cos(np.pi*tb[None,:,None]/2)*cbody[None,None,:]*np.sqrt(targetw)[:,:,None]).reshape(-1,1)
    np.testing.assert_allclose(actual,exact,atol=5e-7,rtol=1e-5)


@pytest.mark.parametrize('rep',('Ir','Il','IIr','IIl','IIIr','IIIl'))
def test_transition_tensor_has_the_same_body_frame_covariance_as_the_hamiltonian(rep):
    from matrix_rovib.herman_wallis import body_fixed_direction_cosines
    L=Rotation.from_rotvec([.2,-.3,.1]).as_matrix();mu=np.array([.3,.4,-.2]);principal=mu@L
    body=sum(mu[i]*body_fixed_direction_cosines(1,2,rep)[i] for i,a in enumerate('abc'))
    rotated=sum(principal[i]*body_fixed_direction_cosines(1,2,rep)[i] for i,a in enumerate('abc'))
    np.testing.assert_allclose(body_frame_unitary(1,L,representation=rep)@rotated@body_frame_unitary(2,L,representation=rep).conj().T,body,atol=3e-15)
