"""Independent derivative, phase and spatial-covariance checks of the local jet."""
import numpy as np
import pytest
from matrix_trinity.dipole_diabatization import dipole_quasidiabatic_pair
from matrix_trinity.dipole_diabatization_jets import dipole_quasidiabatic_first_jet


def fixture():
    e=np.array([.20,.24]);mu=np.array([[.4,.15,0.],[.05,.8,.02]])
    de=np.array([[.03,-.01],[-.04,.02]])
    dm=np.array([[[.02,.08,.01],[.06,-.03,.02]],
                 [[-.01,.02,-.04],[.03,.04,.05]]])
    return e,mu,de,dm


def jet(e,mu,de,dm):
    return dipole_quasidiabatic_first_jet(e,mu,de,dm,anchor_dipoles=mu,
        coordinate_basis_id='independent-test',coordinate_units=['q','q'])


def test_analytic_rotation_derivative_matches_step_halved_eigendecomposition():
    e,mu,de,dm=fixture();a=jet(e,mu,de,dm)
    for step in [1e-3,5e-4,2.5e-4]:
        for k in range(2):
            plus=dipole_quasidiabatic_pair(e+step*de[k],mu+step*dm[k],anchor_dipoles=mu)
            minus=dipole_quasidiabatic_pair(e-step*de[k],mu-step*dm[k],anchor_dipoles=mu)
            np.testing.assert_allclose((plus['hamiltonian']-minus['hamiltonian'])/(2*step),
                a['hamiltonian_gradients'][k],atol=2e-9,rtol=1e-6)
            np.testing.assert_allclose((plus['transition_dipoles']-minus['transition_dipoles'])/(2*step),
                a['transition_dipole_gradients'][k],atol=3e-9,rtol=1e-6)


def test_local_reconstruction_includes_eigenframe_derivatives():
    e,mu,de,dm=fixture();a=jet(e,mu,de,dm);u=a['adiabatic_to_diabatic'];h=a['hamiltonian']
    for k,omega in enumerate(a['gram_frame_connection']):
        reconstructed=u@(a['hamiltonian_gradients'][k]+omega@h-h@omega)@u.T
        np.testing.assert_allclose(reconstructed,np.diag(de[k]),atol=1e-14)
        back=u@(a['transition_dipole_gradients'][k]+omega@a['transition_dipoles'])
        np.testing.assert_allclose(back,dm[k],atol=1e-14)


def test_spatial_rotation_and_joint_electronic_phase_covariance():
    e,mu,de,dm=fixture();a=jet(e,mu,de,dm)
    rot=np.array([[0.,1.,0.],[0.,0.,1.],[1.,0.,0.]])
    b=jet(e,mu@rot,de,dm@rot)
    np.testing.assert_allclose(a['hamiltonian_gradients'],b['hamiltonian_gradients'],atol=1e-14)
    np.testing.assert_allclose(a['transition_dipole_gradients']@rot,b['transition_dipole_gradients'],atol=1e-14)
    phase=np.diag([-1.,1.]);b=jet(e,phase@mu,de,np.einsum('ij,kjx->kix',phase,dm))
    for k in range(2):
        np.testing.assert_allclose(b['hamiltonian_gradients'][k],phase@a['hamiltonian_gradients'][k]@phase,atol=1e-14)


def test_dark_state_refuses_an_unidentifiable_dipole_jet():
    e,mu,de,dm=fixture();mu[1]=0
    with pytest.raises(ValueError,match='dark|Gram'):
        jet(e,mu,de,dm)
