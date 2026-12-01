"""Conservative scalar contraction, including derivative observations."""
import numpy as np
from matrix_architect.component_capture import ComponentCaptureInteraction
from matrix_architect.capture_batch import gaussian_charge_flow_components


def test_residual_scalar_uses_derivative_coefficients_and_mirror_images():
    owner = object.__new__(ComponentCaptureInteraction)
    owner.r = dict(angular_frame_atoms=[0, 1, 2, 3, 4], residual=dict(
        centers=[[2., .3, .4, 2.6, .1, .6]], energy_coefficients=[.2],
        coordinate_coefficients=[[.1, -.2, .3, .4, -.1, .2]],
        metric=[1., 2., 1., 2., 1., 2.], mixture=.4,
        envelope_normalization=.3, symmetry_signs=[[1]*6, [1,1,-1,1,1,-1]],
        scale_hartree=.005))
    x = np.array([[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],
                   [2.1,.4,.3],[2.7,.2,.5]]])
    original = owner._residual(x)
    reflected = x.copy(); reflected[:, :, 2] *= -1
    np.testing.assert_allclose(owner._residual(reflected), original, atol=1e-16)
    owner.r['residual']['coordinate_coefficients'] = [[0.]*6]
    assert abs(owner._residual(x)[0]-original[0]) > 1e-6


def test_shared_charge_flow_matches_independent_stationary_energy():
    from scipy.special import erf
    sites=np.array([[[0.,0.,0.],[2.,.2,0.]]])
    record=dict(reference_charges=[.1,-.1],site_widths_bohr=[.7,.9],
        site_fragments=[0,1],charge_channels=[[0,1]],channel_radii_bohr=[3.],
        site_bias_hartree=[.02,-.01],channel_hardness_hartree=[2.])
    permanent,induction,charges=gaussian_charge_flow_components(sites,record)
    distance=np.linalg.norm(sites[0,0]-sites[0,1])/.529177210903
    k=erf(distance/np.sqrt(2*(.7**2+.9**2)))/distance
    q=np.array([.1,-.1]);C=np.array([[1/(np.sqrt(np.pi)*.7),k],
                                      [k,1/(np.sqrt(np.pi)*.9)]])
    b=np.array([1.,-1.])/(1+(distance/3)**6)
    drive=np.array([k*q[1],k*q[0]])+np.array([.02,-.01])
    flow=(b@drive)/(b@C@b+2.)
    np.testing.assert_allclose(permanent,[k*q.prod()],atol=1e-16)
    np.testing.assert_allclose(induction,[-.5*(b@drive)*flow],atol=1e-16)
    np.testing.assert_allclose(charges,[q-b*flow],atol=1e-16)
    assert induction[0] <= 0
