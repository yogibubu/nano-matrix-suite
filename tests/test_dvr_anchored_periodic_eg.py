import numpy as np
import pytest

from matrix_dvr.anchored_periodic_eg import AnchoredPeriodicEG,fit_anchored_periodic_eg


def reference(phi):
    return (2*(1-np.cos(phi))+3*(1-np.cos(2*phi))+4*(1-np.cos(3*phi))+
            .5*(np.sin(2*phi)-2*np.sin(phi)))


def gradient(phi):
    return 2*np.sin(phi)+6*np.sin(2*phi)+12*np.sin(3*phi)+np.cos(2*phi)-np.cos(phi)


def model():
    angles=np.deg2rad([0,60,150,300])
    return fit_anchored_periodic_eg(angles,reference(angles),gradient(angles),
        reference_energy_cm=0.,reference_torque_cm=0.,reference_curvature_cm=50.)


def test_exact_degree_three_and_held_out_angle():
    m,audit=model();phi=np.linspace(-np.pi,2*np.pi,101)
    np.testing.assert_allclose(m.evaluate(phi),reference(phi),atol=1.e-10)
    np.testing.assert_allclose(m.evaluate(phi,derivative=1),gradient(phi),atol=1.e-10)
    assert audit['identified_rank']==4


def test_twojet_periodicity_and_roundtrip():
    m,_=model()
    assert abs(m.evaluate(np.array([0.]))[0])<1.e-12
    assert abs(m.evaluate(np.array([0.]),derivative=1)[0])<1.e-12
    assert abs(m.evaluate(np.array([0.]),derivative=2)[0]-50)<1.e-12
    other=AnchoredPeriodicEG.from_dict(m.to_dict());x=np.array([.13,1.1])
    np.testing.assert_allclose(other.evaluate(x+2*np.pi),m.evaluate(x),atol=1.e-10)


def test_nonzero_reference_gradient_and_origin():
    phi=np.deg2rad([0,60,150,300]);e=reference(phi)+7+2*np.sin(phi)
    m,_=fit_anchored_periodic_eg(phi,e,gradient(phi)+2*np.cos(phi),
        reference_energy_cm=7.,reference_torque_cm=2.,reference_curvature_cm=50.)
    np.testing.assert_allclose(m.evaluate(np.array([0.])),[7.],atol=1.e-12)
    np.testing.assert_allclose(m.evaluate(np.array([0.]),derivative=1),[2.],atol=1.e-12)


def test_unidentified_geometry_rejected():
    with pytest.raises(ValueError,match='unidentified|insufficient'):
        fit_anchored_periodic_eg(np.zeros(4),np.zeros(4),np.zeros(4),
            reference_energy_cm=0.,reference_torque_cm=0.,reference_curvature_cm=1.)


def test_exact_degree_four_without_extra_source_angles():
    phi=np.deg2rad([0,60,150,180,240,300])
    def energy(q):return reference(q)+2*(1-np.cos(4*q))+.2*(np.sin(4*q)-4*np.sin(q))
    def torque(q):return gradient(q)+8*np.sin(4*q)+.8*(np.cos(4*q)-np.cos(q))
    fitted,audit=fit_anchored_periodic_eg(phi,energy(phi),torque(phi),
        reference_energy_cm=0.,reference_torque_cm=0.,reference_curvature_cm=82.,fourier_degree=4)
    grid=np.linspace(-np.pi,2*np.pi,101)
    np.testing.assert_allclose(fitted.evaluate(grid),energy(grid),atol=1.e-9)
    np.testing.assert_allclose(fitted.evaluate(grid,derivative=1),torque(grid),atol=1.e-9)
    assert audit['identified_rank']==6
    for invalid in [True,3.5,1]:
        with pytest.raises(ValueError,match='integer Fourier degree'):
            fit_anchored_periodic_eg(phi,energy(phi),torque(phi),reference_energy_cm=0.,
                reference_torque_cm=0.,reference_curvature_cm=82.,fourier_degree=invalid)
