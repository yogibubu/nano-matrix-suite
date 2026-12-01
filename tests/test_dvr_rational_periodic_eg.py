import numpy as np
import pytest

from matrix_dvr.rational_periodic_eg import RationalPeriodicEG,fit_rational_periodic_eg


def test_periodic_rational_fit_recovers_reference_and_held_out_angle():
    reference=RationalPeriodicEG(3.,0.,20.,np.array([[4],[6]]),np.array([1.,.15]),.7)
    angles=np.deg2rad([0,60,150,300])
    model,audit=fit_rational_periodic_eg(angles,reference.evaluate(angles),
        reference.evaluate(angles,derivative=1),origin=3.,gradient=0.,curvature=20.,reflection_even=True)
    probes=np.linspace(0,2*np.pi,101)
    np.testing.assert_allclose(model.evaluate(probes),reference.evaluate(probes),atol=1.e-5)
    assert audit['minimum_denominator']>0


def test_reference_twojet_roundtrip_and_periodicity():
    model=RationalPeriodicEG(5.,2.,7.,np.arange(3,7)[:,None],np.array([.2,.3,.4,.5]),-.2)
    step=1.e-4
    assert model.evaluate(np.array([0.]))[0]==5.
    assert model.evaluate(np.array([0.]),derivative=1)[0]==2.
    second=(model.evaluate(np.array([step]),derivative=1)-model.evaluate(np.array([-step]),derivative=1))/(2*step)
    np.testing.assert_allclose(second,[7.],atol=1.e-6)
    x=np.array([.2,1.1,2.8])
    finite_second=(model.evaluate(x+step,derivative=1)-model.evaluate(x-step,derivative=1))/(2*step)
    np.testing.assert_allclose(model.evaluate(x,derivative=2),finite_second,rtol=1.e-6,atol=1.e-6)
    other=RationalPeriodicEG.from_dict(model.to_dict())
    np.testing.assert_allclose(other.evaluate(np.array([.2])+2*np.pi),model.evaluate(np.array([.2])),atol=1.e-10)


def test_pole_in_domain_is_rejected():
    raw=RationalPeriodicEG(0.,0.,1.,np.array([[4]]),np.array([0.]),-.5).to_dict()
    with pytest.raises(ValueError,match='strictly positive'):
        RationalPeriodicEG.from_dict(raw)


def test_insufficient_energy_gradient_geometry_is_rejected():
    with pytest.raises(ValueError,match='not identified|unidentified'):
        fit_rational_periodic_eg(np.zeros(4),np.zeros(4),np.zeros(4),
            origin=0.,gradient=0.,curvature=1.)
