import numpy as np
import pytest
from scipy.special import log_expit
from matrix_kinetics.advanced_tunneling import SCTPath,kinetic_scale_cm
from matrix_kinetics.quartic_path_core import (QuarticNormalFormCore,SpatialQuarticCompletion,
    discrete_1d_transmission)
from matrix_trinity.transition_state import TransitionStateField,solve_transition_state_normal_form,transition_state_channel_matrix


@pytest.mark.parametrize('C',[-35.,0.,25.])
def test_quartic_operator_preserves_quantum_normal_form_constant(C):
    A=4300.;B=1200.;core=QuarticNormalFormCore(A,B,C)
    # q=sqrt(B/K)*x: derivative of x^4 maps to dimensionless F4=16*C.
    field=TransitionStateField([-B],np.zeros((1,)*3),np.full((1,)*4,16*C),
        barrier_energy_cm=A+C/4,basis_id='independent-core')
    nf=solve_transition_state_normal_form(field)
    for I in [-.4,0.,.3]:
        E=transition_state_channel_matrix(nf,I,np.empty((1,0),int))[0,0].real
        assert E==pytest.approx(A+B*I+C*I*I,abs=1e-10)
    assert core.potential(0.)==pytest.approx(A+C/4)


def test_spatial_core_remains_present_and_tails_are_unchanged():
    s=np.linspace(-4.,4.,2001);V=3000+1000/np.cosh(s)**2
    path=SCTPath(s,V,np.full(len(s),.5),np.ones(len(s)),np.ones(len(s))*.1,'harmonic_transverse_ground_state','test','curvilinear_surface')
    core=QuarticNormalFormCore(3900.,1000.,20.)
    model=SpatialQuarticCompletion(path,core,[-.5,-.25,.25,.5])
    assert model.potential(0.)==pytest.approx(3905.)
    x=model.x;outside=abs(x)>.5
    np.testing.assert_allclose(model.potential(x[outside]),V[outside],atol=1e-10)
    np.testing.assert_allclose(x,np.sqrt(.5)*s,atol=1e-12)
    assert model.metadata()['core_replacement_persists_in_deep_tunneling'] is True


def test_reject_a_spurious_quartic_outer_minimum():
    core=QuarticNormalFormCore(4300.,1200.,300.)
    with pytest.raises(ValueError,match='spurious'):core.require_decreasing_quartic(1.)


def test_free_discrete_leads_transmit_with_flux_conservation():
    x=np.linspace(-5.,5.,2001);E=np.array([99.,100.01,300.,10000.])
    result=discrete_1d_transmission(x,np.full(len(x),100.),E,check_flux=True)
    assert np.isneginf(result['log_transmission'][0])
    np.testing.assert_allclose(result['log_transmission'][1:],0.,atol=2e-8)
    assert result['maximum_flux_error']<1e-8


def test_independent_exact_eckart_quantum_transmission():
    K=kinetic_scale_cm();V0=1000.;E=np.array([100.,400.,800.,1000.,1200.,1800.])
    x=np.linspace(-14.,14.,14001);V=V0/np.cosh(x)**2
    k=np.pi*np.sqrt(2*E/K);b=np.pi/2*np.sqrt(8*V0/K-1)
    log_sinh=k+np.log1p(-np.exp(-2*k))-np.log(2)
    log_cosh=b+np.log1p(np.exp(-2*b))-np.log(2)
    exact=log_expit(2*(log_sinh-log_cosh))
    result=discrete_1d_transmission(x,V,E,check_flux=True)
    np.testing.assert_allclose(result['log_transmission'],exact,atol=5e-5)
    assert result['maximum_flux_error']<2e-8
