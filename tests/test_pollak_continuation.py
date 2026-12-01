"""Independent action limits, scalar accounting, C1 and domain regression."""
import numpy as np
import pytest
from scipy.special import log_expit
from matrix_kinetics import (MillerActionChannel, ActionLogitCurve,
    PollakC1Continuation, miller_action_decomposition)
from matrix_trinity.transition_state import TransitionStateField, solve_transition_state_normal_form


def example(shift=-10., included=0., contact=900., span=500.):
    local = MillerActionChannel(990., 200., 2.)
    E = np.linspace(0., 1000., 101)
    curve = ActionLogitCurve(E+included, 2*np.pi*(1000.-E)/200., source_id='parabolic-analytic')
    return PollakC1Continuation(curve, local, quantum_shift_cm=shift,
        source_included_shift_cm=included, contact_energy_cm=contact,
        matching_span_cm=span, physical_threshold_cm=0.)


@pytest.mark.parametrize('C',[-2., 0., 2.])
def test_miller_inverse_and_derivative(C):
    ch = MillerActionChannel(1000., 200., C)
    I = np.linspace(-2., 2., 31); E = ch.A_cm+ch.B_cm*I+ch.C_cm*I*I
    np.testing.assert_allclose(ch.logit(E), -2*np.pi*I, atol=1e-13)
    np.testing.assert_allclose(ch.logit(E, 1), -2*np.pi/(ch.B_cm+2*C*I), atol=1e-14)


@pytest.mark.parametrize('point',[400., 900.])
def test_contact_value_and_derivative_from_both_sides(point):
    m = example();h=1e-4
    left=(m.logit(point)-m.logit(point-h))/h
    right=(m.logit(point+h)-m.logit(point))/h
    assert left == pytest.approx(right, abs=3e-8)
    assert m.logit(point, 1) == pytest.approx((left+right)/2, abs=1e-9)


def test_prescribed_limits_and_closed_physical_channel():
    m=example();E=np.array([1.,100.,400.])
    np.testing.assert_allclose(m.logit(E), m.source(E+10),atol=1e-14)
    E=np.array([900.,990.,1200.])
    np.testing.assert_array_equal(m.logit(E),m.local_channel.logit(E))
    assert np.exp(m.log_transmission(990.))==pytest.approx(.5)
    assert m.log_transmission(0.) == -np.inf
    assert m.log_transmission(-1.) == -np.inf
    assert m.qualification(2000.)['monotonicity_passed']


def test_scalar_counted_once_with_shift_already_in_source():
    a=example();b=example(included=-10.)
    E=np.linspace(1.,2000.,151)
    np.testing.assert_allclose(a.logit(E),b.logit(E),atol=2e-14)
    assert b.residual_shift_cm==0.
    np.testing.assert_array_equal(a.local_channel.logit(E),b.local_channel.logit(E))


def test_energy_origin_covariance():
    a=example();origin=5432.1
    b=PollakC1Continuation(ActionLogitCurve(a.source.energies_cm+origin,a.source.logits,source_id='translated'),
        MillerActionChannel(990.+origin,200.,2.),quantum_shift_cm=-10.,source_included_shift_cm=0.,
        contact_energy_cm=900.+origin,matching_span_cm=500.,physical_threshold_cm=origin)
    E=np.linspace(1.,2000.,101)
    np.testing.assert_allclose(a.log_transmission(E),b.log_transmission(E+origin),atol=5e-14)


def test_parabolic_limit_has_zero_contact_correction():
    E=np.linspace(0,1000,51);channel=MillerActionChannel(1000.,200.,0.)
    m=PollakC1Continuation(ActionLogitCurve(E,channel.logit(E),source_id='parabolic'),channel,
        quantum_shift_cm=0.,source_included_shift_cm=0.,contact_energy_cm=900.,matching_span_cm=500.,physical_threshold_cm=0.)
    assert abs(m.d0)<1e-14 and abs(m.d1)<1e-14
    np.testing.assert_allclose(m.log_transmission(E[1:]),log_expit(-channel.logit(E[1:])),atol=1e-14)


@pytest.mark.parametrize('quartic',[0.,10.,100.])
def test_quantum_scalar_of_quartic_barrier_matches_weyl_identity(quartic):
    f=TransitionStateField(np.array([-1000.]),np.zeros((1,)*3),np.full((1,)*4,quartic),barrier_energy_cm=5000.,basis_id='quartic-barrier')
    nf=solve_transition_state_normal_form(f)
    row=miller_action_decomposition(nf,np.array([],dtype=int))
    assert row['quantum_shift_cm']==pytest.approx(-quartic/64,abs=1e-10)
    assert row['classical_A_B_C_cm'][0]==5000.
    assert row['quantum_channel'].C_cm==pytest.approx(quartic/16,abs=1e-10)


def test_scalar_includes_cubic_metric_and_operator_contributions():
    w=np.array([-1000.,1200.]);C=np.zeros((2,)*3);C[0,0,0]=70.;Q=np.zeros((2,)*4);Q[0,0,0,0]=45.;Q[1,1,1,1]=30.
    g1=np.zeros((2,)*3);g1[0,0,0]=3.;g2=np.zeros((2,)*4);g2[0,0,0,0]=2.
    nf=solve_transition_state_normal_form(TransitionStateField(w,C,Q,g1,g2,3.7,'complete',5000.,'metric-test'))
    a=miller_action_decomposition(nf,[0]);b=miller_action_decomposition(nf,[5])
    assert a['quantum_shift_cm']==pytest.approx(b['quantum_shift_cm'],abs=1e-10)
    nf0=solve_transition_state_normal_form(TransitionStateField(w,C,Q,g1,g2,0.,'complete',5000.,'metric-test'))
    assert a['quantum_shift_cm']-miller_action_decomposition(nf0,[0])['quantum_shift_cm']==pytest.approx(3.7,abs=1e-10)


def test_resonant_polyads_are_rejected_without_silent_diagonalization():
    from dataclasses import replace
    f=TransitionStateField(np.array([-1000.,1200.,1200.]),np.zeros((3,)*3),np.zeros((3,)*4))
    nf=solve_transition_state_normal_form(f)
    p=nf.polynomial.copy();p[(0,0,2,0,0,2)]=1.;p[(0,0,0,2,2,0)]=1.
    with pytest.raises(ValueError,match='resonant'):
        miller_action_decomposition(replace(nf,polynomial=p),[0,0])


def test_nonmonotone_contact_is_detected_not_repaired():
    m=example(shift=-100.,contact=850.,span=20.)
    assert not m.qualification(1500.)['monotonicity_passed']


@pytest.mark.parametrize('bad',[np.nan,np.inf])
def test_nonfinite_inputs_rejected(bad):
    with pytest.raises(ValueError):MillerActionChannel(bad,200.,0.)
    with pytest.raises(ValueError):example(shift=bad)
    with pytest.raises(ValueError):example().log_transmission(bad)


def test_source_domain_and_positive_slope_guard():
    m=example(shift=10.)
    with pytest.raises(ValueError,match='outside frozen'):
        m.log_transmission(1.)
    with pytest.raises(ValueError):MillerActionChannel(1000.,-200.,2.)
    with pytest.raises(ValueError,match='branch'):
        MillerActionChannel(1000.,200.,-10.).logit(3000.)
    with pytest.raises(ValueError):example(span=-1.)


def test_resident_sct_adapter_recovers_eckart_action():
    from matrix_kinetics.advanced_tunneling import SCTPath,kinetic_scale_cm
    s=np.linspace(-15.,15.,2001);V=1200/np.cosh(.7*s)**2
    p=SCTPath(s,V,np.full(len(s),.81),np.ones(len(s)),np.ones(len(s))*.1,
        'harmonic_transverse_ground_state','surface-agnostic-test','curvilinear_surface')
    E=np.array([100.,300.,600.,1000.])
    source=ActionLogitCurve.from_sct_path(p,E)
    exact=2*np.pi*np.sqrt(2/kinetic_scale_cm())/.7*.9*(np.sqrt(1200)-np.sqrt(E))
    np.testing.assert_allclose(source.logits,exact,atol=2e-5)
    with pytest.raises(ValueError):ActionLogitCurve.from_sct_path(p,[0.,100.,200.,300.])


def test_global_energy_translation_changes_threshold_not_scalar():
    # The energy origin and the already-included quantum constant are independent.
    m=example(included=-5.)
    assert m.residual_shift_cm==-5.
    assert m.local_channel.A_cm==990.
    assert m.physical_threshold_cm==0.


@pytest.mark.parametrize('bend',[-.12,-.03,.03,.12])
def test_scalar_is_invariant_under_nonlinear_chart_with_full_kinetic_operator(bend):
    lam=100.
    f=TransitionStateField([-lam],np.full((1,)*3,-6*lam*bend),
        np.full((1,)*4,-12*lam*bend*bend),np.full((1,)*3,-4*lam*bend),
        np.full((1,)*4,24*lam*bend*bend),constant_shift_cm=-2.5*lam*bend*bend)
    row=miller_action_decomposition(solve_transition_state_normal_form(f),np.array([],dtype=int))
    assert row['quantum_shift_cm']==pytest.approx(0.,abs=3e-12)
    np.testing.assert_allclose(row['classical_A_B_C_cm'],[0.,lam,0.],atol=3e-12)


def test_native_fit_route_ignores_sct_effective_mass():
    from dataclasses import replace
    from matrix_kinetics.advanced_tunneling import SCTPath
    s=np.linspace(-15.,15.,1001);V=1200/np.cosh(.7*s)**2
    p=SCTPath(s,V,np.full(len(s),.36),np.ones(len(s)),np.ones(len(s))*.3,
        'declared_channel','native-fitted-test','curvilinear_surface')
    E=np.array([100.,300.,600.,1000.])
    a=ActionLogitCurve.from_physical_path(p,E)
    b=ActionLogitCurve.from_physical_path(replace(p,effective_mass_ratio=np.ones(len(s))),E)
    np.testing.assert_array_equal(a.logits,b.logits)
    sct=ActionLogitCurve.from_sct_path(p,E)
    np.testing.assert_allclose(sct.logits,.6*a.logits,atol=1e-10)
