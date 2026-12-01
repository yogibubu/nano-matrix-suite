"""Contracts and analytic limits for the experimental SCTST/SCT model."""
import numpy as np
import pytest
from matrix_kinetics.advanced_tunneling import SCTPath, kinetic_scale_cm, sct_log_transmission
from matrix_kinetics.barrier_completion import (
    LocalVPT2Barrier, SCTSTPathCompletion, sct_local_action_overlap,
)


def setup_model(mass=1., low=400., high=700.):
    s=np.linspace(-12.,12.,3001)
    v=1000/np.cosh(s)**2
    path=SCTPath(s,v,np.full(len(s),mass),np.ones(len(s)),np.ones(len(s)),
        'harmonic_transverse_ground_state','test-ground','curvilinear_surface')
    K=kinetic_scale_cm()
    local=LocalVPT2Barrier(1000.,np.sqrt(2000*K/mass),-K/(2*mass),'test-ground')
    return SCTSTPathCompletion(local,path,low,high,asymptotes_confirmed=True)


@pytest.mark.parametrize('mass',[1.,.5])
@pytest.mark.parametrize('energy',[1.,100.,500.,900.,999.])
def test_eckart_semiclassical_action(mass,energy):
    m=setup_model(mass)
    # Exact classical penetration action for V0 sech^2(s), not exact QM P.
    expected=np.pi*np.sqrt(2/kinetic_scale_cm()*mass)*(np.sqrt(1000)-np.sqrt(energy))
    assert m.action(energy)==pytest.approx(expected,abs=3.e-7)


def test_near_top_and_deep_actions_preserved():
    m=setup_model()
    assert m.action(800.)==m.local.action(800.)
    assert m.log_transmission(100.)==pytest.approx(sct_log_transmission(m.path,100.),abs=1.e-12)
    assert m.log_transmission(1000.)==pytest.approx(-np.log(2))
    assert m.log_transmission(m.threshold_cm)==-np.inf
    with pytest.raises(ValueError,match='above-barrier'):
        m.log_transmission(1001.)


@pytest.mark.parametrize('edge',[400.,700.])
def test_smooth_matching(edge):
    m=setup_model()
    delta=.01
    left=(m.action(edge)-m.action(edge-delta))/delta
    right=(m.action(edge+delta)-m.action(edge))/delta
    assert left==pytest.approx(right,abs=2.e-6)


def test_local_support_and_metadata():
    m=setup_model()
    assert m.local.lower_support_cm==pytest.approx(0.)
    with pytest.raises(ValueError,match='branch'):
        m.local.action(-1.)
    assert m.metadata()['molecular_rate_qualified'] is False
    with pytest.raises(ValueError,match='asymptotes'):
        SCTSTPathCompletion(m.local,m.path,400.,700.)
    with pytest.raises(ValueError,match='basis'):
        SCTSTPathCompletion(LocalVPT2Barrier(1000.,100.,-1.,'other'),m.path,400.,700.,True)
    with pytest.raises(ValueError,match='energy origin'):
        SCTSTPathCompletion(LocalVPT2Barrier(1001.,100.,-1.,'test-ground'),m.path,400.,700.,True)


@pytest.mark.parametrize('b,c',[(0.,0.),(.13,-.03),(-.2,.08)])
def test_common_action_invariant_under_curved_arc_reparameterization(b,c):
    # x=s+b*s^2+c*s^3; V=1000 sech^2(x), m=(dx/ds)^2.
    common,diagnostic=sct_local_action_overlap(top_cm=1000.,potential_second_cm=-2000.,
        potential_third_cm=-12000*b,potential_fourth_cm=16000-24000*b*b-48000*c,
        mass_ratio=1.,mass_first=4*b,mass_second=8*b*b+12*c,basis_id='test-ground')
    assert diagnostic['transformed_potential_third_cm']==pytest.approx(0.,abs=1.e-10)
    assert diagnostic['transformed_potential_fourth_cm']==pytest.approx(16000.)
    assert common.frequency_cm==pytest.approx(np.sqrt(2000*kinetic_scale_cm()))
    assert common.x_ff_cm==pytest.approx(-kinetic_scale_cm()/2)
    assert diagnostic['quantum_ordering_scalar_subtracted'] is False


def test_overlap_subtraction_does_not_blend_away_higher_path_information():
    from dataclasses import replace
    original=setup_model()
    # If full and common local models coincide, the complete path action is
    # retained at ALL energies, independently of the arbitrary switch window.
    corrected=replace(original,overlap=original.local)
    for E in [100.,500.,800.,999.]:
        assert corrected.log_transmission(E)==pytest.approx(sct_log_transmission(original.path,E),abs=2.e-14)
    assert corrected.metadata()['overlap_subtracted'] is True


def test_overlap_subtraction_keeps_quantum_scalar_shift_separate():
    from dataclasses import replace
    original=setup_model()
    corrected=replace(original,local=replace(original.local,top_cm=1002.),overlap=original.local)
    assert corrected.action(1000.)==pytest.approx(corrected.local.action(1000.),abs=1.e-14)


@pytest.mark.parametrize('cubic',[0.,.0003,-.0003])
def test_same_cubic_controls_saddle_irc_curvature(cubic):
    from matrix_gf.tunneling_path import internal_path_geometry
    H=np.diag([-1.e-4,5.e-4])
    C=np.zeros((2,2,2))
    C[1,0,0]=C[0,1,0]=C[0,0,1]=cubic
    geom=internal_path_geometry(np.zeros(2),H,np.eye(2),np.zeros((2,2,2)),
        cubic_hartree=C,tangent=[1.,0.])
    assert geom.curvature_components[0]==pytest.approx(-cubic/(5.e-4+2.e-4))
    # Minimizing the transverse potential gives -cubic/omega^2, a different curve.
    if cubic:
        assert not np.isclose(geom.curvature_components[0],-cubic/5.e-4)
