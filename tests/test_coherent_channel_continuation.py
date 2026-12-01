import numpy as np
import pytest
from scipy.special import expit
from matrix_kinetics.coherent_continuation import QuantumNormalFormEckart,CoherentChannelContinuation
from matrix_kinetics.advanced_tunneling import SCTPath
from matrix_kinetics.quartic_path_core import discrete_1d_transmission


@pytest.mark.parametrize('B,C',[(800.,40.),(1876.2791296,18.0937982)])
def test_quantum_core_matches_miller_and_the_independent_resolvent(B,C):
    core=QuantumNormalFormEckart(4000.,B,C)
    I=np.linspace(-1,1,9);E=4000+B*I+C*I**2
    np.testing.assert_allclose(np.exp(core.log_transmission(E)),expit(2*np.pi*I),atol=1e-11)
    op=core.operator_core
    assert op.potential(0.)==pytest.approx(4000+C/4)
    x=np.linspace(-20.,20.,40001)
    result=discrete_1d_transmission(x,op.potential(x),E,check_flux=True)
    np.testing.assert_allclose(result['log_transmission'],core.log_transmission(E),atol=.001)
    assert result['maximum_flux_error']<1e-7


def test_coherent_barrier_pair_retains_resonances_and_unitarity():
    x=np.linspace(-7.,7.,14001)
    V=1200*np.exp(-4*(x-1.5)**2)+1200*np.exp(-4*(x+1.5)**2)
    E=np.linspace(350,1100,1501)
    result=discrete_1d_transmission(x,V,E,check_flux=True)
    T=np.exp(result['log_transmission'])
    assert result['maximum_flux_error']<1e-7
    assert np.max(T[E<800])>.5
    assert np.count_nonzero((T[1:-1]>T[:-2])&(T[1:-1]>T[2:]))>=2


def test_nonmonotone_channel_is_retained_and_never_uses_a_scalar_action_shortcut():
    from matrix_kinetics.advanced_tunneling import kinetic_scale_cm
    x=np.linspace(-10.,10.,2001)
    V=1200/np.cosh(.7*x)**2+300*np.exp(-(x-4)**2)
    path=SCTPath(x,V,np.ones(len(x)),np.ones(len(x)),np.zeros(len(x)),
        'prescribed_HDC_occupation_channel','nonmonotone','curvilinear_surface',True)
    K=kinetic_scale_cm()
    model=CoherentChannelContinuation(path,1000.,np.sqrt(2000*K),K/2)
    with pytest.raises(ValueError,match='coherent operator'):
        model.continuation.action(200.)
    result=model.transmission(np.linspace(150.,1200.,211),maximum_step=.003)
    assert result['coherent_multibarrier_scattering'] is True
    assert result['maximum_flux_error']<1e-7
    assert np.all(np.isfinite(result['log_transmission']))
    join=model.continuation.joins[1]
    retained=model.continuation.x>join['source_x']
    source_x=model.continuation.x[retained]
    np.testing.assert_allclose(model.continuation.potential(source_x-join['shift']),V[retained],atol=1e-9)


def test_public_coherent_channel_api_is_shared():
    from matrix_kinetics import CoherentChannelContinuation as Public
    assert Public is CoherentChannelContinuation


@pytest.mark.parametrize('reflected',[False,True])
def test_translated_tail_knots_remain_closed_without_extrapolation(reflected):
    from matrix_kinetics.advanced_tunneling import kinetic_scale_cm
    arc=np.linspace(-10.,10.,2001)
    values=1200/np.cosh(.7*arc)**2+300*np.exp(-(arc-4)**2)
    if reflected:values=values[::-1]
    path=SCTPath(arc,values,np.ones(len(arc)),np.ones(len(arc)),np.zeros(len(arc)),
        'prescribed_HDC_occupation_channel','translated-support','curvilinear_surface',True)
    scale=kinetic_scale_cm()
    model=CoherentChannelContinuation(path,1000.,np.sqrt(2000*scale),scale/2).continuation
    for side,join in zip((-1,1),model.joins):
        tail=side*(model.x-join['source_x'])>0
        np.testing.assert_allclose(model.potential(model.x[tail]-join['shift']),
                                   values[tail],atol=1e-9,rtol=0.)
    np.testing.assert_array_equal(model.potential(np.array([model.left,model.right])),
                                  values[[0,-1]])
    outside=np.array([np.nextafter(model.left,-np.inf),np.nextafter(model.right,np.inf)])
    assert np.all(np.isnan(model.potential(outside)))


def test_smooth_source_preserves_a_barrier_maximum_between_IRC_nodes():
    from matrix_kinetics.advanced_tunneling import kinetic_scale_cm
    s=np.linspace(-10.,10.,2001);shift=.003
    V=1200/np.cosh(.7*(s+shift))**2
    p=SCTPath(s,V,np.ones(len(s)),np.ones(len(s)),np.zeros(len(s)),
        'harmonic_transverse_ground_state','off-node-peak','curvilinear_surface',True)
    K=kinetic_scale_cm();model=CoherentChannelContinuation(p,1000.,np.sqrt(2000*K),K/2)
    expected=-2*.7*1200*np.tanh(.7*shift)/np.cosh(.7*shift)**2
    assert model.continuation.slope(0.)==pytest.approx(expected,abs=1e-5)
    stationary=model.continuation.source_stationary_points
    peak=stationary[np.argmax(model.continuation.source(stationary))]
    assert peak==pytest.approx(-shift,abs=1e-6)


def test_general_bridge_matches_exactly_without_conflating_span_and_near_contact_budget():
    from matrix_kinetics.path_continuation import C1PathContinuation
    from matrix_kinetics.advanced_tunneling import kinetic_scale_cm
    K=kinetic_scale_cm();qnf=QuantumNormalFormEckart(1000.,np.sqrt(2000*K),K/2)
    core=qnf.operator_core
    slope=1.1*2*core.depth_cm*core.alpha/(3*np.sqrt(3))
    s=np.linspace(-4,4,101)
    p=SCTPath(s,1200-slope*abs(s),np.ones(len(s)),np.ones(len(s)),np.zeros(len(s)),
        'prescribed_HDC_occupation_channel','finite-bridge','curvilinear_surface',True)
    with pytest.raises(ValueError,match='no C1'):
        C1PathContinuation(p,core,contact_tolerance_cm=10.,source_interpolation='cubic_spline',allow_source_extrema=True)
    model=CoherentChannelContinuation(p,qnf.A_cm,qnf.B_cm,qnf.C_cm,bridge_energy_span_cm=10.)
    for join in model.continuation.joins:
        assert join['bridge_energy_span_cm']==10.
        assert join['slope_mismatch_energy_scale_cm']>10.
        for x in [join['core_x'],join['bridge_outer_x']]:
            h=1e-7
            left=(model.continuation.potential(x)-model.continuation.potential(x-h))/h
            right=(model.continuation.potential(x+h)-model.continuation.potential(x))/h
            assert left==pytest.approx(right,abs=.002)


def test_declared_saddle_resolution_retains_diagnostics_and_selects_resolved_roots():
    from matrix_kinetics.advanced_tunneling import kinetic_scale_cm
    K=kinetic_scale_cm()
    qnf=QuantumNormalFormEckart(1000.,np.sqrt(2000*K),K/2)
    x=np.linspace(-3.,3.,1001);p=.04;q=.5
    # Smoothly reparameterized core has genuine contacts at +/-p and +/-q.
    # The first pair lies inside the prescribed 10 cm^-1 resolution.
    y=x+.1*(x**5/5-(p*p+q*q)*x**3/3+p*p*q*q*x)
    V=qnf.operator_core.potential(y)
    path=SCTPath(x,V,np.ones(len(x)),np.ones(len(x)),np.zeros(len(x)),
        'prescribed_HDC_occupation_channel','resolved-contacts','curvilinear_surface',True)
    unrestricted=CoherentChannelContinuation(path,qnf.A_cm,qnf.B_cm,qnf.C_cm,saddle_resolution_cm=0.)
    resolved=CoherentChannelContinuation(path,qnf.A_cm,qnf.B_cm,qnf.C_cm,saddle_resolution_cm=10.)
    ceiling=min(qnf.operator_core.A_cm,max(V))
    for old,new in zip(unrestricted.continuation.joins,resolved.continuation.joins):
        assert 0<ceiling-old['energy_cm']<10.
        assert ceiling-new['energy_cm']>10.
        assert len(new['unresolved_saddle_intersections'])==1
        assert new['unresolved_saddle_intersections'][0]['energy_cm']==pytest.approx(old['energy_cm'])
        assert new['number_of_intersections']==1
        assert len(new['candidates'])+len(new['unresolved_saddle_intersections'])==old['number_of_intersections']
    assert resolved.metadata()['saddle_resolution_cm']==10.
    with pytest.raises(ValueError,match='saddle resolution'):
        CoherentChannelContinuation(path,qnf.A_cm,qnf.B_cm,qnf.C_cm,saddle_resolution_cm=-1.)
