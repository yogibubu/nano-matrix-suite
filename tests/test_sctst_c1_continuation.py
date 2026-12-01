"""Independent limits for C1 path continuation and curvature-based ZCT selection."""
import numpy as np
import pytest
from scipy.special import log_expit
from matrix_kinetics.advanced_tunneling import SCTPath,kinetic_scale_cm
from matrix_kinetics.path_continuation import (ActionEquivalentEckartCore,C1PathContinuation,finite_action,
    curvature_tail_action_bound,select_zero_curvature_tails)


def toy_path(mass=1.):
    s=np.linspace(-12.,12.,6001);V=1200/np.cosh(.7*s)**2
    return SCTPath(s,V,np.full(len(s),mass),np.ones(len(s)),np.ones(len(s))*.05,
        'harmonic_transverse_ground_state','analytic-test','curvilinear_surface')


@pytest.mark.parametrize('rho',[1.,1.1,1.5])
def test_central_segment_has_prescribed_classical_action_jet(rho):
    core=ActionEquivalentEckartCore(4200.,1200.,75.,rho);K=kinetic_scale_cm()
    nodes=np.linspace(-1,1,31);scale=.012
    co=np.polynomial.polynomial.polyfit(nodes,core.potential(scale*nodes)-core.A_cm,8)
    f2,f3,f4=[co[i]*[2,6,24][i-2]/scale**i for i in [2,3,4]]
    B=np.sqrt(-K*f2);C=K*K*f4/(16*B*B)+5*K**3*f3*f3/(48*B**4)
    assert core.potential(0.)==pytest.approx(core.A_cm,abs=1e-10)
    assert B==pytest.approx(core.B_cm,rel=2e-8)
    assert C==pytest.approx(core.C_cm,rel=2e-6)


@pytest.mark.parametrize('E',[1.,100.,500.,999.])
def test_symmetric_central_action_equals_exact_quadratic_local_sctst(E):
    K=kinetic_scale_cm();core=ActionEquivalentEckartCore(1000.,np.sqrt(2000*K),K/2)
    left,right=[core.turning_point(E,side) for side in [-1,1]]
    theta=finite_action(core.potential,E,left,right,order=96)
    expected=np.pi*np.sqrt(2/K)*(np.sqrt(1000)-np.sqrt(E))
    assert theta==pytest.approx(expected,abs=2e-9)


def test_c1_intersection_has_an_independent_analytic_energy():
    K=kinetic_scale_cm();core=ActionEquivalentEckartCore(1000.,np.sqrt(2000*K),K/2)
    model=C1PathContinuation(toy_path(),core)
    expected=(1-.7**2)/(1/1000-.7**2/1200)
    for join in model.joins:
        assert join['energy_cm']==pytest.approx(expected,abs=.002)
        assert join['slope_residual']==pytest.approx(0.,abs=1e-7)
        x=join['core_x'];eps=1e-6
        left=(model.potential(x)-model.potential(x-eps))/eps
        right=(model.potential(x+eps)-model.potential(x))/eps
        assert left==pytest.approx(right,abs=.02)
    finer=C1PathContinuation(toy_path(),core,join_samples=257)
    np.testing.assert_allclose([j['energy_cm'] for j in model.joins],[j['energy_cm'] for j in finer.joins],atol=1e-6)
    assert model.metadata()['free_switching_window'] is False


def test_same_core_retained_for_shallow_and_deep_actions():
    K=kinetic_scale_cm();core=ActionEquivalentEckartCore(1000.,np.sqrt(2000*K),K/2)
    model=C1PathContinuation(toy_path(),core)
    E=950.;expected=finite_action(core.potential,E,core.turning_point(E,-1),core.turning_point(E,1),order=48)
    assert model.action(E)==pytest.approx(expected,abs=1e-8)
    for E in [100.,500.,900.]:assert model.action(E,order=24)==pytest.approx(model.action(E,order=48),abs=2e-8)


def test_no_join_is_rejected_without_inventing_a_switching_window():
    K=kinetic_scale_cm();core=ActionEquivalentEckartCore(1000.,np.sqrt(2000*K),K/2)
    path=toy_path();s=path.arc_bohr_sqrt_amu
    from dataclasses import replace
    path=replace(path,adiabatic_potential_cm=1200/np.cosh(1.4*s)**2)
    with pytest.raises(ValueError,match='no C1'):C1PathContinuation(path,core)


def test_omitted_curvature_action_bound_controls_log_probability():
    p=toy_path(.64);p.arc_bohr_sqrt_amu
    # Whole-barrier action: no protected center of nonzero measure.
    result=curvature_tail_action_bound(p,[100.,500.,900.],left_arc=0.,right_arc=0.)
    for i,E in enumerate([100.,500.,900.]):
        V=lambda x:1200/np.cosh(.7*np.asarray(x))**2
        root=np.arccosh(np.sqrt(1200/E))/.7
        zct=finite_action(V,E,-root,root,order=64);sct=.8*zct
        logratio=log_expit(-2*sct)-log_expit(-2*zct)
        assert logratio<=result['log_probability_error_upper_bound'][i]+2e-5
    assert np.all(np.diff(result['omitted_action_upper_bound'])<0)


def test_adaptive_zct_keeps_the_center_and_meets_a_reference_free_bound():
    from dataclasses import replace
    p=toy_path();s=p.arc_bohr_sqrt_amu;index=.3/np.cosh(s)**2
    p=replace(p,effective_mass_ratio=np.exp(-2*index-index**2),curvature_norm=index)
    selected,info=select_zero_curvature_tails(p,[100.,200.,500.],protected_interval=(-1.,1.))
    inside=abs(s)<=1
    np.testing.assert_array_equal(selected.effective_mass_ratio[inside],p.effective_mass_ratio[inside])
    assert info['relative_probability_error_bound']<=.05
    assert info['pure_ZCT_arc_fraction']>0
    assert info['independent_of_quantum_reference'] is True


def test_zero_curvature_limit_is_exact():
    p=toy_path()
    bound=curvature_tail_action_bound(p,[100.,500.],left_arc=-1.,right_arc=1.)
    np.testing.assert_array_equal(bound['relative_probability_error_upper_bound'],0.)


def test_invalid_local_parameters_are_rejected():
    with pytest.raises(ValueError):ActionEquivalentEckartCore(1000.,0.,50.)
    with pytest.raises(ValueError):ActionEquivalentEckartCore(1000.,1000.,-5.)


@pytest.mark.parametrize('variable_mass',[False,True])
@pytest.mark.parametrize('energy',[100.,500.,900.,950.])
def test_continuation_exactly_subtracts_the_common_central_path_action(variable_mass,energy):
    from dataclasses import replace
    K=kinetic_scale_cm();core=ActionEquivalentEckartCore(1000.,np.sqrt(2000*K),K/2)
    path=toy_path()
    if variable_mass:
        s=path.arc_bohr_sqrt_amu;path=replace(path,effective_mass_ratio=.8+.1*np.tanh(s))
    model=C1PathContinuation(path,core);left,right=model.joins
    yl=model.source_turning_point(energy,-1);yr=model.source_turning_point(energy,1)
    total=finite_action(model.source,energy,yl,yr,model.x,order=48)
    common=finite_action(model.source,energy,max(yl,left['source_x']),min(yr,right['source_x']),model.x,order=48)
    xl=core.turning_point(energy,-1) if energy>=left['energy_cm'] else left['core_x']
    xr=core.turning_point(energy,1) if energy>=right['energy_cm'] else right['core_x']
    central=finite_action(core.potential,energy,xl,xr,order=48)
    assert model.action(energy,order=48)==pytest.approx(total-common+central,abs=3e-8)


def test_disconnected_source_barriers_are_not_silently_treated_as_a_simple_barrier():
    from dataclasses import replace
    p=toy_path();s=p.arc_bohr_sqrt_amu
    p=replace(p,adiabatic_potential_cm=p.adiabatic_potential_cm+500*np.exp(-(s-5)**2),allow_subbarrier_extrema=True)
    K=kinetic_scale_cm();core=ActionEquivalentEckartCore(1000.,np.sqrt(2000*K),K/2)
    with pytest.raises(ValueError,match='ambiguous|multiple|no C1'):
        model=C1PathContinuation(p,core);model.action(200.)


def test_segment_solver_finds_tangent_join_without_a_sign_change():
    K=kinetic_scale_cm();core=ActionEquivalentEckartCore(1000.,np.sqrt(2000*K),K/2)
    slope=2*core.depth_cm*core.alpha/(3*np.sqrt(3))
    s=np.linspace(-4.,4.,1001)
    p=SCTPath(s,1200-slope*abs(s),np.ones(len(s)),np.ones(len(s)),
              np.zeros(len(s)),'harmonic_transverse_ground_state','tangent','curvilinear_surface')
    model=C1PathContinuation(p,core)
    for join in model.joins:
        assert join['energy_cm']==pytest.approx(2000/3,abs=.001)
        assert abs(join['slope_residual'])<1e-7


@pytest.mark.parametrize('rho',[1.,1.05,1.1])
def test_segment_solver_matches_independent_energy_bracketing(rho):
    from scipy.optimize import brentq
    K=kinetic_scale_cm();core=ActionEquivalentEckartCore(1000.,np.sqrt(2000*K),K/2,rho)
    model=C1PathContinuation(toy_path(),core)
    floor=max(float(model.source(model.x[0])),float(model.source(model.x[-1])),core.A_cm-core.depth_cm)
    energies=np.linspace(floor+1e-4,999.999,4097)
    for side,join in zip([-1,1],model.joins):
        def residual(E):
            return abs(model.slope(model.source_turning_point(E,side)))-abs(core.derivative(core.turning_point(E,side)))
        values=np.array([residual(E) for E in energies])
        roots=[brentq(residual,a,b) for a,b,fa,fb in zip(energies[:-1],energies[1:],values[:-1],values[1:]) if fa*fb<0]
        np.testing.assert_allclose(sorted(roots),sorted(c['energy_cm'] for c in join['candidates']),atol=1e-6)
        assert join['energy_cm']==max(c['energy_cm'] for c in join['candidates'])


def test_finite_contact_bridge_preserves_core_and_matches_both_endpoint_slopes():
    K=kinetic_scale_cm();core=ActionEquivalentEckartCore(1000.,np.sqrt(2000*K),K/2)
    slope=1.002*2*core.depth_cm*core.alpha/(3*np.sqrt(3))
    s=np.linspace(-4.,4.,1001)
    p=SCTPath(s,1200-slope*abs(s),np.ones(len(s)),np.ones(len(s)),
              np.zeros(len(s)),'harmonic_transverse_ground_state','near-tangent','curvilinear_surface')
    with pytest.raises(ValueError,match='no C1'):C1PathContinuation(p,core)
    model=C1PathContinuation(p,core,contact_tolerance_cm=10.)
    assert model.potential(0.)==pytest.approx(core.A_cm)
    for join in model.joins:
        assert join['number_of_intersections']==0
        assert join['slope_mismatch_energy_scale_cm']<=10.
        for x in [join['core_x'],join['bridge_outer_x']]:
            eps=1e-6
            left=(model.potential(x)-model.potential(x-eps))/eps
            right=(model.potential(x+eps)-model.potential(x))/eps
            assert left==pytest.approx(right,abs=.002)
        samples=np.linspace(join['core_x'],join['bridge_outer_x'],101)
        assert np.all(np.diff(model.potential(samples))<0)
    np.testing.assert_allclose(model.potential([-.01,0.,.01]),core.potential(np.array([-.01,0.,.01])))
    assert model.action(500.,order=24)==pytest.approx(model.action(500.,order=48),abs=1e-8)


def test_contact_tolerance_does_not_force_a_physically_distant_join():
    K=kinetic_scale_cm();core=ActionEquivalentEckartCore(1000.,np.sqrt(2000*K),K/2)
    from dataclasses import replace
    path=toy_path();s=path.arc_bohr_sqrt_amu
    path=replace(path,adiabatic_potential_cm=1200/np.cosh(1.4*s)**2)
    with pytest.raises(ValueError,match='no C1'):
        C1PathContinuation(path,core,contact_tolerance_cm=10.)


def test_close_intersection_pair_is_found_without_an_energy_search_grid():
    K=kinetic_scale_cm();core=ActionEquivalentEckartCore(1000.,np.sqrt(2000*K),K/2)
    slope=(1-1e-8)*2*core.depth_cm*core.alpha/(3*np.sqrt(3))
    s=np.linspace(-4.,4.,1001)
    p=SCTPath(s,1200-slope*abs(s),np.ones(len(s)),np.ones(len(s)),
              np.zeros(len(s)),'harmonic_transverse_ground_state','close-pair','curvilinear_surface')
    model=C1PathContinuation(p,core,join_samples=3)
    for join in model.joins:
        roots=join['candidates']
        assert len(roots)==2
        assert 0<abs(roots[0]['energy_cm']-roots[1]['energy_cm'])<.2
        assert join['energy_cm']==max(c['energy_cm'] for c in roots)
        assert max(abs(c['slope_residual']) for c in roots)<1e-7
    with pytest.raises(ValueError,match='ambiguous'):
        C1PathContinuation(p,core,join_policy='unique')
