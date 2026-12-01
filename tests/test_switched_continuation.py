"""Functional controls for the practical SCTST/SCT switching rule."""
from dataclasses import replace
import numpy as np
import pytest

from matrix_kinetics.advanced_tunneling import SCTPath
from matrix_kinetics.path_continuation import ActionEquivalentEckartCore
from matrix_kinetics.switched_continuation import (
    SwitchedPathContinuation, quintic_switch, switched_action_densities)


def path():
    x = np.linspace(-5., 5., 501)
    return SCTPath(x, 1200/np.cosh(x)**2, np.ones(len(x)),
                   np.ones(len(x)), np.zeros(len(x)),
                   'harmonic_transverse_ground_state', 'analytic-test',
                   'curvilinear_surface')


def test_switch_limits_and_monotonicity():
    t = np.linspace(-1., 2., 1001)
    w = quintic_switch(t)
    assert np.all(np.diff(w) >= -1e-15)
    assert np.all(w[t <= 0] == 0)
    assert np.all(w[t >= 1] == 1)
    assert quintic_switch(.5) == pytest.approx(.5)


@pytest.mark.parametrize('B', [216.5, 1200.])
@pytest.mark.parametrize('rho', [1., 1.5])
def test_no_tangency_required_and_core_tail_preserved(B, rho):
    core = ActionEquivalentEckartCore(1000., B, 301., rho)
    m = SwitchedPathContinuation(path(), core)
    inner = min(w[0] for w in m.windows)
    points = np.linspace(-inner, inner, 31)
    np.testing.assert_allclose(m.potential(points), core.potential(points), atol=1e-12)
    for side, (a, b) in zip([-1, 1], m.windows):
        points = np.linspace(side*b, m.x[0 if side < 0 else -1], 51)
        np.testing.assert_array_equal(m.potential(points), m.source(points))
        # The interpolated source is C1. The switch itself has vanishing
        # first and second derivatives at both boundaries.
        for radius in [a, b]:
            x = side*radius
            h = 1e-5
            left = (m.potential(x)-m.potential(x-h))/h
            right = (m.potential(x+h)-m.potential(x))/h
            assert abs(left-right) < .2


def test_identical_models_are_exactly_unchanged():
    core = ActionEquivalentEckartCore(1000., 1200., 301.)
    p = path()
    p = replace(p, adiabatic_potential_cm=core.potential(p.arc_bohr_sqrt_amu))
    m = SwitchedPathContinuation(p, core)
    np.testing.assert_allclose(m.potential(m.x), p.adiabatic_potential_cm, atol=1e-10)


def test_short_path_caps_windows_without_touching_endpoints():
    p = path()
    p = replace(p, arc_bohr_sqrt_amu=p.arc_bohr_sqrt_amu*.001)
    m = SwitchedPathContinuation(p, ActionEquivalentEckartCore(1000., 216.5, 301.))
    for side, (a, b) in zip([-1, 1], m.windows):
        assert 0 < a < b < abs(m.x[0 if side < 0 else -1])
    np.testing.assert_array_equal(m.potential(m.x[[0, -1]]), p.adiabatic_potential_cm[[0, -1]])
    with pytest.raises(ValueError, match='inside'):
        m.potential([m.x[-1]+1])


@pytest.mark.parametrize('inner,outer', [(0,.8), (.8,.1), (.1,1.)])
def test_invalid_switch_settings(inner, outer):
    with pytest.raises(ValueError, match='drop'):
        SwitchedPathContinuation(path(), ActionEquivalentEckartCore(1000., 1200., 301.),
                                 inner_drop_fraction=inner, outer_drop_fraction=outer)


def test_invalid_central_source_cannot_contaminate_the_continuation():
    p = path()
    valid = abs(p.arc_bohr_sqrt_amu) >= .5
    controls = dict(source_valid_mask=valid,
                    side_windows=((.6, 1.4), (.6, 1.4)))
    core = ActionEquivalentEckartCore(1000., 1200., 301.)
    baseline = SwitchedPathContinuation(p, core, **controls)
    v = p.adiabatic_potential_cm.copy()
    v[~valid] = 1e8*np.cos(np.arange(np.count_nonzero(~valid)))
    perturbed = replace(p, adiabatic_potential_cm=v,
                        allow_subbarrier_extrema=True)
    changed = SwitchedPathContinuation(perturbed, core, **controls)
    x = np.linspace(baseline.x[0], baseline.x[-1], 4001)
    np.testing.assert_array_equal(baseline.potential(x), changed.potential(x))
    assert np.all(np.isfinite(changed.potential(x)))
    assert np.isnan(changed.source(0.))
    assert changed.potential(0.) == pytest.approx(core.potential(0.))
    outside = abs(x) >= 1.4
    np.testing.assert_array_equal(changed.potential(x[outside]),
                                  changed.source(x[outside]))
    assert changed.metadata()['excluded_source_nodes'] == sum(~valid)


def test_missing_overlap_and_tail_holes_are_rejected():
    p = path()
    core = ActionEquivalentEckartCore(1000., 1200., 301.)
    valid = abs(p.arc_bohr_sqrt_amu) >= .5
    with pytest.raises(ValueError, match='inner switch'):
        SwitchedPathContinuation(p, core, source_valid_mask=valid,
                                  side_windows=((.4, 1.4), (.6, 1.4)))
    valid[3] = False
    with pytest.raises(ValueError, match='contiguous'):
        SwitchedPathContinuation(p, core, source_valid_mask=valid,
                                  side_windows=((.6, 1.4), (.6, 1.4)))


def test_masked_continuation_preserves_energy_origin_and_boundary_slopes():
    p = path()
    valid = abs(p.arc_bohr_sqrt_amu) >= .5
    controls = dict(source_valid_mask=valid, side_windows=((.6, 1.4), (.6, 1.4)))
    core = ActionEquivalentEckartCore(1000., 1200., 301.)
    joined = SwitchedPathContinuation(p, core, **controls)
    shift = 173.25
    shifted = SwitchedPathContinuation(
        replace(p, adiabatic_potential_cm=p.adiabatic_potential_cm+shift),
        replace(core, A_cm=core.A_cm+shift), **controls)
    grid = np.linspace(joined.x[0], joined.x[-1], 3001)
    np.testing.assert_allclose(shifted.potential(grid)-joined.potential(grid), shift,
                               rtol=0., atol=1e-12)
    for side, (inner, outer) in zip((-1, 1), joined.windows):
        for radius in (inner, outer):
            x = side*radius; h = 1e-6
            left = (joined.potential(x)-joined.potential(x-h))/h
            right = (joined.potential(x+h)-joined.potential(x))/h
            assert abs(left-right) < .02


def test_one_sided_exclusion_keeps_scalar_evaluations_finite():
    p = path()
    valid = p.arc_bohr_sqrt_amu <= -.5
    valid |= p.arc_bohr_sqrt_amu >= 0.
    core = ActionEquivalentEckartCore(1000., 1200., 301.)
    joined = SwitchedPathContinuation(p, core, source_valid_mask=valid,
                                     side_windows=((.6, 1.4), (.2, 1.4)))
    for x in (-.8, -.4, 0., .1, .5):
        assert np.isfinite(joined.potential(x))
    assert joined.potential(0.) == pytest.approx(core.potential(0.))


@pytest.mark.parametrize('windows', [((0., 1.), (.5, 1.)),
    ((1., .5), (.5, 1.)), ((.5, 6.), (.5, 1.)), ((.5, 1.),)])
def test_invalid_explicit_windows(windows):
    with pytest.raises(ValueError, match='side windows'):
        SwitchedPathContinuation(path(), ActionEquivalentEckartCore(1000., 1200., 301.),
                                  side_windows=windows)


def test_finite_support_thermal_kernel_against_independent_parabolic_integral():
    import sys
    from pathlib import Path
    from scipy.integrate import quad
    from scipy.special import expit
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'benchmarks/clary_tunneling'))
    from qualify_hch4_switch import thermal_flux
    x = np.linspace(-6., 6., 401)
    v = 20.-x*x/2
    nodes, weights = np.polynomial.legendre.leggauss(192)
    beta = np.array([.1, .2])
    result = thermal_flux(x, v, (nodes+1)/2, weights/2, beta, 2., .2)
    expected = np.array([quad(lambda e: expit(2*np.pi*.2/np.sqrt(2)*(e-20))*
        np.exp(-b*(e-2)), 2., 38., epsabs=1e-11)[0]+
        np.exp(-b*36)/b for b in beta])
    np.testing.assert_allclose(result, expected, rtol=1e-4)
    shifted = thermal_flux(x, v+37, (nodes+1)/2, weights/2, beta, 39., .2)
    np.testing.assert_allclose(result, shifted, rtol=1e-13)


@pytest.mark.parametrize('energy', [-10., 0., 25., 100., 300.])
def test_exact_energy_identity_with_different_turning_points(energy):
    source = np.array([0., 40., 160., 35., 0.])
    core = np.array([-30., 20., 180., 100., -40.])
    weight = np.array([0., .3, 1., .7, 0.])
    terms = switched_action_densities(source, core, weight, energy)
    np.testing.assert_allclose(terms[0]+terms[1]-terms[2]+terms[3],
                               terms[4], rtol=2e-15, atol=2e-15)
    # The nonlinear term is needed even though the potential is a linear blend.
    if energy == 25.:
        assert np.max(abs(terms[3])) > .01


@pytest.mark.parametrize('weight', [0., 1.])
def test_action_identity_has_exact_pure_model_limits(weight):
    source = np.linspace(-20., 200., 51)
    core = source[::-1]+17.
    terms = switched_action_densities(source, core, weight, 60.)
    assert np.max(abs(terms[3])) < 1e-14
    expected = switched_action_densities(source if weight == 0 else core,
                                         core, 0., 60.)[0]
    np.testing.assert_allclose(terms[4], expected, atol=1e-14)


def test_equal_models_and_shared_turning_points_need_no_energy_weight():
    v = np.linspace(-10., 100., 51)
    w = np.linspace(0., 1., 51)
    terms = switched_action_densities(v, v, w, 40.)
    np.testing.assert_allclose(terms[1], terms[2], atol=0.)
    np.testing.assert_allclose(terms[3], 0., atol=2e-15)


def test_equal_complete_actions_with_different_shapes_are_not_singular():
    # Equal unweighted action sums do not imply equal spatial contributions.
    source = np.array([100., 0., 100., 0.])
    core = source[::-1]
    weight = np.array([1., 0., 1., 0.])
    terms = switched_action_densities(source, core, weight, 20.)
    assert terms[0].sum() == pytest.approx(
        switched_action_densities(core, source, weight, 20.)[0].sum())
    assert np.all(np.isfinite(terms))
    assert (terms[0]+terms[1]-terms[2]+terms[3]).sum() == pytest.approx(0.)


@pytest.mark.parametrize('rho', [1., 1.5])
def test_integrated_action_identity_matches_independent_scalar_quadrature(rho):
    from scipy.integrate import quad
    from matrix_kinetics.advanced_tunneling import kinetic_scale_cm
    m = SwitchedPathContinuation(path(), ActionEquivalentEckartCore(1200., 1000., 200., rho))
    energy = 350.
    result = m.action_components(energy, epsabs=1e-9)
    direct = quad(lambda x: np.sqrt(max(0., 2*(float(m.potential(x))-energy)
                                         /kinetic_scale_cm())),
                  m.x[0], m.x[-1], points=m.x[1:-1],
                  epsabs=1e-9, epsrel=1e-9, limit=3000)[0]
    assert result['matched_action'] == pytest.approx(direct, abs=2e-8)
    assert abs(result['identity_residual']) < 1e-12
    assert abs(result['nonlinear_action']) > 1e-5
    # A shared energy origin and the variable-mass coordinate are unchanged.
    p = path()
    p = replace(p, effective_mass_ratio=.7+.2*np.cos(p.arc_bohr_sqrt_amu)**2)
    m = SwitchedPathContinuation(p, m.core)
    before = m.action_components(energy)
    shift = 175.
    shifted = SwitchedPathContinuation(
        replace(p, adiabatic_potential_cm=p.adiabatic_potential_cm+shift),
        replace(m.core, A_cm=m.core.A_cm+shift)).action_components(energy+shift)
    assert before['matched_action'] == pytest.approx(shifted['matched_action'], abs=2e-10)


def test_disconnected_forbidden_regions_have_the_same_action_identity():
    p = path()
    x = p.arc_bohr_sqrt_amu
    p = replace(p, adiabatic_potential_cm=1000*np.exp(-4*(x-2)**2)
                +1000*np.exp(-4*(x+2)**2), allow_subbarrier_extrema=True)
    m = SwitchedPathContinuation(p, ActionEquivalentEckartCore(1200., 1000., 200.))
    result = m.action_components(400.)
    assert result['matched_action'] > 0.
    assert abs(result['identity_residual']) < 1e-12


def test_global_action_subtraction_rejects_an_unavailable_central_source():
    p = path()
    m = SwitchedPathContinuation(p, ActionEquivalentEckartCore(1000., 1200., 301.),
        source_valid_mask=abs(p.arc_bohr_sqrt_amu) >= .5,
        side_windows=((.6, 1.4), (.6, 1.4)))
    with pytest.raises(ValueError, match='complete source'):
        m.action_components(300.)


@pytest.mark.parametrize('weight', [-.1, 1.1, np.nan])
def test_action_decomposition_rejects_invalid_weights(weight):
    with pytest.raises(ValueError, match='finite inputs'):
        switched_action_densities(100., 200., weight, 20.)
