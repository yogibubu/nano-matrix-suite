"""Independent action, local-field and continuation controls for constrained cores."""
import numpy as np
import pytest
from scipy.integrate import quad
from matrix_kinetics.reaction_path_core import ReactionAsymmetricCore,PathLengthShearedCore
from matrix_kinetics.advanced_tunneling import SCTPath,kinetic_scale_cm
from matrix_kinetics.switched_continuation import SwitchedPathContinuation


@pytest.mark.parametrize('A,B,C',[(5.e4, .02, 400.), (1.e8, 1., 500.), (14000., 1250., 300.)])
def test_fractional_windows_do_not_subtract_large_absolute_energies(A,B,C):
    from matrix_kinetics.path_continuation import ActionEquivalentEckartCore
    symmetric=ActionEquivalentEckartCore(A,B,C)
    base=ReactionAsymmetricCore(A,B,C,reaction_energy_cm=-419.)
    shear=PathLengthShearedCore(base,left_length=2.,right_length=3.)
    for core in (symmetric,base,shear):
        for side in (-1,1):
            inner=core.turning_point_at_drop(.1,side)
            outer=core.turning_point_at_drop(.8,side)
            assert side*outer>side*inner>0
    for side in (-1,1):
        shear.turning_point_at_drop(.8,side)
        # The absolute-energy interface has only the accuracy representable
        # by its input subtraction; it must accept its own endpoint energy.
        assert np.isfinite(shear.turning_point(A-.8*shear.depth_cm,side))


@pytest.mark.parametrize('kind',['symmetric','energy','geometry'])
@pytest.mark.parametrize('shift',[0.,75.,5000.])
def test_prepared_core_matches_fresh_channel_operator(kind,shift):
    from dataclasses import replace
    from matrix_kinetics.path_continuation import ActionEquivalentEckartCore
    x=np.linspace(-3.,4.,141)
    p=SCTPath(x,16000.+2000./np.cosh(x)**2,np.ones(len(x)),np.ones(len(x)),
              np.zeros(len(x)),'test','test','curvilinear_surface',True)
    def core(A):
        if kind=='symmetric':return ActionEquivalentEckartCore(A,1250.,300.)
        c=ReactionAsymmetricCore(A,1250.,300.,reaction_energy_cm=-419.)
        return c if kind=='energy' else PathLengthShearedCore(c,left_length=3.,right_length=4.)
    original=SwitchedPathContinuation(p,core(18000.))
    grid=np.unique(np.r_[x,-np.array(original.windows[0]),original.windows[1]])
    prepared=original.prepare_potential(grid)
    values=p.adiabatic_potential_cm+shift*(1+.1*np.sin(x))
    fresh=SwitchedPathContinuation(replace(p,adiabatic_potential_cm=values),core(18000.+shift))
    np.testing.assert_allclose(prepared.evaluate(values,core_energy_shift_cm=shift),
                               fresh.potential(grid),atol=2e-9,rtol=0.)
    np.testing.assert_array_equal(prepared.core_weight,original.core_weight(grid))
    with pytest.raises(ValueError):prepared.evaluate(values[:-1])
    with pytest.raises(ValueError):prepared.combine_source_samples(np.full(len(grid),np.nan))


@pytest.mark.parametrize('mass',[1.,.25,.73])
@pytest.mark.parametrize('center',[0.,.137])
def test_constant_mass_coordinate_preserves_exact_affine_geometry(mass,center):
    from matrix_kinetics.quartic_path_core import constant_mass_coordinate
    arc=np.linspace(-3.,4.,141)
    path=SCTPath(arc,18000.-1000.*arc**2,np.full(len(arc),mass),np.ones(len(arc)),
        np.zeros(len(arc)),'test','constant-metric','curvilinear_surface',True)
    coordinate=constant_mass_coordinate(path,center_arc=center)
    # Unit mass must preserve every supplied node, including both closed ends;
    # a constant non-unit metric is the exact affine change of arc length.
    np.testing.assert_array_equal(coordinate,(arc-center)*np.sqrt(mass))


def test_variable_mass_coordinate_still_integrates_the_supplied_metric():
    from matrix_kinetics.quartic_path_core import constant_mass_coordinate
    arc=np.linspace(-3.,4.,141);mass=.7+.02*arc
    path=SCTPath(arc,18000.-1000.*arc**2,mass,np.ones(len(arc)),np.zeros(len(arc)),
        'test','linear-metric','curvilinear_surface',True)
    coordinate=constant_mass_coordinate(path)
    exact=2/(3*.02)*((.7+.02*arc)**1.5-.7**1.5)
    np.testing.assert_allclose(coordinate,exact,atol=5e-14,rtol=1e-14)


def test_prepared_and_fresh_operators_reject_even_adjacent_outside_points():
    from matrix_kinetics.path_continuation import ActionEquivalentEckartCore
    arc=np.linspace(-3.,4.,141)
    path=SCTPath(arc,16000.+2000./np.cosh(arc)**2,np.ones(len(arc)),np.ones(len(arc)),
        np.zeros(len(arc)),'test','closed-support','curvilinear_surface',True)
    model=SwitchedPathContinuation(path,ActionEquivalentEckartCore(18000.,1250.,300.))
    outside=np.array([np.nextafter(model.x[0],-np.inf),np.nextafter(model.x[-1],np.inf)])
    with pytest.raises(ValueError,match='inside the supplied path'):
        model.potential(outside)
    with pytest.raises(ValueError,match='within source support'):
        model.prepare_potential(outside)


def test_finite_source_preserves_derivatives_roots_and_domain():
    from scipy.interpolate import PchipInterpolator
    from matrix_kinetics.path_continuation import _FinitePathSource
    source=_FinitePathSource(PchipInterpolator([-1.,0.,1.],[1.,0.,1.],extrapolate=False),[1.,1.])
    points=np.linspace(-1.,1.,31)
    np.testing.assert_allclose(source(points),points**2,atol=1e-15,rtol=0.)
    np.testing.assert_allclose(source.derivative()(points),2*points,atol=1e-15,rtol=0.)
    np.testing.assert_allclose(source.solve(.25,extrapolate=False),[-.5,.5],atol=1e-15,rtol=0.)
    np.testing.assert_array_equal(source([-1.,1.]),[1.,1.])
    assert np.all(np.isnan(source([np.nextafter(-1.,-np.inf),np.nextafter(1.,np.inf)])))


@pytest.mark.parametrize('delta',[-1200.,-121.,0.,121.,1200.])
def test_reaction_energy_and_turning_inversion(delta):
    c=ReactionAsymmetricCore(14000.,1250.,300.,reaction_energy_cm=delta)
    left=c.A_cm-c.depth_cm*(1 if c.orientation==1 else c.rho**2)
    right=c.A_cm-c.depth_cm*(c.rho**2 if c.orientation==1 else 1)
    assert right-left==pytest.approx(delta,abs=1e-9)
    for d in [.001,.1,.8]:
        E=c.A_cm-d*c.depth_cm
        for side in [-1,1]:
            x=c.turning_point(E,side)
            assert np.sign(x)==side
            assert float(c.potential(x))==pytest.approx(E,abs=1e-9)


@pytest.mark.parametrize('delta',[-121.,121.])
@pytest.mark.parametrize('lengths',[(3.,2.),(2.,3.),(1.,1.)])
def test_shear_action_width_local_field_and_monotonicity(delta,lengths):
    c=ReactionAsymmetricCore(14000.,1250.,300.,reaction_energy_cm=delta)
    m=PathLengthShearedCore(c,left_length=lengths[0],right_length=lengths[1])
    y=np.linspace(0.,np.sqrt(.8),1001)
    l,r=m._branches(y);dl,dr=m._branch_derivatives(y)
    assert np.all(dl<0) and np.all(dr>0)
    assert np.all(np.diff(l)<0) and np.all(np.diff(r)>0)
    np.testing.assert_allclose(r-l,c._branches(y)[1]-c._branches(y)[0],atol=1e-12)
    x=np.linspace(c.turning_point(c.A_cm-.09*c.depth_cm,-1),c.turning_point(c.A_cm-.09*c.depth_cm,1),51)
    np.testing.assert_allclose(m.potential(x),c.potential(x),atol=1e-9)
    for drop in [.02,.4,.79]:
        E=c.A_cm-drop*c.depth_cm
        ls,rs=m.turning_point(E,-1),m.turning_point(E,1)
        np.testing.assert_allclose(m.potential(np.array([ls,rs])),E,atol=1e-8)
        lc,rc=c.turning_point(E,-1),c.turning_point(E,1)
        scale=np.sqrt(2/kinetic_scale_cm())
        original=quad(lambda z:scale*np.sqrt(max(float(c.potential(z))-E,0)),lc,rc,epsabs=1e-9)[0]
        sheared=quad(lambda z:scale*np.sqrt(max(float(m.potential(z))-E,0)),ls,rs,points=[0.],epsabs=1e-9)[0]
        assert sheared==pytest.approx(original,rel=1e-8,abs=1e-9)


def test_sheared_continuation_leaves_tails_and_action_identity():
    x=np.linspace(-4.,3.,141)
    p=SCTPath(x,14000-4000*np.tanh(x)**2,np.ones(len(x)),np.ones(len(x)),np.zeros(len(x)),
              'harmonic_transverse_ground_state','test','curvilinear_surface')
    c=ReactionAsymmetricCore(14000.,1250.,300.,reaction_energy_cm=-121.)
    c=PathLengthShearedCore(c,left_length=4.,right_length=3.)
    m=SwitchedPathContinuation(p,c)
    for side,(_,outer) in zip([-1,1],m.windows):
        z=np.linspace(side*outer,m.x[0 if side<0 else -1],20)
        np.testing.assert_array_equal(m.potential(z),m.source(z))
    for E in [11000.,13500.]:
        a=m.action_components(E,epsabs=1e-7,epsrel=1e-7)
        assert abs(a['identity_residual'])<1e-9


@pytest.mark.parametrize('lengths',[(0,1),(-1,1),(np.nan,1),(1,np.inf)])
def test_bad_lengths_rejected(lengths):
    c=ReactionAsymmetricCore(14000.,1250.,300.,reaction_energy_cm=-121.)
    with pytest.raises(ValueError):PathLengthShearedCore(c,left_length=lengths[0],right_length=lengths[1])


def test_equal_energy_path_allocation_and_local_action():
    x=np.linspace(-4.,3.,401)
    V=14000-4000*np.tanh(x+.15*x*x/(1+x*x))**2
    path=SCTPath(x,V,np.ones(len(x)),np.ones(len(x)),np.zeros(len(x)),
        'harmonic_transverse_ground_state','test','curvilinear_surface')
    core=ReactionAsymmetricCore(14000.,1250.,300.,reaction_energy_cm=-121.)
    m=PathLengthShearedCore.from_reaction_path(core,path)
    y=np.linspace(0.,np.sqrt(.8),1001)
    dl,dr=m._branch_derivatives(y)
    assert np.all(dl<0) and np.all(dr>0)
    l,r=m._branches(y);lc,rc=core._branches(y)
    np.testing.assert_allclose(r-l,rc-lc,atol=1e-12)
    q=PathLengthShearedCore.from_reaction_path(core,path,geometry_nodes=129)
    E=core.A_cm-.7*core.depth_cm
    for side in [-1,1]:
        z=m.turning_point(E,side)
        assert float(m.potential(z))==pytest.approx(E,abs=1e-8)
        assert abs(q.turning_point(E,side)-z)<1e-4
    assert m.metadata()['allocation']=='equal-source-energy IRC inverse slopes'


def test_reflected_path_and_reaction_energy_give_reflected_core():
    x=np.linspace(-4.,3.,401)
    V=14000-4000*np.tanh(x+.15*x*x/(1+x*x))**2
    p=SCTPath(x,V,np.ones(len(x)),np.ones(len(x)),np.zeros(len(x)),
        'harmonic_transverse_ground_state','test','curvilinear_surface')
    mirror=SCTPath(-x[::-1],V[::-1],np.ones(len(x)),np.ones(len(x)),np.zeros(len(x)),
        'harmonic_transverse_ground_state','test','curvilinear_surface')
    a=PathLengthShearedCore.from_reaction_path(ReactionAsymmetricCore(14000.,1250.,300.,reaction_energy_cm=-121.),p)
    b=PathLengthShearedCore.from_reaction_path(ReactionAsymmetricCore(14000.,1250.,300.,reaction_energy_cm=121.),mirror)
    for drop in [.01,.4,.79]:
        E=14000-drop*a.depth_cm
        for side in [-1,1]:
            assert a.turning_point(E,side)==pytest.approx(-b.turning_point(E,-side),abs=1e-10)
