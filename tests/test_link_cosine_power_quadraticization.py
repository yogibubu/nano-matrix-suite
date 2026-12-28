"""Physical angular models and complete quadraticized-RFO dispatch checks."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from matrix_link.quadraticized_coordinates import (
    COSINE, LINEAR, CosinePowerPotential, QuadraticizedCoordinateMap,
    ProjectedQuadraticizedCoordinateMap,
)


def cosine_map(reference):
    return QuadraticizedCoordinateMap((COSINE,), np.ones(1), np.full(1, np.nan),
                                      reference_angles=np.array([reference]))


@pytest.mark.parametrize('reference', [0.4, 1.8, -0.8, 4.1, -4.1, 7.0])
def test_cosine_square_is_exactly_quadratic_and_inverse_keeps_branch(reference):
    mapping = cosine_map(reference)
    potential = CosinePowerPotential(reference, (2.3,))
    for step in [-0.12, 0.0, 0.16]:
        u = mapping.forward([step])
        recovered, factor = mapping.inverse(u)
        np.testing.assert_allclose(recovered, [step], atol=2e-14)
        assert factor == 1.0
        expected = 2.3 * (math.cos(reference + step) - math.cos(reference))**2
        assert potential.evaluate(reference + step)[0] == pytest.approx(expected, abs=1e-14)
        assert 2.3 * math.sin(reference)**2 * u[0]**2 == pytest.approx(expected, abs=1e-14)
    value, gradient, curvature = potential.evaluate(reference)
    assert value == gradient == 0.0
    assert curvature == pytest.approx(4.6 * math.sin(reference)**2)


def test_potential_higher_terms_are_powers_of_cosine_not_multiple_angle_cosines():
    reference, angle = 1.1, 1.4
    model = CosinePowerPotential(reference, (2.0, -0.7, 0.3))
    z = math.cos(angle) - math.cos(reference)
    value, gradient, curvature = model.evaluate(angle)
    assert value == pytest.approx(2*z*z - .7*z**3 + .3*z**4)
    h = 2e-5
    plus = model.evaluate(angle+h)
    minus = model.evaluate(angle-h)
    assert gradient == pytest.approx((plus[0]-minus[0])/(2*h), rel=2e-8)
    assert curvature == pytest.approx((plus[1]-minus[1])/(2*h), rel=2e-8)


@pytest.mark.parametrize('reference', [0., math.pi, -math.pi, 2*math.pi])
def test_rank_deficient_cosine_is_rejected(reference):
    with pytest.raises(ValueError, match='loses rank'):
        cosine_map(reference)


def test_inverse_shrinks_entire_step_and_never_crosses_turning_point():
    components = QuadraticizedCoordinateMap((COSINE, LINEAR), np.ones(2), np.full(2, np.nan),
                                            reference_angles=np.array([1.2, np.nan]))
    requested = np.array([4.0, -0.4])
    step, factor = components.inverse(requested)
    assert 0 < factor < 1
    np.testing.assert_allclose(components.forward(step), factor*requested, atol=1e-12)
    with pytest.raises(ValueError, match='turning point'):
        components.forward([-1.3, 0])


def test_nonstationary_force_connection_matches_independent_inverse_energy():
    reference = 1.1
    mapping = cosine_map(reference)
    g, k = .37, 1.8
    h = 1e-4
    def energy(u):
        angle = math.acos(math.cos(reference)-u*math.sin(reference))
        s = angle-reference
        return g*s+.5*k*s*s
    numerical = (energy(h)+energy(-h)-2*energy(0))/h**2
    actual = mapping.hessian_at_origin([g], np.array([[k]]))[0,0]
    assert actual == pytest.approx(k-g/math.tan(reference))
    assert actual == pytest.approx(numerical, abs=3e-8)
    step = .13
    derivative = math.sin(reference)/math.sin(reference+step)
    assert mapping.covector_to_transformed([step], [g])[0] == pytest.approx(g*derivative)


def test_projected_cosine_connection_and_inverse_are_covariant():
    references = np.array([.8, 1.3, -1.0])
    components = QuadraticizedCoordinateMap((COSINE,)*3, np.ones(3), np.full(3,np.nan),
                                            reference_angles=references)
    transform = np.array([[1.,.2],[.3,.9],[-.4,.6]])
    mapping = ProjectedQuadraticizedCoordinateMap(components, transform)
    step = np.array([.06,-.04])
    recovered, factor = mapping.inverse(mapping.forward(step))
    np.testing.assert_allclose(recovered, step, atol=1e-10)
    assert factor == 1.
    gradient = np.array([.2,-.3])
    hessian = np.array([[1.8,.1],[.1,2.4]])
    transformed = mapping.hessian_at_origin(gradient,hessian)
    def energy(u):
        s, _ = mapping.inverse(u)
        return gradient@s+.5*s@hessian@s
    h = 3e-4
    numerical = np.zeros((2,2))
    for i in range(2):
        ei = np.eye(2)[i]*h
        numerical[i,i] = (energy(ei)+energy(-ei)-2*energy(np.zeros(2)))/h**2
        for j in range(i):
            ej = np.eye(2)[j]*h
            numerical[i,j] = numerical[j,i] = (energy(ei+ej)-energy(ei-ej)-energy(-ei+ej)+energy(-ei-ej))/(4*h*h)
    np.testing.assert_allclose(transformed,numerical,atol=2e-7)


def selector_service(primitives, gics, xyz, combinations=None, projection=None):
    from matrix_smith.numerics import _analytic_b_row
    n = len(gics)
    combinations = np.eye(n) if combinations is None else combinations
    def tangent(at, **kwargs):
        b = np.vstack([_analytic_b_row(p, at) for p in primitives])
        return np.linalg.pinv(combinations@b)
    return SimpleNamespace(
        coordinate_model=SimpleNamespace(kind='sonic',labels=tuple(range(n if projection is None else projection.shape[1])),
                                        sonic_labels=tuple(range(n)),sonic_from_coordinates=projection),
        _sonic_definition=SimpleNamespace(point_group='C2V',primitives=primitives,gics=gics),
        _sonic_coordinate_indices=tuple(range(n)),_sonic_periodic_periods={},_sonic_periodic_gic_components={},
        gdv_internal_coordinate_scales=lambda: np.ones(n),
        gdv_backtransform_coordinate_scales=lambda count: np.ones(count),
        reference_coordinates=xyz,_sonic_cartesian_from_q=tangent,
    )


def select(service, **kwargs):
    from matrix_link.optimizer import _build_quadraticized_coordinate_map, OptimizerSettings
    return _build_quadraticized_coordinate_map(service, OptimizerSettings(step_model='quadraticized_rfo'),**kwargs)


def test_selector_keeps_symmetric_and_antisymmetric_bend_salcs_linear():
    from matrix_smith.models import GICPrimitive, FrozenGIC
    xyz = np.array([[0.,0.,0.],[1.,0.,0.],[.2,1.,0.],[-.1,.3,1.]])
    primitives = tuple(GICPrimitive(f'P{i}',f'P{i}','BEND','A',atoms)
                       for i,atoms in enumerate([(2,1,3),(2,1,4)]))
    c = np.array([[1.,1.],[1.,-1.]])/math.sqrt(2)
    gics = tuple(FrozenGIC(f'G{i}',f'G{i}','BEND',irrep,'P0','',tuple(zip(('P0','P1'),row)))
                 for i,(irrep,row) in enumerate(zip(('A1','B1'),c)))
    service = selector_service(primitives,gics,xyz,c)
    mapping = select(service)
    assert mapping.kinds == (LINEAR, LINEAR)
    step = np.array([.03,-.02])
    np.testing.assert_array_equal(mapping.forward(step),step)
    recovered,factor = mapping.inverse(step)
    np.testing.assert_array_equal(recovered,step)
    assert factor == 1.
    projected = selector_service(primitives,gics,xyz,c,projection=np.array([[1.],[.3]]))
    mapping = select(projected)
    assert mapping.size == 1
    np.testing.assert_allclose(mapping.forward([.04]),[.04],atol=1e-14)


@pytest.mark.parametrize('chart,expression', [('PRINCIPAL','D(1,2,3,4)'),
    ('PERIODIC_CONTINUATION','ATAN2(SIN(D1),COS(D1))')])
def test_selector_uses_cosine_powers_for_dihedrals_including_continuation(chart,expression):
    from matrix_smith.models import GICPrimitive,FrozenGIC
    xyz = np.array([[0.,1.,0.],[0.,0.,0.],[1.,0.,0.],[1.,.3,1.]])
    primitive = GICPrimitive('P','P','TORSION','D',(1,2,3,4),chart=chart,chart_reference_radian=1.)
    gic = FrozenGIC('G','G','TORSION','A1','P',expression)
    service = selector_service((primitive,),(gic,),xyz)
    assert select(service).components.kinds == (COSINE,)
    planar = xyz.copy(); planar[3,2]=0.
    mapping = select(service, coordinates_angstrom=planar)
    assert mapping.components.kinds == ("planar_cosine_linear",)
    assert mapping.model_metadata["planar_dihedral_ids"] == ["P"]
    for sign in (-1, 1):
        angle_step = np.array([sign * 0.3])
        image = mapping.forward(angle_step)
        recovered, factor = mapping.inverse(image)
        assert factor == 1
        np.testing.assert_allclose(recovered, angle_step, atol=1e-10)


def test_selector_does_not_apply_cosine_twice():
    from matrix_smith.models import GICPrimitive,FrozenGIC
    xyz = np.array([[0.,0.,0.],[1.,0.,0.],[.2,1.,0.]])
    primitive=GICPrimitive('P','P','BEND','A',(2,1,3))
    gic=FrozenGIC('G','G','COSINE_BEND','A1','P','COS(A(2,1,3))-0.2')
    assert select(selector_service((primitive,),(gic,),xyz)).kinds == (LINEAR,)


def test_gdiis_drops_history_outside_current_cosine_branch():
    from matrix_link.optimizer import _quadraticized_gdiis_history
    mapping=cosine_map(.7)
    history=[(np.array([-1.]),3.,np.array([.2])),(np.array([.1]),2.,np.array([.1])),
             (np.array([0.]),1.,np.array([.05]))]
    transported=_quadraticized_gdiis_history(mapping,history,np.zeros(1))
    assert len(transported)==2
    assert transported[-1][1]==1.


@pytest.mark.parametrize('stationary_point',['minimum','transition_state'])
def test_real_water_sonic_service_keeps_the_valence_angle_linear(tmp_path,stationary_point):
    from matrix_chem import preprocess_to_enriched_xyz,write_validation_section
    from matrix_smith import write_gicforge_build_sections
    from matrix_link import coordinate_model_from_xyzin,OptimizerSettings
    from matrix_link.optimizer import GeometryEvaluationService,_build_quadraticized_coordinate_map
    xyz=tmp_path/'water.xyz'; xyzin=tmp_path/'water.xyzin'
    xyz.write_text('3\nwater angular chart\nO 0.0 0.0 0.0\nH .76 .0 .59\nH -.76 .0 .59\n')
    preprocess_to_enriched_xyz(xyz,xyzin)
    write_validation_section(xyzin)
    write_gicforge_build_sections(xyzin,symmetrize=True)
    model=coordinate_model_from_xyzin(xyzin,kind='sonic',task_regime=stationary_point.upper())
    settings=OptimizerSettings(step_model='quadraticized_rfo',stationary_point=stationary_point)
    service=GeometryEvaluationService(xyzin_path=xyzin,run_dir=tmp_path/'run',coordinate_model=model,settings=settings)
    mapping=_build_quadraticized_coordinate_map(service,settings)
    components = getattr(mapping, 'components', mapping)
    assert components.kinds.count(LINEAR) == 1
    assert COSINE not in components.kinds
    assert mapping.size==len(model.labels)
    h=1e-6
    jacobian=np.column_stack([(mapping.forward(np.eye(mapping.size)[i]*h)-mapping.forward(-np.eye(mapping.size)[i]*h))/(2*h)
                              for i in range(mapping.size)])
    np.testing.assert_allclose(jacobian,np.eye(mapping.size),atol=2e-10)
    step=np.linspace(-.015,.02,mapping.size)
    recovered,factor=mapping.inverse(mapping.forward(step))
    assert factor==1.
    np.testing.assert_allclose(recovered,step,atol=1e-10)


def test_quadraticized_step_preserves_transition_mode_tracking(monkeypatch):
    import matrix_link.optimizer as owner
    reference=object()
    observed={}
    def step(*args,**kwargs):
        observed.update(kwargs)
        return owner.StepProposal(step=np.array([.01]),policy='test',
            hessian_min_eigenvalue=1.,hessian_condition=1.,cartesian_rmsd_angstrom=.01,trust_scale=1.)
    monkeypatch.setattr(owner,'_geometric_trust_region_step',step)
    settings=owner.OptimizerSettings(step_model='quadraticized_rfo',stationary_point='transition_state')
    proposal,_=owner._quadraticized_geometric_trust_region_step(
        cosine_map(1.2),None,None,np.zeros(1),np.eye(1),np.array([.1]),.1,settings,
        transition_mode_reference=reference)
    assert observed['transition_mode_reference'] is reference
    assert 'cosine_power' in proposal.policy
    assert np.isfinite(proposal.prediction_function(proposal.step))


def test_five_atom_tetrahedral_bending_unit_keeps_ordinary_angles():
    from matrix_smith.models import GICPrimitive,FrozenGIC
    xyz=np.array([[0.,0.,0.],[1.,0.,0.],[-.3,1.,0.],[-.3,-.4,1.],[-.3,-.4,-1.]])
    primitives=tuple(GICPrimitive(f'P{i}',f'P{i}','BEND','A',(2,1,i+3)) for i in range(3))
    combinations=np.array([[1.,1.,1.],[2.,-1.,-1.],[0.,1.,-1.]])
    combinations/=np.linalg.norm(combinations,axis=1)[:,None]
    gics=tuple(FrozenGIC(f'G{i}',f'G{i}','BEND','A1',f'P{i}','',
                        tuple(zip(('P0','P1','P2'),row))) for i,row in enumerate(combinations))
    mapping=select(selector_service(primitives,gics,xyz,combinations))
    assert mapping is not None
    assert mapping.kinds==(LINEAR,)*3


def test_linear_bending_does_not_silently_select_morse_or_gaussian():
    from matrix_smith.models import GICPrimitive,FrozenGIC
    xyz=np.array([[-1.,0.,0.],[0.,0.,0.],[1.,0.,0.]])
    primitive=GICPrimitive('P','P','LINEAR_BEND','L',(1,2,3))
    gic=FrozenGIC('G','G','LINEAR_BEND','B1','P','L(1,2,3)')
    with pytest.raises(ValueError,match='linear valence angle'):
        select(selector_service((primitive,),(gic,),xyz))


def test_selector_rejects_mixed_stretch_angle_channel():
    from matrix_smith.models import GICPrimitive,FrozenGIC
    xyz=np.array([[0.,0.,0.],[1.,0.,0.],[.2,1.,0.]])
    primitives=(GICPrimitive('R','R','STRETCH','R',(1,2)),
                GICPrimitive('A','A','BEND','A',(2,1,3)))
    gic=FrozenGIC('G','G','MIXED','A1','R','',(('R',1.),('A',1.)))
    service=selector_service(primitives,(gic,),xyz,combinations=np.array([[1.,1.]]))
    with pytest.raises(ValueError,match='family-separated'):
        select(service)

@pytest.mark.parametrize("reference", [0.0, math.pi, -math.pi])
def test_linear_cosine_energy_quadratic_in_signed_coordinate(reference):
    from matrix_link.quadraticized_coordinates import PLANAR_COSINE
    mapping = QuadraticizedCoordinateMap((PLANAR_COSINE,), np.ones(1), np.full(1, np.nan),
                                        reference_angles=np.array([reference]))
    curvature = 1.7
    model = CosinePowerPotential(reference, (-math.cos(reference) * curvature,), first_power=1)
    assert model.evaluate(reference) == pytest.approx((0, 0, curvature))
    for delta in (-0.5, 0.35):
        step = mapping.forward([delta])
        assert np.sign(step[0]) == np.sign(delta)
        assert model.evaluate(reference + delta)[0] == pytest.approx(0.5 * curvature * step[0]**2)
        assert mapping.covector_to_transformed([delta], [1])[0] == pytest.approx(1/math.cos(delta/2))
    assert mapping.inverse_second_at_origin()[0] == 0
    step, factor = mapping.inverse([3])
    assert 0 < factor < 1
    assert mapping.forward(step)[0] == pytest.approx(3 * factor)
