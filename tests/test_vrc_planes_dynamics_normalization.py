import numpy as np
import pytest
from scipy.constants import Boltzmann, atomic_mass
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

from matrix_kinetics.vrc_dynamics import canonical_recrossing
from matrix_kinetics.vrc_normalization import CaptureNormalization
from matrix_kinetics.vrc_resolved import (CM_J, energy_surface_flux, resolved_surface_flux,
                                          thermal_resolved_rate)
from matrix_kinetics.vrc_tst import (CanonicalVRC, PivotFacet, PlaneFacet, RigidFragment,
                                      surface_signed_scores)
from matrix_mifune.cartesian import AnalyticEvaluation

ZERO = (0., 0., 0.)
AXIS = (0., 0., 1.)


def free(geometries):
    return np.zeros(len(geometries))


def engine(*, plane_rotor=True, energy=free, **settings):
    a = RigidFragment([[0., 0., -.5], [0., 0., .5]], [12., 12.])
    b = RigidFragment([[0., 0., 0.]], [16.])
    if not plane_rotor:
        a = RigidFragment([[0., 0., 0.]], [12.])
    return CanonicalVRC(a, b, energy, potential_id='analytic-control',
                        rotationally_invariant=True, **settings)


@pytest.mark.parametrize('owner', ['a', 'b'])
def test_plane_kinematic_derivatives(owner):
    rotor = RigidFragment([[0., 0., -.5], [0., 0., .5]], [12., 12.])
    integrator = CanonicalVRC(rotor, rotor, free, potential_id='free', rotationally_invariant=True)
    facet = PlaneFacet((0, 0, .2), (0, 0, .3), AXIS, 2., 1., owner)
    u = qmc.Sobol(5, scramble=True, seed=41).random_base2(3)
    r, rot, _, _, _, normal, torque_a, torque_b = integrator.surface_geometry(
        [facet], 0, u, kinematics=True)
    np.testing.assert_allclose(surface_signed_scores([facet], r, rot), 0., atol=1.e-14)
    step = 1.e-5
    for axis in np.eye(3):
        plus = Rotation.from_rotvec(step*axis).as_matrix()
        minus = plus.T
        def score(rr, rrmat):
            return facet.window_radius_angstrom*surface_signed_scores([facet], rr, rrmat)[:, 0]
        translation = (score(r+step*axis, rot)-score(r-step*axis, rot))/(2*step)
        a = (score(r@plus, minus@rot)-score(r@minus, plus@rot))/(2*step)
        b = (score(r, plus@rot)-score(r, minus@rot))/(2*step)
        np.testing.assert_allclose(translation, normal@axis, atol=2.e-10)
        np.testing.assert_allclose(a, torque_a@axis, atol=2.e-10)
        np.testing.assert_allclose(b, torque_b@axis, atol=2.e-10)


def test_free_planar_disk_and_hemisphere_clipping():
    t = 300.
    integrator = engine(surface_region='intersection')
    plane = PlaneFacet(ZERO, ZERO, AXIS, 0., 2.)
    sphere = PivotFacet(ZERO, ZERO, 1.)
    estimate = integrator.estimate([plane], [t], min_power=12, max_power=12, replicates=4)
    mu = atomic_mass*24*16/40
    # For a linear rotor, the normal derivative of the tilted plane adds
    # disk radius squared divided by its transverse moment of inertia.
    inertia = 6*atomic_mass
    a, b = 1/mu, plane.window_radius_angstrom**2/inertia
    expected = (plane.area_angstrom2*1.e-14*np.sqrt(Boltzmann*t/(2*np.pi))
                * (2/3)*((a+b)**1.5-a**1.5)/b)
    assert estimate.rates_cm3_molecule_s[0] == pytest.approx(expected, rel=2.e-5)
    mixed = integrator.estimate([plane, sphere], [t], min_power=12, max_power=12, replicates=4)
    assert mixed.exposed_fractions == pytest.approx([.25, .5], abs=.001)
    with pytest.raises(ValueError, match='spherical'):
        resolved_surface_flux(integrator, [plane, sphere], [0, 100], [0],
                              reference='free', separated_asymptote=True)


def test_normalization_consistent_between_canonical_and_resolved():
    levels = CaptureNormalization(fragment_a_levels=((0, 3), (35, 2)),
        fragment_b_levels=((0, 2),), entrance_levels=((0, 1), (20, 2)),
        fragment_symmetry_numbers=(2, 3), surface_symmetry_number=2)
    a, b = engine(), engine(normalization=levels)
    facet = PlaneFacet(ZERO, ZERO, AXIS, 3., .6)
    E = np.array([0., 20., 40., 60., 100.])
    opts = dict(reference='free', power=4, replicates=3)
    temperatures = [200., 450.]
    quadrature = dict(min_power=5, max_power=5, replicates=3)
    x = a.estimate([facet], temperatures, **quadrature)
    y = b.estimate([facet], temperatures, **quadrature)
    beta = CM_J/(Boltzmann*np.array(temperatures))
    expected = (6/2)*(1+2*np.exp(-20*beta))/(2*(3+2*np.exp(-35*beta)))
    np.testing.assert_allclose(y.rates_cm3_molecule_s,
                               np.array(x.rates_cm3_molecule_s)*expected)
    for measure, args in [(energy_surface_flux, ()), (resolved_surface_flux, ([0, 2],))]:
        control = measure(a, [facet], E, *args, **opts)
        shifted = measure(a, [facet], E-20, *args, **opts)
        normalized = measure(b, [facet], E, *args, **opts)
        np.testing.assert_allclose(normalized.replicate_crp,
                                   .5*control.replicate_crp + shifted.replicate_crp)
    mask = [[False, False, True, False, True], [False, True, False, True, False]]
    masked = resolved_surface_flux(b, [facet], E, [0, 2], cell_mask=mask,
                                   retain_contact_contributions=True, **opts)
    np.testing.assert_allclose(masked.replicate_crp, np.where(mask, normalized.replicate_crp, 0.))
    np.testing.assert_allclose(masked.replicate_contact_crp.sum(axis=1), masked.replicate_crp)
    from dataclasses import replace
    mechanical = replace(normalized, provenance={})
    np.testing.assert_allclose(thermal_resolved_rate(normalized, b.a, b.b, temperatures),
        thermal_resolved_rate(mechanical, b.a, b.b, temperatures)/levels.reactant_factor(temperatures))


def test_dynamic_ballistic_recrossing():
    class Free:
        def energy_gradient(self, xyz):
            return AnalyticEvaluation(0., np.zeros_like(xyz))

    from matrix_kinetics.vrc_domains import ContactDomainPartition
    integrator = engine(plane_rotor=False, domain_partition=ContactDomainPartition(('ab',), ('a-b',)))
    facet = PivotFacet(ZERO, ZERO, 4.)
    result = canonical_recrossing(integrator, [facet], 300., Free(), steps=4, pairs=12, power=4)
    assert result.converged
    assert result.transmission == (1.,)*4
    assert result.channels['a-b']['transmission'] == result.transmission
    assert result.maximum_energy_drift_hartree < 1.e-15
    returned = canonical_recrossing(integrator, [facet], 300., Free(),
        steps=12, pairs=12, power=4, time_step_fs=4000.)
    assert returned.converged and returned.plateau == 0.


def test_recrossing_rejects_inconsistent_potential():
    class Different:
        def energy_gradient(self, xyz):
            return AnalyticEvaluation(1., np.zeros_like(xyz))

    with pytest.raises(ValueError, match='disagree'):
        canonical_recrossing(engine(), [PlaneFacet(ZERO, ZERO, AXIS, 3., 1.)],
                              300., Different(), steps=4, pairs=2, power=3)


def test_dynamics_adapter_reorders_coordinates_and_gradients():
    from matrix_kinetics.vrc_dynamics import recrossing_evaluator

    class Potential:
        def cartesian_energy_gradient(self, xyz):
            np.testing.assert_allclose(xyz[:, 0], [2., 4., 1., 3.], rtol=1.e-9)
            return .012, np.repeat(np.arange(4.)[:, None], 3, axis=1)

    from scipy.constants import physical_constants
    coordinates = np.zeros((4, 3))
    coordinates[:, 0] = np.arange(1, 5)/(1.e10*physical_constants['Bohr radius'][0])
    evaluation = recrossing_evaluator(Potential(), atom_order=[2, 0, 3, 1]).energy_gradient(coordinates)
    assert evaluation.energy_hartree == .012
    np.testing.assert_array_equal(evaluation.gradient_hartree_per_bohr[:, 0], [2., 0., 3., 1.])


def test_distinct_electronic_potentials_share_one_reactant_partition():
    from matrix_kinetics.vrc_resolved import combine_electronic_capture_sectors

    def higher(xyz):
        return free(xyz) + .0002

    opts = dict(reference='same separated electronic ground state', power=3, replicates=2)
    populations = dict(fragment_a_levels=((0., 2.), (40., 4.)))
    a = engine(normalization=CaptureNormalization(**populations))
    b = engine(energy=higher, normalization=CaptureNormalization(
        entrance_levels=((40., 2.),), surface_symmetry_number=2, **populations))
    e, j = [0., 100., 200.], [0, 2]
    facet = [PivotFacet(ZERO, ZERO, 4.)]
    singlet = resolved_surface_flux(a, facet, e, j, **opts)
    triplet = resolved_surface_flux(b, facet, e, j, **opts)
    combined = combine_electronic_capture_sectors(dict(singlet=singlet, triplet=triplet))
    np.testing.assert_allclose(combined.replicate_crp, singlet.replicate_crp+triplet.replicate_crp)
    temperatures = np.array([200., 500.])
    np.testing.assert_allclose(thermal_resolved_rate(combined, a.a, a.b, temperatures),
        sum(thermal_resolved_rate(x, a.a, a.b, temperatures) for x in (singlet, triplet)))
    from dataclasses import replace
    with pytest.raises(ValueError, match='matching'):
        combine_electronic_capture_sectors(dict(singlet=singlet,
                                               triplet=replace(triplet, reference='other')))


def test_short_flat_tail_is_not_a_confirmed_dynamic_plateau():
    class Free:
        def energy_gradient(self, xyz):
            return AnalyticEvaluation(0., np.zeros_like(xyz))

    # With this launch stream the particles have returned by the terminal
    # window, but are predominantly inside during the earlier window.
    result = canonical_recrossing(engine(plane_rotor=False), [PivotFacet(ZERO, ZERO, 4.)],
        300., Free(), seed=22, steps=12, pairs=24, power=5, time_step_fs=120.,
        plateau_tolerance=.14)
    assert result.transmission[-3:] == (0.,)*3
    assert result.earlier_plateau > result.plateau
    assert abs(result.plateau_change) > .14
    assert not result.converged


@pytest.mark.parametrize('propagation', ['rigid', 'flexible'])
def test_fates_keep_intermediate_visits_separate_from_first_persistent_outcome(propagation):
    class Free:
        def energy_gradient(self, xyz):
            return AnalyticEvaluation(0., np.zeros_like(xyz))

    def classifier(xyz):
        distance = np.linalg.norm(xyz[1]-xyz[0])
        if distance < 4.:
            return 'inner_region', None
        if distance > 5.:
            return None, 'escaped'
        return None, None

    report = canonical_recrossing(engine(plane_rotor=False), [PivotFacet(ZERO, ZERO, 4.)],
        300., Free(), pairs=12, steps=28, power=4, time_step_fs=150., seed=72,
        fate_classifier=classifier, commitment_time_fs=200., propagation=propagation)
    for sign, rows in report.fates.items():
        assert sum(row['count'] for row in rows) == report.pairs
        assert any(row['terminal'] == 'escaped' for row in rows)
        if sign == 'inward':
            assert any(row['visited_intermediates'] == ('inner_region',) for row in rows)
        else:
            assert all(not row['visited_intermediates'] for row in rows)
    assert report.maximum_energy_drift_hartree < 1.e-15


@pytest.mark.parametrize('radii', [(2., 2.), (1.3, 2.), (2., 1.3), (2., 2.000001)])
def test_automatic_interface_is_exact_and_rejects_unsupported_poses(radii):
    from matrix_kinetics.vrc_domains import ContactDomainPartition
    from matrix_kinetics.vrc_interfaces import _interface_geometry, resolved_domain_interfaces

    partition = ContactDomainPartition(('a', 'b'), ('CH', 'OH'))
    owner = engine(domain_partition=partition)
    facets = [PivotFacet((0.,0.,-.5), ZERO, radii[0]), PivotFacet((0.,0.,.5), ZERO, radii[1])]
    u = qmc.Sobol(5, scramble=True, seed=3).random_base2(6)
    data, counts = _interface_geometry(owner, facets, (0,1), u, 0., None)
    x, rotation, _, active, *_ = data
    scores = surface_signed_scores(facets, x[active], rotation[active])
    np.testing.assert_allclose(scores[:, 0], scores[:, 1], atol=2.e-12)
    assert np.all(scores < 0.) and counts['geometric_samples'] == len(u)
    options = dict(power=5, replicates=2)
    exterior = resolved_surface_flux(owner, facets, [0., 100., 400.], [0, 3],
        reference='free', retain_contact_contributions=True, **options)
    full = resolved_domain_interfaces(owner, facets, exterior,
        minimum_contact_radius_angstrom=0., **options)
    excluded = resolved_domain_interfaces(owner, facets, exterior,
        minimum_contact_radius_angstrom=0., coverage=lambda xyz: np.zeros(len(xyz), dtype=bool), **options)
    assert full['exterior_max_absolute_residual'] < 1.e-10
    assert full['maximum_signed_interface_residual'] == 0.
    assert full['interfaces'][0]['one_way_crp'].max() > 0.
    assert excluded['interfaces'][0]['one_way_crp'].max() == 0.
    assert excluded['interfaces'][0]['coverage'][0]['geometric_samples'] > 0


def test_thermal_internal_launch_preserves_com_and_crossing_and_samples_equipartition():
    from matrix_kinetics.vrc_thermal import ThermalInternalLaunch, _BOHR_A

    owner = engine()
    hessian = np.zeros((6, 6))
    stretch = np.zeros(6)
    stretch[[2, 5]] = [-1., 1.]
    hessian[:] = .4*np.outer(stretch, stretch)
    sampler = ThermalInternalLaunch(owner.a, owner.b, (hessian, np.zeros((3, 3))))
    assert sampler.mode_counts == (1, 0)
    rng = np.random.default_rng(10)
    center = np.array([0., 0., 4.])
    normal = np.array([0., 0., 1.])
    kt = .001
    potential = []
    for _ in range(500):
        xyz, velocity, value = sampler.sample(center, np.eye(3), normal, np.zeros(3), np.zeros(3), kt, rng)
        np.testing.assert_allclose(xyz[:2].mean(0), 0., atol=1.e-12)
        np.testing.assert_allclose(xyz[2], center/_BOHR_A)
        np.testing.assert_allclose(sampler.mass@velocity, 0., atol=1.e-11)
        assert velocity[2, 2] < velocity[:2, 2].mean()
        potential.append(value)
    assert np.mean(potential) == pytest.approx(kt/2, rel=.12)

    class Free:
        def energy_gradient(self, xyz):
            return AnalyticEvaluation(0., np.zeros_like(xyz))
    estimate = canonical_recrossing(owner, [PivotFacet(ZERO, ZERO, 4.)], 300., Free(),
        steps=5, pairs=4, power=4, propagation='flexible',
        internal_hessians_hartree_bohr2=(hessian, np.zeros((3, 3))))
    assert estimate.internal_launch['mode_counts'] == (1, 0)
    assert estimate.maximum_energy_drift_hartree < 1.e-15
    assert estimate.transmission == (1.,)*5


def test_variational_interfaces_cover_each_selected_shell_cell_once():
    from matrix_kinetics.vrc_domains import ContactDomainPartition
    from matrix_kinetics.vrc_interfaces import variational_domain_interfaces
    from matrix_kinetics.vrc_resolved import variational_resolved_flux

    partition = ContactDomainPartition(('a', 'b'), ('CH', 'OH'))
    owner = engine(domain_partition=partition)
    surfaces = [tuple(PivotFacet((0., 0., z), ZERO, r) for z in (-.5, .5))
                for r in (2., 3.)]
    e, j = [20., 100., 450.], [0, 10]
    options = dict(power=5, replicates=2)
    result = variational_resolved_flux(owner, surfaces, e, j, reference='free',
        retain_contact_contributions=True, **options)
    evidence = variational_domain_interfaces(owner, surfaces, result,
        minimum_contact_radius_angstrom=0., **options)
    indices = np.concatenate([row['cell_indices'] for row in evidence['selected_surfaces']])
    np.testing.assert_array_equal(np.unique(indices, axis=0), np.argwhere(np.ones((len(j), len(e)))))
    assert len(indices) == len(j)*len(e)
    for row in evidence['selected_surfaces']:
        assert len(row['interfaces'][0]['one_way_crp']) == len(row['cell_indices'])
