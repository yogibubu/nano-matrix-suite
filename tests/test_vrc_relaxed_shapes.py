from types import SimpleNamespace

import numpy as np
from scipy.constants import atomic_mass
from scipy.optimize._numdiff import approx_derivative
from scipy.spatial.transform import Rotation

from matrix_kinetics.vrc_domains import ContactDomainPartition
from matrix_kinetics.vrc_relaxed import RelaxedFragments, _BOHR_ANGSTROM, fragment_internal_basis
from matrix_kinetics.vrc_resolved import variational_resolved_flux
from matrix_kinetics.vrc_shapes import angular_shape_candidates, angular_shape_directions
from matrix_kinetics.vrc_tst import CanonicalVRC, PivotFacet, RigidFragment, _shaped_contact_score


def test_relaxed_bond_response_recovers_analytic_normal_measure():
    a = RigidFragment([[0, 0, -.5], [0, 0, .5]], [1., 1.])
    b = RigidFragment([[0., 0., 0.]], [4.])
    c, r0, r = .2, 3., 4.
    center = np.array([0., 0., r])

    def energy_gradient(xyz):
        bond = xyz[1] - xyz[0]
        separation = xyz[2] - (xyz[0] + xyz[1])/2
        delta = np.linalg.norm(bond) - 1 - c*(np.linalg.norm(separation) - r0)
        g = bond/np.linalg.norm(bond)
        u = separation/np.linalg.norm(separation)
        return delta**2/2, _BOHR_ANGSTROM*delta*np.array([-g+c*u/2, g+c*u/2, -c*u])

    def jet(xyz):
        energy, gradient = energy_gradient(xyz)
        hessian = _BOHR_ANGSTROM*approx_derivative(
            lambda x: energy_gradient(x.reshape(3, 3))[1].ravel(), xyz.ravel())
        return energy, gradient, hessian

    def value(mode):
        model = RelaxedFragments(a, b, energy_gradient, jet, potential_id='analytic',
                                 basis_a=fragment_internal_basis(a), basis_b=fragment_internal_basis(b), mode=mode)
        return model.sample(center, np.eye(3), np.array([0., 0., 1.]), np.zeros(3), np.zeros(3))

    fixed, relaxed = value('energy-only'), value('induced')
    bond_ratio = 1 + c*(r-r0)
    np.testing.assert_allclose([fixed[0], relaxed[0]], 0., atol=1.e-13)
    np.testing.assert_allclose(relaxed[1]/fixed[1], bond_ratio**4, rtol=1.e-6)
    expected_perp = ((2*4/6)*r*r + .5*bond_ratio**2)*atomic_mass*1.e-20
    np.testing.assert_allclose(relaxed[2], np.diag([expected_perp, expected_perp, 0.]), atol=1.e-55)


def test_shape_normal_and_torques_match_finite_surface_derivatives():
    fragment = RigidFragment([[0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 0, 0]], [1., 1., 1., 4.])
    engine = CanonicalVRC(fragment, fragment, lambda x: np.zeros(len(x)), potential_id='test',
                          rotationally_invariant=True)
    facet = PivotFacet((.1, .2, .3), (.2, -.3, .1), 3.,
                       np.diag([.05, -.02, -.03]), np.diag([.04, .03, -.07]))
    center, rot, _, _, radius, normal, ta, tb = engine.surface_geometry(
        (facet,), 0, [[.3, .2, .4, .6, .1]], kinematics=True)

    def sigma(q):
        ra, rb = Rotation.from_rotvec(q[3:6]).as_matrix(), Rotation.from_rotvec(q[6:]).as_matrix()
        return radius[0]*(_shaped_contact_score(
            facet, (center+q[:3]) @ ra, (ra.T @ rb @ rot[0])[None])[0]-1)

    expected = np.r_[normal[0], ta[0], tb[0]]
    np.testing.assert_allclose(approx_derivative(sigma, np.zeros(9)).ravel(), expected, atol=1.e-9)
    assert abs(np.dot(expected[:3], np.cross([0., 1., 0.], center[0])) + ta[0, 1] + tb[0, 1]) < 1.e-12


def test_symmetry_projected_shapes_enter_resolved_contact_sum():
    angle = 2*np.pi/3
    a = RigidFragment([[0., 0., .5], [1., 0., 0.], [-.5, .5*np.sqrt(3), 0.],
                       [-.5, -.5*np.sqrt(3), 0.]], [14., 1., 1., 1.])
    b = RigidFragment([[0., 0., 0.]], [79.])
    ops = [SimpleNamespace(rotation=Rotation.from_rotvec([0, 0, i*angle]).as_matrix().T,
                           permutation=(1, *np.roll([2, 3, 4], -i), 5)) for i in range(3)]
    directions = angular_shape_directions((a, b), ((1, 2, 3, 4), (5,)), ops)
    assert directions.shape == (1, 2, 3, 3)
    tensor = directions[0, 0]
    np.testing.assert_allclose(tensor, np.diag([tensor[0, 0], tensor[0, 0], -2*tensor[0, 0]]), atol=1.e-15)
    surface = (PivotFacet((0, 0, .2), (0, 0, 0), 3.), PivotFacet((0, 0, -.2), (0, 0, 0), 3.))
    surfaces, metadata, _ = angular_shape_candidates((surface,), None, directions, [.1])
    engine = CanonicalVRC(a, b, lambda x: np.zeros(len(x)), potential_id='test', rotationally_invariant=True,
                          domain_partition=ContactDomainPartition(('top', 'bottom'), ('A', 'B')))
    flux = variational_resolved_flux(engine, surfaces, [100., 200., 300.], [0, 1], reference='free',
                                    power=5, replicates=2, surface_metadata=metadata,
                                    baseline_surface_count=1, retain_contact_contributions=True)
    assert len(surfaces) == 3
    channel_counts = engine.domain_partition.aggregate(flux.replicate_contact_crp, axis=1)
    assert all(np.any(values > 0.) for values in channel_counts.values())
    np.testing.assert_allclose(sum(channel_counts.values()), flux.replicate_crp)


def test_angular_relaxation_response_matches_reoptimized_geometry():
    a = RigidFragment([[0., 0., -.5], [0., 0., .5]], [1., 1.])
    b = RigidFragment([[0., 0., 0.]], [4.])
    center = np.array([2., .5, 3.])
    basis = fragment_internal_basis(a)
    terms = ((0, 1, 1., .3), (1, 2, 3.1, .06), (0, 2, 4.3, .04))

    def eg(xyz):
        energy, gradient = 0., np.zeros_like(xyz)
        for i, j, reference, force in terms:
            difference = xyz[i]-xyz[j]
            distance = np.linalg.norm(difference)
            energy += force*(distance-reference)**2/2
            derivative = force*(distance-reference)*difference/distance
            gradient[i] += derivative
            gradient[j] -= derivative
        return energy, gradient*_BOHR_ANGSTROM

    def jet(xyz):
        energy, gradient = eg(xyz)
        hessian = _BOHR_ANGSTROM*approx_derivative(
            lambda x: eg(x.reshape(3, 3))[1].ravel(), xyz.ravel())
        return energy, gradient, hessian

    def geometry(q, relax):
        from scipy.optimize import minimize_scalar

        r = center + q[:3]
        rotation = Rotation.from_rotvec([q[3], q[4], 0.]).as_matrix()

        def assemble(s):
            return np.vstack(((a.coordinates_angstrom+basis[..., 0]*s) @ rotation.T - 2*r/3, r/3))

        if not relax:
            return assemble(0.).ravel()
        optimum = minimize_scalar(lambda s: eg(assemble(s))[0], bracket=(-.1, .1),
                                  options={'xtol': 1.e-13})
        return assemble(optimum.x).ravel()

    frozen, adiabatic = [approx_derivative(lambda q: geometry(q, relax), np.zeros(5), abs_step=3.e-4)
                         for relax in (False, True)]
    weights = np.repeat([1., 1., 4.], 3)
    gf = frozen.T @ (weights[:, None]*frozen)
    ga = adiabatic.T @ (weights[:, None]*adiabatic)
    normal = center/np.linalg.norm(center)
    covector = np.r_[normal, 0., 0.]
    expected = (covector @ np.linalg.solve(ga, covector) / atomic_mass
                * np.linalg.det(ga)/np.linalg.det(gf))
    model = RelaxedFragments(a, b, eg, jet, potential_id='angular',
                             basis_a=basis, basis_b=fragment_internal_basis(b))
    energy, factor, _ = model.sample(center, np.eye(3), normal, np.zeros(3), np.zeros(3))
    np.testing.assert_allclose(factor, expected, rtol=3.e-6)
    np.testing.assert_allclose(energy, eg(geometry(np.zeros(5), True).reshape(3, 3))[0], atol=1.e-12)


def test_resolved_reuses_relaxed_poses_across_grids_and_metrics(tmp_path):
    from matrix_kinetics.vrc_resolved import resolved_surface_flux

    a = RigidFragment([[0., 0., -.5], [0., 0., .5]], [1., 1.])
    b = RigidFragment([[0., 0., 0.]], [4.])
    calls = []

    def eg(xyz):
        bond = xyz[1] - xyz[0]
        length = np.linalg.norm(bond)
        force = (length - 1.) * bond/length
        return (length - 1.)**2/2, _BOHR_ANGSTROM*np.array([-force, force, np.zeros(3)])

    def jet(xyz):
        calls.append(xyz.copy())
        energy, gradient = eg(xyz)
        hessian = _BOHR_ANGSTROM*approx_derivative(
            lambda x: eg(x.reshape(3, 3))[1].ravel(), xyz.ravel())
        return energy, gradient, hessian

    def run(mode, energy, shells, cache, identity='same'):
        model = RelaxedFragments(a, b, eg, jet, potential_id=identity,
            basis_a=fragment_internal_basis(a), basis_b=fragment_internal_basis(b), mode=mode)
        engine = CanonicalVRC(a, b, lambda xyz: np.zeros(len(xyz)), potential_id=identity,
            rotationally_invariant=True, relaxation=model, cache_directory=cache)
        facet = PivotFacet((0., 0., .1), (0., 0., 0.), 4.)
        return resolved_surface_flux(engine, (facet,), energy, shells, reference='test',
                                     seed=813, power=4, replicates=2)

    first = run('energy-only', [100., 500.], [0, 1], tmp_path)
    assert len(calls) == first.provenance['relaxed_pose_evaluations'] == 32
    reused = run('induced', [100., 300., 500.], [0, 2], tmp_path)
    assert len(calls) == 32 and reused.provenance['relaxed_pose_evaluations'] == 0
    uncached = run('induced', [100., 300., 500.], [0, 2], None)
    np.testing.assert_array_equal(reused.replicate_crp, uncached.replicate_crp)
    other = run('induced', [100., 300., 500.], [0, 2], tmp_path, identity='changed')
    assert other.provenance['relaxed_pose_evaluations'] == 32
