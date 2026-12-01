"""Canonical rigid-fragment variable reaction coordinate transition-state flux.

The momentum integral is analytic. Scrambled Sobol replicates integrate the
normalized orientation measure; exploratory GA/MC/MD populations are never
substituted for that measure. See docs/vrc_tst.md for the derivation and scope.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Sequence

import numpy as np
from scipy.constants import atomic_mass, Boltzmann, physical_constants
from scipy.special import logsumexp
from scipy.spatial.transform import Rotation
from scipy.stats import qmc

HARTREE_J = physical_constants['Hartree energy'][0]
EnergyBatch = Callable[[np.ndarray], np.ndarray]
_RIGID_SCOPE = 'canonical rigid-fragment positive flux; no recrossing correction'


def _array(value, shape, name):
    result = np.array(value, dtype=float, copy=True)
    if result.shape != shape or not np.all(np.isfinite(result)):
        raise ValueError(f'{name} must have finite shape {shape}')
    result.flags.writeable = False
    return result


@dataclass(frozen=True)
class RigidFragment:
    """Body geometry in Angstrom, masses in amu; pivots refer to its COM frame."""
    coordinates_angstrom: np.ndarray
    masses_amu: np.ndarray

    def __post_init__(self):
        masses = np.asarray(self.masses_amu, float)
        if masses.ndim != 1 or not len(masses) or np.any(masses <= 0):
            raise ValueError('positive atomic masses required')
        masses = _array(masses, masses.shape, 'masses')
        xyz = _array(self.coordinates_angstrom, (len(masses), 3), 'coordinates')
        xyz = _array(xyz - np.average(xyz, axis=0, weights=masses), xyz.shape, 'COM geometry')
        object.__setattr__(self, 'coordinates_angstrom', xyz)
        object.__setattr__(self, 'masses_amu', masses)

    @property
    def inverse_inertia(self):
        x = self.coordinates_angstrom * 1.e-10
        inertia = np.eye(3) * np.sum(self.masses_amu[:, None] * x*x)
        inertia -= np.einsum('i,ij,ik->jk', self.masses_amu, x, x)
        return np.linalg.pinv(inertia * atomic_mass, rcond=1.e-12, hermitian=True)

    def validate_pivot(self, pivot):
        # Rotation about a linear fragment's own axis is not a physical DOF.
        x = self.coordinates_angstrom
        moment = np.eye(3) * np.sum(self.masses_amu[:, None] * x*x)
        moment -= np.einsum('i,ij,ik->jk', self.masses_amu, x, x)
        eigenvalues, axes = np.linalg.eigh(moment)
        null = axes[:, eigenvalues <= max(float(eigenvalues[-1]), 1.) * 1.e-12]
        if null.shape[1] and np.linalg.norm(np.cross(null.T, pivot)) > 1.e-9:
            raise ValueError('atom pivots must be at COM; linear-fragment pivots must lie on its axis')


@dataclass(frozen=True)
class PivotFacet:
    pivot_a_angstrom: tuple[float, float, float]
    pivot_b_angstrom: tuple[float, float, float]
    radius_angstrom: float
    shape_a: tuple = ()
    shape_b: tuple = ()

    def __post_init__(self):
        for key in ('pivot_a_angstrom', 'pivot_b_angstrom'):
            object.__setattr__(self, key, tuple(_array(getattr(self, key), (3,), key)))
        if not np.isfinite(self.radius_angstrom) or self.radius_angstrom <= 0:
            raise ValueError('positive finite surface radius required')
        for key in ('shape_a', 'shape_b'):
            shape = getattr(self, key)
            if np.size(shape):
                matrix = _array(shape, (3, 3), key)
                if not np.allclose(matrix, matrix.T, atol=1.e-12, rtol=0):
                    raise ValueError('surface shape tensors must be symmetric')
                object.__setattr__(self, key, tuple(map(tuple, matrix)))
            else:
                object.__setattr__(self, key, ())


    @property
    def minimum_radius_angstrom(self):
        lower = sum(np.linalg.eigvalsh(matrix)[0] for matrix in (self.shape_a, self.shape_b) if matrix)
        return self.radius_angstrom * np.exp(lower)


@dataclass(frozen=True)
class PlaneFacet:
    """Oriented plane on one fragment, integrated over a circular window.

    The inward side is opposite the normal in the owner's body frame.
    The window limits quadrature; it is not an additional dividing surface.
    """
    pivot_a_angstrom: tuple[float, float, float]
    pivot_b_angstrom: tuple[float, float, float]
    normal_body: tuple[float, float, float]
    offset_angstrom: float
    window_radius_angstrom: float
    normal_fragment: str = 'a'

    def __post_init__(self):
        for key in ('pivot_a_angstrom', 'pivot_b_angstrom'):
            object.__setattr__(self, key, tuple(_array(getattr(self, key), (3,), key)))
        normal = _array(self.normal_body, (3,), 'normal_body')
        norm = np.linalg.norm(normal)
        if (not norm or not np.isfinite(norm) or self.normal_fragment not in ('a', 'b')
                or not np.isfinite(self.offset_angstrom) or not np.isfinite(self.window_radius_angstrom)
                or self.window_radius_angstrom <= 0):
            raise ValueError('a plane requires an oriented normal, finite offset and positive window')
        object.__setattr__(self, 'normal_body', tuple(normal / norm))

    @property
    def area_angstrom2(self):
        return np.pi * self.window_radius_angstrom**2

    @property
    def radius_angstrom(self):
        # Existing area-weighted quadratures use 4 pi times this radius squared.
        return self.window_radius_angstrom / 2

    shape_a = shape_b = ()


def surface_signed_scores(facets, centers, rotations):
    """Signed levels in A's frame. Negative means inside that primitive."""
    scores = []
    for facet in facets:
        if isinstance(facet, PlaneFacet):
            delta = centers + rotations @ facet.pivot_b_angstrom - facet.pivot_a_angstrom
            normal = np.asarray(facet.normal_body)
            if facet.normal_fragment == 'b':
                normal = -(rotations @ normal)
            scores.append((np.sum(delta * normal, axis=1) - facet.offset_angstrom)
                          / facet.window_radius_angstrom)
        else:
            scores.append(_shaped_contact_score(facet, centers, rotations) - 1)
    return np.column_stack(scores)


def _haar_rotations(u):
    """Independent relative rotation from the last three unit coordinates."""
    quat = np.column_stack((np.sqrt(1-u[:, 2])*np.sin(2*np.pi*u[:, 3]),
        np.sqrt(1-u[:, 2])*np.cos(2*np.pi*u[:, 3]),
        np.sqrt(u[:, 2])*np.sin(2*np.pi*u[:, 4]),
        np.sqrt(u[:, 2])*np.cos(2*np.pi*u[:, 4])))
    return Rotation.from_quat(quat).as_matrix()


def _normal_inverse_mass(a, b, rotation, normal, torque_a, torque_b):
    translational = (1/(atomic_mass*np.sum(a.masses_amu)) + 1/(atomic_mass*np.sum(b.masses_amu)))
    ca = torque_a * 1.e-10
    cb = np.einsum('nji,nj->ni', rotation, torque_b * 1.e-10)
    return (translational*np.sum(normal*normal, axis=1)
            + np.einsum('ni,ij,nj->n', ca, a.inverse_inertia, ca)
            + np.einsum('ni,ij,nj->n', cb, b.inverse_inertia, cb))


def _minimum_domain_index(scores):
    """One owner, with deterministic treatment of floating-point boundary ties."""
    scores = np.asarray(scores, float)
    if scores.ndim != 2 or not scores.shape[1] or not np.all(np.isfinite(scores)):
        raise ValueError('finite configuration-by-contact scores required')
    minimum = np.min(scores, axis=1, keepdims=True)
    rounding = 32*np.finfo(float).eps*np.maximum(1., abs(minimum))
    return np.argmax(scores <= minimum+rounding, axis=1)


def contact_domain_owners(facets, center_b_angstrom, rotation_b):
    """Partition configurations by the smallest normalized contact distance.

    The physical endpoints are supplied by ORACLE/SMITH. Every configuration
    belongs to exactly one contact domain; boundary ties use contact order.
    On a contact surface this is its exposed part of the union boundary.
    """
    facets = tuple(facets)
    centers = np.asarray(center_b_angstrom, float)
    rotation = np.asarray(rotation_b, float)
    if (not facets or centers.ndim != 2 or centers.shape[1] != 3
            or rotation.shape != (len(centers), 3, 3)
            or not np.all(np.isfinite(centers)) or not np.all(np.isfinite(rotation))):
        raise ValueError('contacts, finite COM displacements and matching rotations required')
    scores = np.column_stack([np.linalg.norm(centers+np.einsum('nij,j->ni',
        rotation, facet.pivot_b_angstrom)-facet.pivot_a_angstrom, axis=1)/facet.radius_angstrom
        for facet in facets])
    return _minimum_domain_index(scores)


def _shape_actions(facet, normal, rotation):
    left = normal @ np.asarray(facet.shape_a) if facet.shape_a else np.zeros_like(normal)
    right = np.zeros_like(normal)
    if facet.shape_b:
        body = np.einsum('nji,nj->ni', rotation, normal) @ np.asarray(facet.shape_b)
        right = np.einsum('nij,nj->ni', rotation, body)
    return left, right


def _shaped_contact_score(facet, center, rotation):
    displacement = center + np.einsum('nij,j->ni', rotation, facet.pivot_b_angstrom) - facet.pivot_a_angstrom
    distance = np.linalg.norm(displacement, axis=1)
    normal = displacement / np.where(distance > 0, distance, 1.)[:, None]
    left, right = _shape_actions(facet, normal, rotation)
    return distance / (facet.radius_angstrom * np.exp(np.einsum('ni,ni->n', normal, left + right)))


@dataclass(frozen=True)
class FluxEstimate:
    temperatures_kelvin: tuple[float, ...]
    rates_cm3_molecule_s: tuple[float, ...]
    standard_errors_cm3_molecule_s: tuple[float, ...]
    level_changes_cm3_molecule_s: tuple[float, ...]
    converged: bool
    power: int
    replicates: int
    exposed_fractions: tuple[float, ...]
    evaluated_configurations: int
    potential_id: str
    scope: str = _RIGID_SCOPE
    contact_replicate_rates_cm3_molecule_s: tuple = ()


class CanonicalVRC:
    """Reusable temperature-independent surface quadrature with restart cache.

    ``interaction_energy`` accepts (batch, atoms_A+atoms_B, 3) Angstrom and
    returns one interaction energy in Hartree per configuration, with zero at
    separated rigid fragments. It MUST be invariant to global rigid motions.
    ``potential_id`` identifies the complete potential and its energy zero.
    Threaded batches require an explicitly thread-safe evaluator.
    """
    def __init__(self, fragment_a: RigidFragment, fragment_b: RigidFragment,
                 interaction_energy: EnergyBatch, *, potential_id: str,
                 rotationally_invariant: bool, cache_directory=None,
                 batch_size=256, workers=1, evaluator_thread_safe=False, domain_partition=None, relaxation=None,
                 surface_region='union', normalization=None):
        if not potential_id or rotationally_invariant is not True:
            raise ValueError('potential identity and explicit rotational invariance required')
        if not isinstance(batch_size, int) or batch_size < 1 or not isinstance(workers, int) or workers < 1:
            raise ValueError('positive integer batch_size and workers required')
        if workers > 1 and not evaluator_thread_safe:
            raise ValueError('parallel batches require a thread-safe evaluator')
        self.a, self.b, self.energy = fragment_a, fragment_b, interaction_energy
        if domain_partition is not None:
            from .vrc_domains import ContactDomainPartition
            if not isinstance(domain_partition, ContactDomainPartition):
                raise ValueError('typed contact-domain partition required')
        self.domain_partition = domain_partition
        if surface_region not in ('union', 'intersection'):
            raise ValueError('surface region must be union or intersection')
        self.surface_region = surface_region
        from .vrc_normalization import CaptureNormalization
        if normalization is not None and not isinstance(normalization, CaptureNormalization):
            raise ValueError('typed capture normalization required')
        self.normalization = normalization
        if relaxation is not None and (relaxation.a is not fragment_a or relaxation.b is not fragment_b):
            raise ValueError('relaxation must use the same reference fragments as the flux engine')
        self.relaxation = relaxation
        self.potential_id = potential_id
        self.batch_size, self.workers = batch_size, workers
        self.cache_directory = None if cache_directory is None else Path(cache_directory)
        if self.cache_directory is not None:
            self.cache_directory.mkdir(parents=True, exist_ok=True)
        self._memory = {}
        self.evaluated_configurations = 0

    def _key(self, facets, seed, index):
        payload = dict(version='matrix.vrc.canonical.disjoint-domains.v2', potential=self.potential_id,
            a=self.a.coordinates_angstrom.tolist(), am=self.a.masses_amu.tolist(),
            b=self.b.coordinates_angstrom.tolist(), bm=self.b.masses_amu.tolist(),
            facets=[(p.pivot_a_angstrom, p.pivot_b_angstrom, p.radius_angstrom) for p in facets],
            seed=int(seed), facet=index)
        if any(isinstance(p, PlaneFacet) for p in facets) or self.surface_region != 'union':
            from dataclasses import asdict
            payload['face_definitions'] = [asdict(p) for p in facets]
            payload['surface_region'] = self.surface_region
        if self.domain_partition is not None:
            payload['domain_partition'] = self.domain_partition.to_dict()
        if any(p.shape_a or p.shape_b for p in facets):
            payload['facet_shapes'] = [(p.shape_a, p.shape_b) for p in facets]
        if self.relaxation is not None:
            payload['relaxation'] = self.relaxation.identity
            payload['relaxed_pose_identity'] = self.relaxation.pose_identity
        return sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def surface_geometry(self, facets, index, unit_samples, *, kinematics=False):
        """Shared Haar surface geometry for canonical and E,J quadrature.

        Returns COM displacement, body-B rotation, outward inverse mass and
        exposed-facet mask. Supplied points are in the normalized unit cube.
        """
        facets = tuple(facets)
        u = np.asarray(unit_samples, float)
        if (u.ndim != 2 or u.shape[1] != 5 or not len(u)
                or not np.all(np.isfinite(u)) or np.any(u < 0) or np.any(u >= 1)
                or not 0 <= index < len(facets) or len(set(facets)) != len(facets)):
            raise ValueError('distinct facets, valid facet index and five unit-cube coordinates required')
        for facet in facets:
            self.a.validate_pivot(facet.pivot_a_angstrom)
            self.b.validate_pivot(facet.pivot_b_angstrom)
        z = 2*u[:, 0]-1
        phi = 2*np.pi*u[:, 1]
        n = np.column_stack((np.sqrt(1-z*z)*np.cos(phi), np.sqrt(1-z*z)*np.sin(phi), z))
        rotation = _haar_rotations(u)
        facet = facets[index]
        pa = np.asarray(facet.pivot_a_angstrom)
        pb = np.einsum('nij,j->ni', rotation, facet.pivot_b_angstrom)
        shaped = any(p.shape_a or p.shape_b for p in facets)
        radius = np.full(len(u), facet.radius_angstrom)
        normal = n
        extra_a = extra_b = 0.
        if shaped:
            wa, wb = _shape_actions(facet, n, rotation)
            radial = wa + wb
            logarithm = np.einsum('ni,ni->n', n, radial)
            radius *= np.exp(logarithm)
            normal = n - 2 * (radial - logarithm[:, None] * n)
            extra_a = 2 * radius[:, None] * np.cross(n, wa)
            extra_b = 2 * radius[:, None] * np.cross(n, wb)
        displacement = radius[:, None]*n
        if isinstance(facet, PlaneFacet):
            body_normal = np.asarray(facet.normal_body)
            (self.a if facet.normal_fragment == 'a' else self.b).validate_pivot(body_normal)
            axis = np.eye(3)[np.argmin(abs(body_normal))]
            tangent = np.cross(body_normal, axis)
            tangent /= np.linalg.norm(tangent)
            disk = (facet.window_radius_angstrom * np.sqrt(u[:, 0]))[:, None] * (
                np.cos(phi)[:, None]*tangent + np.sin(phi)[:, None]*np.cross(body_normal, tangent))
            displacement = facet.offset_angstrom*body_normal + disk
            normal = np.broadcast_to(body_normal, displacement.shape)
            if facet.normal_fragment == 'b':
                displacement = -np.einsum('nij,nj->ni', rotation, displacement)
                normal = -(rotation @ body_normal)
                extra_b = np.cross(normal, displacement)
            else:
                extra_a = np.cross(normal, displacement)
        center_b = displacement + pa - pb
        if self.surface_region == 'intersection' or any(isinstance(p, PlaneFacet) for p in facets):
            scores = surface_signed_scores(facets, center_b, rotation)
            if self.surface_region == 'intersection':
                scores = -scores
            owner = (_minimum_domain_index(scores) if self.domain_partition is None
                     else self.domain_partition.minimum_scores(scores))
        elif shaped:
            scores = np.column_stack([_shaped_contact_score(p, center_b, rotation) for p in facets])
            owner = (_minimum_domain_index(scores) if self.domain_partition is None
                     else self.domain_partition.minimum_scores(scores))
        else:
            owner = (contact_domain_owners(facets, center_b, rotation) if self.domain_partition is None
                     else self.domain_partition.owners(facets, center_b, rotation))
        exposed = owner == index
        torque_a = -np.cross(pa, normal) + extra_a
        torque_b = np.cross(pb, normal) + extra_b
        inverse_mass = _normal_inverse_mass(self.a, self.b, rotation, normal, torque_a, torque_b)
        result = (center_b, rotation, inverse_mass, exposed)
        if kinematics:
            return (*result, radius, normal, torque_a, torque_b)
        return result

    def relaxed_samples(self, indices, center, rotation, normal, torque_a, torque_b):
        directory = None if self.cache_directory is None else self.cache_directory / 'relaxed_poses'
        # Fixed blocks match between Sobol prefixes and their later extensions.
        boundaries = np.flatnonzero(np.diff(indices // 128)) + 1 if directory is not None else []
        outputs = [self.relaxation.samples(center[block], rotation[block], normal[block],
                   torque_a[block], torque_b[block], cache_directory=directory)
                   for block in np.split(indices, boundaries)]
        energy, factors, inertia, evaluations = zip(*outputs, strict=True)
        return np.concatenate(energy), np.concatenate(factors), np.concatenate(inertia), sum(evaluations)

    def _samples(self, facets, seed, index, power):
        key = self._key(facets, seed, index)
        path = None if self.cache_directory is None else self.cache_directory / f'{key}.npz'
        saved = self._memory.get(key)
        if saved is None and path is not None and path.exists():
            with np.load(path, allow_pickle=False) as data:
                saved = tuple(data[name] for name in ('energy', 'inverse_mass', 'exposed'))
        count = 2**power
        if saved is not None and len(saved[0]) >= count:
            return tuple(value[:count] for value in saved)
        start = 0 if saved is None else len(saved[0])
        u = qmc.Sobol(5, scramble=True, seed=seed).random_base2(power)[start:]
        center_b, rotation, inverse_mass, exposed, radius, normal, torque_a, torque_b = (
            self.surface_geometry(facets, index, u, kinematics=True))
        energy = np.zeros(len(u))
        indices = np.flatnonzero(exposed)

        def evaluate(selected):
            if self.relaxation is not None:
                values, factors, _, _ = self.relaxed_samples(selected, center_b, rotation, normal, torque_a, torque_b)
                return selected, values, factors
            xyz_b = np.einsum('nij,aj->nai', rotation[selected], self.b.coordinates_angstrom)
            xyz_b += center_b[selected, None, :]
            xyz_a = np.broadcast_to(self.a.coordinates_angstrom, (len(selected), *self.a.coordinates_angstrom.shape))
            xyz = np.concatenate((xyz_a, xyz_b), axis=1)
            values = np.asarray(self.energy(xyz), float)
            if values.shape != (len(selected),) or not np.all(np.isfinite(values)):
                raise ValueError('interaction evaluator returned invalid energy batch')
            return selected, values, inverse_mass[selected]

        batches = [indices[i:i+self.batch_size] for i in range(0, len(indices), self.batch_size)]
        if self.workers == 1:
            results = map(evaluate, batches)
            for selected, values, factors in results:
                energy[selected], inverse_mass[selected] = values, factors
        else:
            with ThreadPoolExecutor(max_workers=self.workers) as executor:
                for selected, values, factors in executor.map(evaluate, batches):
                    energy[selected], inverse_mass[selected] = values, factors
        # The existing quadrature takes the square root of this factor and
        # multiplies it by the reference area. Fold in the radial area ratio.
        if any(p.shape_a or p.shape_b for p in facets):
            inverse_mass *= (radius/facets[index].radius_angstrom)**4
        self.evaluated_configurations += len(indices)
        result = (energy, inverse_mass, exposed)
        if saved is not None:
            result = tuple(np.concatenate((old, new)) for old, new in zip(saved, result))
        self._memory[key] = result
        if path is not None:
            temporary = path.with_suffix('.tmp.npz')
            np.savez_compressed(temporary, energy=result[0], inverse_mass=result[1], exposed=result[2])
            temporary.replace(path)
        return result

    def check_surface_support(self, candidate_surfaces, *, minimum_energy_hartree,
                              energy_tolerance_hartree, seed=9327, power=10):
        """Screen the actual exposed angular support without changing the PES.

        The caller supplies the physical lower bound and its provenance. This
        finite sample can reject an extrapolation; passing is not a proof of
        global positivity or absence of additional stationary points. Samples
        are cached with the same potential/coordinate identity as flux samples.
        Internal facets with no exposed patch contribute no configurations.
        """
        surfaces = tuple(tuple(s) for s in candidate_surfaces)
        if (not surfaces or any(not s for s in surfaces)
                or not np.isfinite(minimum_energy_hartree)
                or not np.isfinite(energy_tolerance_hartree) or energy_tolerance_hartree < 0
                or not isinstance(seed, int) or seed < 0
                or not isinstance(power, int) or not 1 <= power <= 24):
            raise ValueError('finite bound, nonempty surfaces and bounded sampling budget required')
        floor = minimum_energy_hartree-energy_tolerance_hartree
        rows = []
        for surface_index, facets in enumerate(surfaces):
            if len(set(facets)) != len(facets):
                raise ValueError('duplicate facets would double-count the flux')
            for index, facet in enumerate(facets):
                self.a.validate_pivot(facet.pivot_a_angstrom)
                self.b.validate_pivot(facet.pivot_b_angstrom)
                energy, _, exposed = self._samples(facets, seed, index, power)
                values = energy[exposed]
                rows.append(dict(surface=surface_index, facet=index,
                    radius_angstrom=facet.radius_angstrom, evaluated=len(values),
                    minimum_hartree=float(np.min(values)) if len(values) else None,
                    violations=int(np.sum(values < floor))))
        return dict(schema='matrix.vrc.surface-support.v1', potential_id=self.potential_id,
            lower_energy_bound_hartree=floor, seed=seed, power=power, facets=rows,
            field_values_not_electronic_targets=True,
            surface_support_pass=bool(any(v['evaluated'] for v in rows)
                                      and all(v['violations'] == 0 for v in rows)))

    def estimate(self, facets: Sequence[PivotFacet | PlaneFacet], temperatures_kelvin, *, seed=0,
                 min_power=8, max_power=16, replicates=8, relative_tolerance=.01,
                 absolute_tolerance_cm3_s=0.) -> FluxEstimate:
        facets = tuple(facets)
        temperatures = np.asarray(temperatures_kelvin, float)
        if not facets or temperatures.ndim != 1 or not temperatures.size or np.any(~np.isfinite(temperatures)) or np.any(temperatures <= 0):
            raise ValueError('nonempty facets and positive finite temperatures required')
        if (not all(isinstance(v, int) for v in (seed, min_power, max_power, replicates))
                or seed < 0 or not 1 <= min_power <= max_power <= 24 or replicates < 2
                or not np.isfinite(relative_tolerance) or relative_tolerance <= 0
                or not np.isfinite(absolute_tolerance_cm3_s) or absolute_tolerance_cm3_s < 0):
            raise ValueError('invalid bounded quadrature budget or tolerance')
        if len(set(facets)) != len(facets):
            raise ValueError('duplicate facets would double-count the flux')
        for facet in facets:
            self.a.validate_pivot(facet.pivot_a_angstrom)
            self.b.validate_pivot(facet.pivot_b_angstrom)
        # Independent scramble streams; the same streams are reused for candidate surfaces.
        seeds = [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(seed).spawn(replicates)]
        beta = HARTREE_J/(Boltzmann*temperatures)
        before = self.evaluated_configurations
        for power in range(min_power, max_power+1):
            estimates = np.zeros((replicates, len(temperatures)))
            contact_estimates = np.zeros((replicates, len(facets), len(temperatures)))
            coarse = np.zeros_like(estimates)
            fractions = np.zeros(len(facets))
            for replicate, stream in enumerate(seeds):
                for index, facet in enumerate(facets):
                    energy, inverse_mass, exposed = self._samples(facets, stream, index, power)
                    fractions[index] += np.mean(exposed)/replicates
                    logweight = (-energy[:, None]*beta[None, :]
                        + .5*np.log(Boltzmann*temperatures[None, :]*inverse_mass[:, None]/(2*np.pi)))
                    logweight[~exposed] = -np.inf
                    logarea = np.log(4*np.pi*(facet.radius_angstrom*1.e-10)**2*1.e6)
                    with np.errstate(over='raise', invalid='raise'):
                        contribution = np.exp(logarea + logsumexp(logweight, axis=0)-np.log(len(energy)))
                        contact_estimates[replicate, index] = contribution
                        estimates[replicate] += contribution
                        half = len(energy)//2
                        coarse[replicate] += np.exp(logarea + logsumexp(logweight[:half], axis=0)-np.log(half))
            if self.normalization is not None:
                multiplier = self.normalization.canonical_factor(temperatures)
                estimates *= multiplier
                contact_estimates *= multiplier
                coarse *= multiplier
            rates = estimates.mean(axis=0)
            errors = estimates.std(axis=0, ddof=1)/np.sqrt(replicates)
            changes = abs(rates-coarse.mean(axis=0))
            tolerance = absolute_tolerance_cm3_s+relative_tolerance*abs(rates)
            # An unobserved exposed patch is unresolved, never a certified zero rate.
            converged = bool(np.all(rates > 0) and np.all(2*errors <= tolerance)
                             and np.all(changes <= tolerance))
            if converged:
                break
        return FluxEstimate(tuple(temperatures), tuple(rates), tuple(errors), tuple(changes),
            converged, power, replicates, tuple(fractions), self.evaluated_configurations-before,
            self.potential_id, scope=(_RIGID_SCOPE if self.relaxation is None
                else f'canonical relaxed-fragment positive flux ({self.relaxation.mode})'),
            contact_replicate_rates_cm3_molecule_s=tuple(
                tuple(tuple(v) for v in row) for row in contact_estimates))

    def variational_search(self, candidate_surfaces, temperatures_kelvin, *, seed=0,
                           production_settings=None, **settings):
        """Grid variational selection, followed by independent production scrambles.

        The candidate grid must span the bottleneck. An endpoint optimum is
        reported as such and is not automatically extended or declared global.
        """
        temperatures_kelvin = tuple(temperatures_kelvin)
        candidates = tuple(tuple(surface) for surface in candidate_surfaces)
        if not candidates:
            raise ValueError('at least one candidate surface required')
        pilot = [self.estimate(surface, temperatures_kelvin, seed=seed, **settings) for surface in candidates]
        selected = np.argmin([p.rates_cm3_molecule_s for p in pilot], axis=0)
        production_options = {**settings, **(production_settings or {})}
        if 'seed' in production_options:
            raise ValueError('production seed is owned by independent VRC stream selection')
        production_indices = {int(i): np.flatnonzero(selected==i).tolist() for i in np.unique(selected)}
        production = {i: self.estimate(candidates[i],
            [temperatures_kelvin[t] for t in indices], seed=seed+1, **production_options)
            for i,indices in production_indices.items()}
        # A very high-flux surface need not reach the relative precision of the
        # bottleneck. Retain every candidate whose empirical error interval can
        # overlap the best upper interval at any requested temperature.
        rate = np.array([p.rates_cm3_molecule_s for p in pilot])
        uncertainty = np.array([2*np.asarray(p.standard_errors_cm3_molecule_s)
            + np.asarray(p.level_changes_cm3_molecule_s) for p in pilot])
        best_upper = np.min(rate+uncertainty,axis=0)
        competitive = np.any(rate-uncertainty <= best_upper,axis=1)
        resolved = all(p.converged for p,needed in zip(pilot,competitive) if needed)
        return dict(schema='matrix.vrc.canonical-search.v1', pilot=pilot,
            selected_indices=selected.tolist(), production=production,
            production_temperature_indices=production_indices,
            boundary_optima=[bool(i in (0, len(candidates)-1)) for i in selected],
            rates_cm3_molecule_s=[production[int(i)].rates_cm3_molecule_s[
                production_indices[int(i)].index(t)] for t,i in enumerate(selected)],
            competitive_indices=np.flatnonzero(competitive).tolist(),
            screened_indices=np.flatnonzero(~competitive).tolist(),
            screening_rule='empirical 2-SE plus prefix-change intervals; not rigorous bounds',
            converged=resolved and all(p.converged for p in production.values()))
