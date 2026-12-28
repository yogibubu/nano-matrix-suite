"""Rigid first-entry Keck checks using the existing VRC and MIFUNE owners.

One flux-conditioned launch and its reversed momenta form one statistical
sample. Unfinished samples retain binary bounds; they are never censored.
The propagator remains MIFUNE, and the potential/evaluator is supplied by
the caller with an explicit physical identity.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta

from .vrc_basins import CaptureBasinCore
from .vrc_dynamics import update_persistent_fate
from .vrc_enclosure import enclosed_capture_poses
from .vrc_tst import PivotFacet, surface_signed_scores

PROTOCOL_SCHEMA = 'matrix.bane.keck_protocol.v1'
TRACKER_SCHEMA = 'matrix.bane.keck_pair_tracker.v1'


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f'not a JSON value: {type(value).__name__}')


def _encoded(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      allow_nan=False, default=_json_value).encode()


def _digest(value):
    return hashlib.sha256(_encoded(value)).hexdigest()


def _integer_indices(value, name):
    array = np.asarray(value)
    if array.size and (array.dtype.kind not in 'iu' or array.dtype.kind == 'b'):
        raise ValueError(f'{name} must contain integer indices')
    return np.asarray(value, dtype=int)


def _sphere_family(records):
    families = []
    for surface in records:
        facets = []
        for definition in surface:
            spec = dict(definition)
            if spec.pop('kind', 'sphere') != 'sphere':
                raise ValueError('Keck first entry requires closed spherical unions')
            facets.append(PivotFacet(**spec))
        if not facets or len(set(facets)) != len(facets):
            raise ValueError('a capture surface requires distinct finite facets')
        families.append(tuple(facets))
    return tuple(families)


@dataclass(frozen=True)
class CommitmentBoundary:
    name: str
    inner_radii_angstrom: tuple[float, ...]
    maximum_energy_hartree: float
    escape_angstrom: float


class KeckCaptureClassifier:
    """Immutable, versioned geometric/energetic commitment protocol.

    Cartesian geometries use original molecular atom order and Angstrom.
    Observations are ``[V/Eh, all A--B nuclear distances/Angstrom]`` in the
    supplied fragment order. Arbitrary displaced spherical pivots use the
    existing rigid-pose and signed-surface evaluators.
    """

    def __init__(self, specification, *, binding=None, allow_legacy=False,
                 rigidity_tolerance_angstrom=2.e-5):
        original = json.loads(_encoded(specification))
        self.legacy_protocol_id = None
        if original.get('schema') != PROTOCOL_SCHEMA:
            if not allow_legacy or 'schema' in original:
                raise ValueError(f'expected {PROTOCOL_SCHEMA}; legacy import must be explicit')
            self.legacy_protocol_id = hashlib.sha256(json.dumps(original, sort_keys=True).encode()).hexdigest()
            original['schema'] = PROTOCOL_SCHEMA
        if original.get('estimator', 'keck_binary') != 'keck_binary':
            raise ValueError('a flux-side estimator is not a binary Keck first-entry check')
        for name in ('potential_id', 'model_sha256'):
            if not isinstance(original.get(name), str) or not original[name]:
                raise ValueError(f'explicit {name} required')
        groups = tuple(tuple(_integer_indices(g, 'fragment').tolist()) for g in original['fragments'])
        order = np.array([i for g in groups for i in g])
        if (len(groups) != 2 or any(not g for g in groups)
                or not np.array_equal(np.sort(order), np.arange(len(order)))):
            raise ValueError('two disjoint fragments must cover the original atom order')
        if len(original['model_sha256']) != 64 or any(c not in '0123456789abcdef' for c in original['model_sha256']):
            raise ValueError('model_sha256 must identify the exact model bytes')
        self.fragments, self.atom_order = groups, order
        self.nuclear_distance_count = len(groups[0])*len(groups[1])
        self.binding = binding
        if binding is not None and groups != tuple(tuple(int(i)-1 for i in g) for g in binding.fragment_atoms):
            raise ValueError('capture protocol and frozen binding use different atom orders')
        columns = _integer_indices(original.get('contact_observation_columns', ()), 'contact')
        inner_columns = _integer_indices(original['inner_distance_columns'], 'inner')
        for name, indices in (('contact', columns), ('inner', inner_columns)):
            if (indices.ndim != 1 or len(np.unique(indices)) != len(indices)
                    or np.any(indices < 0) or np.any(indices >= self.nuclear_distance_count)):
                raise ValueError(f'invalid {name} nuclear-distance columns')
        if not len(inner_columns):
            raise ValueError('at least one inner distance required')
        boundaries = []
        for record in original['cases']:
            radii = np.asarray(record['inner_radii_angstrom'], float)
            energy, escape = float(record['maximum_energy_hartree']), float(record['escape_angstrom'])
            if (not isinstance(record['name'], str) or not record['name']
                    or radii.shape != (len(inner_columns),) or not np.isfinite(radii).all()
                    or np.any(radii <= 0) or not np.isfinite([energy, escape]).all()
                    or energy > 0 or escape <= radii.max() or record.get('persistence_fs', 0.) != 0):
                raise ValueError('positive finite first-entry geometry and attractive energy required')
            boundaries.append(CommitmentBoundary(record['name'], tuple(radii), energy, escape))
        names = tuple(c.name for c in boundaries)
        if not names or len(set(names)) != len(names) or original['primary'] not in names:
            raise ValueError('distinct commitment cases and an explicit primary case required')
        enclosing = np.asarray(original.get('enclosing_surface_radii_angstrom', []), float)
        if enclosing.size == 0:
            enclosing = np.empty((0, len(columns)))
        if (enclosing.ndim != 2 or enclosing.shape[1] != len(columns)
                or not np.isfinite(enclosing).all() or np.any(enclosing <= 0)):
            raise ValueError('enclosing radius vectors must match the chemical contact columns')
        self.additional_surfaces = _sphere_family(original.get('additional_enclosing_surfaces', []))
        launch_records = original.get('launch_surface_facets')
        self.launch_surface = None if launch_records is None else _sphere_family([launch_records])[0]
        if (self.additional_surfaces or self.launch_surface) and binding is None:
            raise ValueError('displaced-pivot surfaces require their frozen molecular binding')
        if self.launch_surface is None:
            radius = float(original['radius_angstrom'])
            if not len(columns) or not np.isfinite(radius) or radius <= 0:
                raise ValueError('an explicit launch surface or positive atomic-contact radius required')
            if any(c.escape_angstrom <= radius for c in boundaries):
                raise ValueError('separated-reactant boundaries must lie outside the launch surface')
        else:
            radius = None
        if not len(enclosing) and not self.additional_surfaces:
            raise ValueError('explicit variational enclosure required for the capture target')
        if not np.isfinite(rigidity_tolerance_angstrom) or rigidity_tolerance_angstrom <= 0:
            raise ValueError('positive rigid-geometry tolerance required')
        self.cases, self.case_names, self.primary = tuple(boundaries), names, original['primary']
        self.contact_columns, self.inner_columns = columns.copy(), inner_columns.copy()
        self.enclosing, self.launch_radius = enclosing.copy(), radius
        self.inner_radii = np.array([c.inner_radii_angstrom for c in boundaries])
        self.energy_limits = np.array([c.maximum_energy_hartree for c in boundaries])
        self.escape_radii = np.array([c.escape_angstrom for c in boundaries])
        for array in (self.atom_order, self.contact_columns, self.inner_columns, self.enclosing,
                      self.inner_radii, self.energy_limits, self.escape_radii):
            array.flags.writeable = False
        self.rigidity_tolerance_angstrom = float(rigidity_tolerance_angstrom)
        self._specification = _encoded(original)
        self.protocol_id = hashlib.sha256(self._specification).hexdigest()
        owners = (CaptureBasinCore, enclosed_capture_poses, surface_signed_scores, update_persistent_fate)
        self.implementation_id = hashlib.sha256(Path(__file__).read_bytes()+
            b''.join(Path(inspect.getfile(owner)).read_bytes() for owner in owners)).hexdigest()
        self.potential_id, self.model_sha256 = original['potential_id'], original['model_sha256']
        refs = np.asarray(original['references_angstrom'], float)
        energies = np.asarray(original['reference_energies_hartree'], float)
        self.core = CaptureBasinCore(refs, energies, groups)
        observation = np.array([self.core.observation(x, e) for x, e in zip(refs, energies, strict=True)])
        inner, _, _ = self.candidate_masks(observation, geometries_angstrom=refs)
        margins = (self.inner_radii[None]-observation[:, None, 1+self.inner_columns]).max(2).min(0)
        binding_margins = (self.energy_limits[None]-energies[:, None]).min(0)
        self.reference_coverage = {name: dict(all_inside=bool(inner[:, k].all()),
            minimum_radial_margin_angstrom=float(margins[k]),minimum_binding_margin_hartree=float(binding_margins[k]),
            strict_core_neighborhood=bool(margins[k] > self.rigidity_tolerance_angstrom and binding_margins[k] > 0))
            for k, name in enumerate(names)}
        primary = self.reference_coverage[self.primary]
        if not primary['all_inside'] or not primary['strict_core_neighborhood']:
            raise ValueError('primary absorber must contain a finite neighborhood of every reference minimum')

    def to_dict(self):
        return json.loads(self._specification)

    def observations(self, geometries_angstrom, energies_hartree):
        xyz, energy = np.asarray(geometries_angstrom, float), np.atleast_1d(np.asarray(energies_hartree, float))
        if (xyz.ndim != 3 or xyz.shape[1:] != (len(self.atom_order), 3) or energy.shape != (len(xyz),)
                or not np.isfinite(xyz).all() or not np.isfinite(energy).all()):
            raise ValueError('finite original-order geometries and one interaction energy per frame required')
        return np.array([self.core.observation(x, e) for x, e in zip(xyz, energy, strict=True)])

    def candidate_masks(self, observations, *, geometries_angstrom=None):
        values = np.atleast_2d(np.asarray(observations, float))
        if values.shape[1] != 1+self.nuclear_distance_count or not np.isfinite(values).all() or np.any(values[:, 1:] < 0):
            raise ValueError('finite energy and the complete nuclear-distance observation required')
        distances = values[:, 1:]
        poses = None
        if self.additional_surfaces or self.launch_surface:
            if geometries_angstrom is None:
                raise ValueError('Cartesian frames required to evaluate displaced pivots')
            xyz = np.asarray(geometries_angstrom, float)
            if len(xyz) != len(values):
                raise ValueError('Cartesian frames and observations must align')
            poses = enclosed_capture_poses(self.binding, xyz,
                rigidity_tolerance_angstrom=self.rigidity_tolerance_angstrom)
        if self.launch_surface is None:
            launch_inside = distances[:, self.contact_columns].min(1) < self.launch_radius
        else:
            launch_inside = surface_signed_scores(self.launch_surface, *poses).min(1) < 0
        common = launch_inside.copy()
        if len(self.enclosing):
            common &= np.all(np.any(distances[:, None, self.contact_columns] < self.enclosing[None], axis=2), axis=1)
        for surface in self.additional_surfaces:
            common &= surface_signed_scores(surface, *poses).min(1) < 0
        inner = np.any(distances[:, None, self.inner_columns] <= self.inner_radii[None], axis=2)
        inner &= (values[:, 0, None] < self.energy_limits[None]) & common[:, None]
        forward = np.broadcast_to(~launch_inside[:, None], inner.shape)
        reverse = distances.min(1)[:, None] >= self.escape_radii[None]
        if np.any(inner & (forward | reverse)):
            raise ValueError('capture and terminal outer regions overlap')
        return inner, forward, reverse


def keck_binary_bounds(forward, backward):
    valid = {None, 'unresolved', 'complex_core', 'launch_recrossed', 'reactants', 'below_asymptote', 'not_required'}
    if forward not in valid or backward not in valid:
        raise ValueError('unknown first-passage outcome')
    if forward in ('launch_recrossed', 'reactants', 'below_asymptote') or backward in ('complex_core', 'below_asymptote'):
        return 0, 0
    if forward == 'complex_core' and backward == 'reactants':
        return 1, 1
    if 'not_required' in (forward, backward):
        raise ValueError('an unnecessary branch requires an already decisive zero companion')
    return 0, 1


class KeckPairTracker:
    """First events for both branches, with explicit undecided pair weights."""

    def __init__(self, classifier, *, below_asymptote=False):
        self.classifier = classifier
        self.fates = {s: {name: None for name in classifier.case_names} for s in (1, -1)}
        self.times_fs = {s: {} for s in (1, -1)}
        self.last_step = {s: 0 for s in (1, -1)}
        self.time_step_fs = None
        if below_asymptote:
            self.fates = {s: dict.fromkeys(classifier.case_names, 'below_asymptote') for s in (1, -1)}

    def replay(self, sign, observations, *, first_step, time_step_fs, geometries_angstrom=None,
               close_pair=False):
        if type(sign) is not int or sign not in (1, -1) or type(first_step) is not int or first_step != self.last_step[sign]+1:
            raise ValueError('each branch must replay a contiguous observation prefix')
        if not np.isfinite(time_step_fs) or time_step_fs <= 0:
            raise ValueError('positive nominal observation time step required')
        if self.time_step_fs is not None and self.time_step_fs != time_step_fs:
            raise ValueError('observation time step changed during first-passage replay')
        self.time_step_fs = float(time_step_fs)
        values = np.atleast_2d(observations)
        if not len(values):
            raise ValueError('at least one observation required')
        inner, plus, minus = self.classifier.candidate_masks(values, geometries_angstrom=geometries_angstrom)
        outer = plus if sign == 1 else minus
        for k, name in enumerate(self.classifier.case_names):
            if self.fates[sign][name] is not None:
                continue
            hit = np.flatnonzero(inner[:, k] | outer[:, k])
            if len(hit):
                index = int(hit[0])
                terminal = 'complex_core' if inner[index, k] else 'launch_recrossed' if sign == 1 else 'reactants'
                event = update_persistent_fate(None, None, terminal, 1)
                self.fates[sign][name] = event['terminal']
                self.times_fs[sign][name] = (first_step+index)*time_step_fs
        self.last_step[sign] += len(values)
        if close_pair:
            self.close_decided()

    def close_decided(self):
        for name in self.classifier.case_names:
            if keck_binary_bounds(self.fates[1][name], self.fates[-1][name]) == (0, 0):
                for sign in (1, -1):
                    if self.fates[sign][name] is None:
                        self.fates[sign][name] = 'not_required'

    def branch_required(self, sign):
        if sign not in (1, -1):
            raise ValueError('branch sign must be +1 or -1')
        return any(v is None for v in self.fates[sign].values())

    def bounds(self):
        return {name: keck_binary_bounds(self.fates[1][name], self.fates[-1][name])
                for name in self.classifier.case_names}

    def to_dict(self):
        return dict(schema=TRACKER_SCHEMA, protocol_id=self.classifier.protocol_id,
            implementation_id=self.classifier.implementation_id, time_step_fs=self.time_step_fs,
            last_step={str(k): v for k, v in self.last_step.items()},
            fates={str(k): dict(v) for k, v in self.fates.items()},
            times_fs={str(k): dict(v) for k, v in self.times_fs.items()})

    @classmethod
    def from_dict(cls, value, classifier):
        if (value.get('schema') != TRACKER_SCHEMA or value.get('protocol_id') != classifier.protocol_id
                or value.get('implementation_id') != classifier.implementation_id):
            raise ValueError('changed classifier requires replay of saved Cartesian frames')
        result = cls(classifier)
        result.time_step_fs = value['time_step_fs']
        for sign in (1, -1):
            fates, times = value['fates'][str(sign)], value['times_fs'][str(sign)]
            if set(fates) != set(classifier.case_names) or not set(times) <= set(fates):
                raise ValueError('restart commitment cases changed')
            step = value['last_step'][str(sign)]
            if type(step) is not int or step < 0 or any(not np.isfinite(t) or t <= 0 for t in times.values()):
                raise ValueError('invalid restart first-entry times or step counters')
            allowed = {None, 'complex_core', 'below_asymptote', 'not_required',
                       'launch_recrossed' if sign == 1 else 'reactants'}
            if any(fate not in allowed for fate in fates.values()):
                raise ValueError('restart terminal belongs to a different branch')
            if any(fate in ('complex_core', 'launch_recrossed', 'reactants') and name not in times
                   for name, fate in fates.items()):
                raise ValueError('observed terminal requires its first-entry time')
            result.fates[sign], result.times_fs[sign], result.last_step[sign] = dict(fates), dict(times), step
        result.bounds()  # Validate terminal combinations, including not_required.
        if (any(result.last_step.values()) or any(result.times_fs.values())) and (result.time_step_fs is None or not np.isfinite(result.time_step_fs) or result.time_step_fs <= 0):
            raise ValueError('restart observations require a positive time step')
        for sign in (1, -1):
            for name, time in result.times_fs[sign].items():
                if time > result.last_step[sign]*result.time_step_fs+1e-9 or result.fates[sign][name] in (None, 'not_required', 'below_asymptote'):
                    raise ValueError('restart first event is incompatible with its branch history')
        return result


def summarize_keck_pairs(launch_ids, records, *, case_names, primary, positive_launch_flux,
                         reference_vrc_rate, flux_convention, confidence=.95, target_half_width=.05):
    """Conservative fixed-sample binomial envelopes, including missing paths.

    ``records`` maps each unique original launch ID to case ``(lower,upper)``
    bounds. Missing launches/cases retain (0,1). The supplied flux is one-way;
    one momentum-reversed pair contributes one indicator and one denominator.
    Intervals condition on the specified launch measure and normalization.
    """
    ids, names = tuple(launch_ids), tuple(case_names)
    if (len(ids) < 2 or len(set(ids)) != len(ids) or any(not isinstance(i, str) or not i for i in ids)
            or not names or any(not isinstance(n, str) or not n for n in names) or len(set(names)) != len(names) or primary not in names
            or not set(records) <= set(ids) or flux_convention != 'one_way'
            or not np.isfinite([positive_launch_flux, reference_vrc_rate, confidence, target_half_width]).all()
            or min(positive_launch_flux, reference_vrc_rate, target_half_width) <= 0 or not 0 < confidence < 1):
        raise ValueError('fixed unique launches, one-way flux and positive explicit normalization required')
    if any(not isinstance(row, dict) or not set(row) <= set(names) for row in records.values()):
        raise ValueError('record contains unknown commitment cases')
    n, factor, alpha = len(ids), positive_launch_flux/reference_vrc_rate, (1-confidence)/2
    vectors, cases = {}, {}
    for name in names:
        bounds = np.array([records.get(i, {}).get(name, (0, 1)) for i in ids], float)
        if (bounds.shape != (n, 2) or not np.isfinite(bounds).all()
                or np.any((bounds != 0) & (bounds != 1)) or np.any(bounds[:, 0] > bounds[:, 1])):
            raise ValueError('Keck samples require binary or unresolved bounds, never clipped weights')
        lo, hi = bounds[:, 0], bounds[:, 1]
        low, high = int(lo.sum()), int(hi.sum())
        interval = [factor*(0. if low == 0 else float(beta.ppf(alpha, low, n-low+1))),
                    factor*(1. if high == n else float(beta.ppf(1-alpha, high+1, n-high)))]
        row = dict(successes_lower=low, successes_upper=high,
            reactivity_bounds=[float(lo.mean()), float(hi.mean())],
            rate_bounds_cm3_molecule_s=[float(positive_launch_flux*lo.mean()), float(positive_launch_flux*hi.mean())],
            recrossing_factor_bounds=[float(factor*lo.mean()), float(factor*hi.mean())],
            unresolved=[i for i, a, b in zip(ids, lo, hi, strict=True) if a != b],
            binomial_confidence_interval=interval, confidence_level=confidence,
            interval_half_width=(interval[1]-interval[0])/2)
        row['precision_pass'] = row['interval_half_width'] <= target_half_width
        if np.array_equal(lo, hi):
            row.update(recrossing_factor=float(factor*lo.mean()),
                standard_error=float(factor*lo.std(ddof=1)/np.sqrt(n)))
        vectors[name], cases[name] = bounds, row
    controls = {}
    for name in names:
        if name == primary:
            continue
        bounds, base = vectors[name], vectors[primary]
        change = np.column_stack((bounds[:, 0]-base[:, 1], bounds[:, 1]-base[:, 0]))*factor
        means = change.mean(0)
        # For every assignment of unfinished paired indicators, sample
        # variance <= sum(max(|lower|, |upper|)^2)/(n-1). This supplies a
        # conservative paired two-SE bound without assuming random censoring.
        se_bound = float(np.sqrt(np.max(np.abs(change), axis=1).dot(
            np.max(np.abs(change), axis=1))/(n*(n-1))))
        stability_bound = float(np.max(np.abs(means))+2*se_bound)
        entry = dict(paired_change_bounds=means.tolist(),
            standard_error_upper_bound=se_bound,
            absolute_change_plus_two_SE_upper_bound=stability_bound,
            stability_pass=stability_bound <= target_half_width)
        if np.array_equal(change[:, 0], change[:, 1]):
            mean, se = float(change[:, 0].mean()), float(change[:, 0].std(ddof=1)/np.sqrt(n))
            entry.update(paired_change=mean, standard_error=se,
                stability_pass=abs(mean)+2*se <= target_half_width)
        controls[name] = entry
    return dict(schema='matrix.bane.keck_summary.v1', requested_pairs=n, primary=primary, cases=cases,
        paired_boundary_controls=controls, positive_launch_flux=positive_launch_flux,
        reference_vrc_rate=reference_vrc_rate, flux_convention=flux_convention,
        no_recrossing_reference=1., target_half_width=target_half_width,
        all_case_precision_pass=all(v['precision_pass'] for v in cases.values()),
        all_boundary_controls_pass=bool(controls) and all(v['stability_pass'] for v in controls.values()),
        qualified=False, qualification_scope='Sampling precision, boundary dependence and PES qualification are separate checks.')


def run_keck_analysis(request_path):
    """Portable BANE-B analysis of explicitly fingerprinted binary records."""
    source = Path(request_path).resolve()
    request = json.loads(source.read_text())
    if request.get('schema') != 'matrix.bane.keck_analysis_request.v1':
        raise ValueError('expected matrix.bane.keck_analysis_request.v1')
    path = source.parent/request['records_file']
    if hashlib.sha256(path.read_bytes()).hexdigest() != request['records_sha256']:
        raise ValueError('Keck records changed after request construction')
    data = json.loads(path.read_text())
    if data.get('schema') != 'matrix.bane.keck_records.v1' or data['potential_id'] != request['potential_id']:
        raise ValueError('Keck records require the declared physical interaction')
    records = {}
    for row in data['records']:
        sample = row['launch_id']
        if sample in records:
            raise ValueError('duplicate launch record; phase weights cannot be counted twice')
        records[sample] = row['cases']
    result = summarize_keck_pairs(data['launch_ids'], records, case_names=data['case_names'],
        primary=data['primary'], positive_launch_flux=request['positive_launch_flux'],
        reference_vrc_rate=request['reference_vrc_rate'], flux_convention=request['flux_convention'],
        confidence=request.get('confidence', .95), target_half_width=request.get('target_half_width', .05))
    result.update(potential_id=request['potential_id'], records_sha256=request['records_sha256'],
        request_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    return result


def _mifune_identity(classifier, propagator, force_implementation_id, energy_tolerance):
    from matrix_mifune.rigid import RigidBodyVelocityVerlet, RigidBodyCollisionGuard
    from matrix_mifune.runner import run_dynamics
    if not isinstance(force_implementation_id, str) or not force_implementation_id:
        raise ValueError('explicit force implementation identity required')
    bare = propagator.propagator if type(propagator) is RigidBodyCollisionGuard else propagator
    if type(bare) is not RigidBodyVelocityVerlet or bare.reflecting_boundary is not None:
        raise ValueError('Keck histories require unconfined NVE MIFUNE velocity Verlet')
    if not np.isfinite(energy_tolerance) or energy_tolerance <= 0:
        raise ValueError('positive finite global energy tolerance required')
    guard = {}
    if type(propagator) is RigidBodyCollisionGuard:
        for name in ('minimum_interbody_distance_bohr', 'maximum_temperature_kelvin',
                     'maximum_total_energy_increase_hartree', 'maximum_subdivisions',
                     'maximum_energy_error_rate_hartree_per_atomic_time', 'energy_roundoff_allowance_hartree'):
            value = getattr(propagator, name)
            guard[name] = 'unbounded' if value == float('inf') else value
    return dict(potential_id=classifier.potential_id, model_sha256=classifier.model_sha256,
        force_implementation_id=force_implementation_id, time_step_atomic=bare.time_step_atomic,
        collision_guard=guard, maximum_global_energy_drift_hartree=energy_tolerance,
        owner_sha256={owner.__name__: hashlib.sha256(Path(inspect.getfile(owner)).read_bytes()).hexdigest()
            for owner in (RigidBodyVelocityVerlet, run_dynamics)},
        keck_owner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


class KeckDynamicsSession:
    """Restartable pair orchestration; all propagation is owned by MIFUNE.

    ``states`` contains evaluated, momentum-reversed launch states keyed by
    +1 and -1, with atoms in fragment order. ``advance`` uses an absolute step
    ceiling, preserving initial energies across resumes. The frame sink can
    retain every original-order Cartesian frame for later reclassification.
    Atomic checkpoint persistence and signal handling belong to the caller.
    """

    @classmethod
    def from_launch(cls, classifier, states, evaluator, propagator, *, launch_id,
                    force_implementation_id, maximum_energy_drift_hartree=1.e-6):
        from matrix_mifune.rigid import validate_rigid_body_restart, _rigid_diagnostics
        if getattr(classifier, 'requires_execution_lock', False) and not classifier.production_ready:
            raise ValueError('immutable trajectory protocol requires a passed execution lock')
        if not isinstance(launch_id, str) or not launch_id or set(states) != {1, -1}:
            raise ValueError('one explicit launch identity and two reversed states required')
        result = cls()
        result.classifier, result.launch_id = classifier, launch_id
        result._evaluator = evaluator
        result.identity = _mifune_identity(classifier, propagator, force_implementation_id,
                                           maximum_energy_drift_hartree)
        result.states = {sign: validate_rigid_body_restart(state, evaluator) for sign, state in states.items()}
        for state in result.states.values():
            if tuple(len(g) for g in state.topology.body_coordinates_bohr) != tuple(map(len, classifier.fragments)):
                raise ValueError('MIFUNE rigid bodies must follow the declared fragment partition')
        plus, minus = result.states[1], result.states[-1]
        if any(state.step != 0 or state.time_atomic != 0 for state in result.states.values()):
            raise ValueError('a launch must start at step and time zero; use from_dict for continuation')
        if (_encoded(plus.topology.state_dict()) != _encoded(minus.topology.state_dict())
                or not np.array_equal(plus.mobile_bodies, minus.mobile_bodies)
                or not np.array_equal(plus.atomic_coordinates_bohr(), minus.atomic_coordinates_bohr())
                or not np.array_equal(plus.linear_velocities_bohr_per_atomic_time, -minus.linear_velocities_bohr_per_atomic_time)
                or not np.array_equal(plus.angular_momenta_atomic, -minus.angular_momenta_atomic)):
            raise ValueError('paired launch states must have identical geometry and reversed momenta')
        result.initial_total_energies = {sign: _rigid_diagnostics(state).total_energy_hartree
            for sign, state in result.states.items()}
        if not np.isfinite(list(result.initial_total_energies.values())).all():
            raise ValueError('nonfinite launch energy')
        result.maximum_drifts = {1: 0., -1: 0.}
        result.tracker = KeckPairTracker(classifier, below_asymptote=(
            getattr(classifier, 'below_asymptote_shortcut', True) and result.initial_total_energies[1] < 0))
        return result

    def to_dict(self):
        value = dict(schema='matrix.bane.keck_dynamics_checkpoint.v1', launch_id=self.launch_id,
            physical_identity=self.identity, tracker=self.tracker.to_dict(),
            states={str(sign): state.state_dict() for sign, state in self.states.items()},
            initial_total_energies={str(k): v for k, v in self.initial_total_energies.items()},
            maximum_drifts={str(k): v for k, v in self.maximum_drifts.items()})
        # Enforce portable finite JSON; no pickle or implicit object reconstruction.
        return json.loads(_encoded(value))

    @classmethod
    def from_dict(cls, value, classifier, evaluator, propagator, *, launch_id,
                  force_implementation_id, maximum_energy_drift_hartree=1.e-6):
        from matrix_mifune.rigid import RigidBodyState, validate_rigid_body_restart, _rigid_diagnostics
        if getattr(classifier, 'requires_execution_lock', False) and not classifier.production_ready:
            raise ValueError('immutable trajectory protocol requires a passed execution lock')
        identity = _mifune_identity(classifier, propagator, force_implementation_id, maximum_energy_drift_hartree)
        if (value.get('schema') != 'matrix.bane.keck_dynamics_checkpoint.v1'
                or value.get('launch_id') != launch_id or value.get('physical_identity') != identity):
            raise ValueError('incompatible physical/numerical checkpoint or original launch')
        result = cls()
        result.classifier, result.launch_id, result.identity = classifier, launch_id, identity
        result._evaluator = evaluator
        result.tracker = KeckPairTracker.from_dict(value['tracker'], classifier)
        result.states, result.initial_total_energies, result.maximum_drifts = {}, {}, {}
        from scipy.constants import physical_constants
        fs_per_atomic_time = physical_constants['atomic unit of time'][0]*1.e15
        for sign in (1, -1):
            state = validate_rigid_body_restart(RigidBodyState.from_state_dict(value['states'][str(sign)]), evaluator)
            initial, drift = value['initial_total_energies'][str(sign)], value['maximum_drifts'][str(sign)]
            if (not np.isfinite([initial, drift]).all() or not 0 <= drift <= maximum_energy_drift_hartree
                    or state.step != result.tracker.last_step[sign]
                    or abs(state.time_atomic-state.step*identity['time_step_atomic']) > 1.e-7+5.e-12*abs(state.time_atomic)
                    or abs(_rigid_diagnostics(state).total_energy_hartree-initial) > maximum_energy_drift_hartree):
                raise ValueError('checkpoint dynamics, observations or energy history disagree')
            if state.step and not np.isclose(result.tracker.time_step_fs,
                    identity['time_step_atomic']*fs_per_atomic_time, rtol=1.e-12, atol=0):
                raise ValueError('checkpoint observation clock differs from MIFUNE')
            result.states[sign], result.initial_total_energies[sign], result.maximum_drifts[sign] = state, initial, drift
        return result

    def advance(self, evaluator, propagator, *, maximum_steps, frame_sink=None, checkpoint_sink=None,
                stop_requested=None, block_steps=128):
        from matrix_mifune.runner import run_dynamics
        from scipy.constants import physical_constants
        if (type(maximum_steps) is not int or maximum_steps < 0
                or type(block_steps) is not int or not 1 <= block_steps <= 128):
            raise ValueError('nonnegative absolute step ceiling and block size 1..128 required')
        identity = _mifune_identity(self.classifier, propagator,
            self.identity['force_implementation_id'], self.identity['maximum_global_energy_drift_hartree'])
        if identity != self.identity or evaluator is not self._evaluator:
            raise ValueError('MIFUNE controls or evaluator changed during continuation; restore explicitly')
        bohr_a = physical_constants['Bohr radius'][0]*1.e10
        time_step_fs = identity['time_step_atomic']*physical_constants['atomic unit of time'][0]*1.e15
        self.tracker.close_decided()
        while not (stop_requested and stop_requested()):
            active = [s for s in (1, -1) if self.tracker.branch_required(s) and self.states[s].step < maximum_steps]
            if not active:
                break
            sign = min(active, key=lambda s: self.states[s].step)

            def audit(state, record):
                drift = abs(record.total_energy_hartree-self.initial_total_energies[sign])
                if not np.isfinite(drift) or drift > identity['maximum_global_energy_drift_hartree']:
                    raise RuntimeError('Keck global energy gate failed; no qualified outcome')
                xyz = np.empty_like(state.atomic_coordinates_bohr())
                xyz[self.classifier.atom_order] = state.atomic_coordinates_bohr()*bohr_a
                observation = self.classifier.observations(xyz[None], [record.potential_energy_hartree])
                if frame_sink is not None:
                    frame_sink(sign, state.step, xyz.copy(), observation[0].copy())
                self.tracker.replay(sign, observation, first_step=state.step,
                    time_step_fs=time_step_fs, geometries_angstrom=xyz[None], close_pair=True)
                self.states[sign] = state
                self.maximum_drifts[sign] = max(self.maximum_drifts[sign], drift)

            run_dynamics(self.states[sign], propagator, evaluator,
                steps=min(block_steps, maximum_steps-self.states[sign].step), sample_every=1,
                audit_every=1, audit=audit,
                stop_condition=lambda state, record: (not self.tracker.branch_required(sign)
                    or bool(stop_requested and stop_requested())))
            if checkpoint_sink is not None:
                checkpoint_sink(self.to_dict())
        return self.tracker.bounds()
