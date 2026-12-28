"""Variational refinement of frozen ORACLE attachment sites."""

from copy import copy
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.optimize import minimize

from .vrc_domains import ContactDomainPartition
from .vrc_tst import PivotFacet


@dataclass(frozen=True)
class PivotSite:
    """One displacement shared by the symmetry-related facet endpoints."""

    fragment: int
    facets: tuple[int, ...]
    frame: tuple[tuple[float, float, float], ...]
    paired_normal: bool = False
    active: tuple[int, ...] = (0, 1, 2)
    transports: tuple = ()
    placement_fragments: tuple[int, ...] = ()
    electronic_seeds: tuple = ()


@dataclass(frozen=True)
class PlanarPivotSite(PivotSite):
    paired_normal: bool = True


def pivot_sites(records, sites, xyz, fragments, membership, symmetry_operations=(), *, electronic_sites=()):
    """Build site orbits and their displacement spaces in the frozen frame."""
    endpoints = {}
    positions = {}
    origin = xyz.mean(axis=0)
    for record in records:
        for endpoint in record['endpoints']:
            key = (endpoint['kind'], endpoint['identifier'])
            members = ((int(key[1]),) if key[0] == 'ATOM' else sites[key[1]].members)
            endpoints.setdefault(key, (tuple(sorted(members)), set()))[1].add(record['facet_index'])
            positions[key] = (xyz[members[0]-1] if key[0] == 'ATOM'
                              else np.asarray(sites[key[1]].center_angstrom))
    masses = np.empty(len(xyz))
    for fragment_index, fragment in enumerate(fragments):
        masses[[i-1 for i, owner in membership.items() if owner == fragment_index]] = fragment.masses_amu
    operations = tuple(op for op in symmetry_operations
        if np.allclose(masses[np.asarray(op.permutation)-1], masses, rtol=0, atol=1e-8))
    remaining = dict(endpoints)
    result = []
    while remaining:
        key, (members, facets) = next(iter(remaining.items()))
        fragment = membership[members[0]]
        body = fragments[fragment].coordinates_angstrom
        _, singular, body_axes = np.linalg.svd(body, full_matrices=True)
        rank = np.count_nonzero(singular > 1e-8)
        linked = {key: np.eye(3)}
        stabilizers = []
        for op in operations:
            mapped = tuple(sorted(op.permutation[i-1] for i in members))
            rotation = np.asarray(op.rotation)
            mapped_position = (positions[key]-origin) @ rotation + origin
            tolerance = max(1e-6, 2*getattr(op, "max_deviation", 0.))
            if mapped == members and np.linalg.norm(mapped_position-positions[key]) <= tolerance:
                stabilizers.append(rotation)
            for candidate, (other, _) in remaining.items():
                if (mapped == other and candidate[0] == key[0]
                        and np.linalg.norm(mapped_position-positions[candidate]) <= tolerance):
                    linked.setdefault(candidate, rotation)
        placements = {}
        for candidate, rotation in linked.items():
            atoms, indices = remaining.pop(candidate)
            for i in indices:
                placements.setdefault((membership[atoms[0]], i), rotation)
        if rank == 0:
            continue
        points = xyz[np.asarray(members) - 1]
        centered = points - points.mean(axis=0)
        _, singular, axes = np.linalg.svd(centered, full_matrices=True)
        planar = (rank > 1 and len(singular) == 3 and singular[1] > 1e-8
                  and singular[2] < .02 * singular[1])
        normal = axes[-1] if planar else None
        seeds = [s for s in electronic_sites if key[0] == 'ATOM' and s.atom == members[0]]
        for site in seeds:
            if planar or rank < 2 or len(site.directions) != 2:
                continue
            left, right = map(np.asarray, site.directions)
            if any(np.linalg.det(rot) < -.9 and np.linalg.norm(left @ rot-right) < 1.e-5
                   for rot in stabilizers):
                normal = (left-right)/np.linalg.norm(left-right)
                planar = True
        # A normal flip leaves the symmetric pair invariant. The stabilizer
        # constrains the common in-plane displacement.
        constraints = [r.T-np.eye(3) for r in stabilizers]
        if rank == 1:
            constraints.extend(body_axes[1:])
        if planar:
            constraints.append(normal)
        if constraints:
            _, values, basis = np.linalg.svd(np.vstack(constraints), full_matrices=True)
            directions = list(basis[np.count_nonzero(values > 1e-6):])
        else:
            directions = list(np.eye(3))
        if planar:
            directions.append(normal)
        if not directions:
            continue
        frame = tuple(map(tuple, [*directions, *([np.zeros(3)] * (3-len(directions)))]))
        active = tuple(range(len(directions)))
        if planar:
            frame = tuple(map(tuple, [*directions[:-1], *([np.zeros(3)] * (3-len(directions))), normal]))
            active = (*range(len(directions)-1), 2)
        seed_parameters = []
        for site in seeds:
            for vector in site.directions:
                values = .25 * np.asarray(frame)[list(active)] @ vector
                if planar:
                    values[-1] = abs(values[-1])
                if np.linalg.norm(values) > 1.e-8 and not any(
                        kind == site.kind and np.allclose(values, previous, atol=1.e-8, rtol=0)
                        for kind, previous in seed_parameters):
                    seed_parameters.append((site.kind, tuple(values)))
        placements_order = tuple(sorted(placements))
        result.append(PivotSite(fragment, tuple(i for _, i in placements_order), frame, planar, active,
            tuple(tuple(map(tuple, placements[key])) for key in placements_order),
            tuple(owner for owner, _ in placements_order), tuple(seed_parameters)))
    return tuple(result)


def displaced_surface(initial, partition, sites, radial_scale, offsets):
    """Generate the union facets and inherit each parent's approach label."""
    displacements = {}
    for site, values in zip(sites, offsets, strict=True):
        x, y, z = np.asarray(values)
        frame = np.asarray(site.frame)
        mean = x * frame[0] + y * frame[1]
        if site.paired_normal and abs(z) > 1e-10:
            split = abs(z) * frame[2]
            variants = (mean + split, mean - split)
        else:
            variants = (mean + z * frame[2],)
        transports = site.transports or (np.eye(3),) * len(site.facets)
        owners = site.placement_fragments or (site.fragment,) * len(site.facets)
        for fragment, i, transform in zip(owners, site.facets, transports, strict=True):
            displacements[fragment, i] = tuple(v @ transform for v in variants)
    facets, ids, channels = [], [], []
    zero = (np.zeros(3),)
    seen = {}
    for i, initial_facet in enumerate(initial):
        for j, (da, db) in enumerate(product(displacements.get((0, i), zero), displacements.get((1, i), zero))):
            facet = PivotFacet(np.asarray(initial_facet.pivot_a_angstrom) + da,
                              np.asarray(initial_facet.pivot_b_angstrom) + db,
                              initial_facet.radius_angstrom * radial_scale)
            channel = partition.channel_ids[i]
            if facet in seen:
                if channel != seen[facet]:
                    raise ValueError('refinement merged two different approach domains')
                continue
            seen[facet] = channel
            facets.append(facet)
            ids.append(f'{partition.contact_ids[i]}:{j}')
            channels.append(channel)
    return tuple(facets), ContactDomainPartition(tuple(ids), tuple(channels))


def refine_pivots(engine, surfaces, temperatures, initial, partition, sites, *,
                         seed=0, pilot_power=12, pilot_replicates=4, max_evaluations=300,
                         axial_only=False, production_settings=None, support=None):
    """Refine radius and site positions with an unbounded adaptive trust region.

    Selection uses fixed common scrambles. The initial and refined surfaces
    are replayed with the same independent production scrambles. An
    unresolved gain leaves the initial surface selected.
    """
    if not isinstance(max_evaluations, int) or max_evaluations < 1:
        raise ValueError('pivot refinement requires a positive evaluation budget')
    production = dict(min_power=16, max_power=16, replicates=8)
    production.update(production_settings or {})
    if production['min_power'] != production['max_power']:
        raise ValueError('paired pivot production requires a common fixed sampling power')
    if 'seed' in production:
        raise ValueError('the pivot refinement owns the independent production seed')
    axes = [(2,) if axial_only and site.paired_normal else site.active for site in sites]
    dimensions = np.cumsum([0, *map(len, axes)])
    trial_engine = copy(engine)
    trial_engine.cache_directory = None
    trial_engine._memory = {}
    results = []
    for t, index in zip(temperatures, initial['selected_indices'], strict=True):
        anchor = surfaces[index]
        unit = anchor[0].radius_angstrom

        def geometry(parameters):
            offsets = np.zeros((len(sites), 3))
            for i, active in enumerate(axes):
                offsets[i, active] = parameters[1+dimensions[i]:1+dimensions[i+1]]
            return displaced_surface(anchor, partition, sites, 1 + parameters[0] / unit, offsets)

        def evaluate(parameters, stream, settings):
            if not np.isfinite(parameters).all() or parameters[0] <= -unit:
                return None
            try:
                facets, owner = geometry(parameters)
                for facet in facets:
                    trial_engine.a.validate_pivot(facet.pivot_a_angstrom)
                    trial_engine.b.validate_pivot(facet.pivot_b_angstrom)
            except ValueError:
                return None
            if support is not None and not support(facets):
                return None
            trial_engine.domain_partition = owner
            estimate = trial_engine.estimate(facets, [t], seed=stream, **settings)
            trial_engine._memory.clear()
            grouped = owner.aggregate(estimate.contact_replicate_rates_cm3_molecule_s, axis=1)
            if not estimate.rates_cm3_molecule_s[0] or any(np.mean(v) <= 0 for v in grouped.values()):
                return None
            return estimate, grouped, facets, owner

        pilot_settings = dict(min_power=pilot_power, max_power=pilot_power, replicates=pilot_replicates)
        origin = np.zeros(1 + dimensions[-1])
        baseline = evaluate(origin, seed, pilot_settings)
        if baseline is None:
            raise ValueError('initial ORACLE surface is outside the supported refinement domain')
        baseline_rate = baseline[0].rates_cm3_molecule_s[0]
        best_score, best = 1., origin

        def objective(parameters):
            nonlocal best_score, best
            trial = evaluate(parameters, seed, pilot_settings)
            if trial is None:
                return 1e6
            score = trial[0].rates_cm3_molecule_s[0] / baseline_rate
            if score < best_score:
                best_score, best = score, parameters.copy()
            return score

        controls = {'maxfev': max_evaluations, 'initial_tr_radius': .25, 'final_tr_radius': .01}
        radial = minimize(lambda radius: objective(np.r_[radius, origin[1:]]), [0.],
                          method='COBYQA', options=controls)
        initial_pivots = best.copy()
        optimum = minimize(objective, initial_pivots, method='COBYQA', options=controls) if sites else radial
        evaluations = radial.nfev + (optimum.nfev if sites else 0)
        electronic = []
        for i, site in enumerate(sites):
            for kind, values in site.electronic_seeds:
                if len(values) != len(axes[i]):
                    continue
                guess = initial_pivots.copy()
                guess[1+dimensions[i]:1+dimensions[i+1]] = values
                score = objective(guess)
                evaluations += 1
                if score < 1e6:
                    electronic.append((kind, guess))
        seed_controls = dict(controls, maxfev=min(max_evaluations,
            max(24, max_evaluations//max(1, len(electronic)))))
        for _, guess in electronic:
            previous_score = best_score
            local = minimize(objective, guess, method='COBYQA', options=seed_controls)
            evaluations += local.nfev
            if best_score < previous_score:
                optimum = local
        start = evaluate(initial_pivots, seed+2, production)
        candidate = start if np.array_equal(best, initial_pivots) else evaluate(best, seed+2, production)
        if start is None or candidate is None:
            raise ValueError('independent production could not resolve all approach domains')
        def samples(evidence):
            return np.asarray(evidence[0].contact_replicate_rates_cm3_molecule_s).sum(axis=1)[:, 0]
        delta = (samples(candidate) - samples(start)) / np.mean(samples(start))
        twice_se = 2 * delta.std(ddof=1) / np.sqrt(len(delta))
        accept = bool(delta.mean() < -twice_se)
        selected = candidate if accept else start
        results.append(dict(temperature_K=float(t), initial=start[:3], candidate=candidate[:3], selected=selected[:3],
            selected_partition=selected[3],
            accepted=accept, baseline_parameters_angstrom=initial_pivots.tolist(),
            candidate_parameters_angstrom=best.tolist(), candidate_relative_change=float(delta.mean()),
            candidate_twice_standard_error=float(twice_se), search_converged=bool(radial.success and optimum.success),
            search_evaluations=int(evaluations), electronic_seed_families=tuple(dict.fromkeys(kind for kind, _ in electronic))))
    return results


def refined_capture_family(binding, engine, temperatures, *, seed=0, support=None,
                           refinement_controls=None):
    """Add independently checked thermal proposals to the fixed-(E,J) search."""
    if not binding.refinable_sites:
        return binding.surfaces, None, ()
    temperatures = tuple(temperatures)
    original = binding.surfaces
    partition = binding.domain_partition
    # Separate these pilot streams from the later resolved surface selection.
    scout = dict(seed=seed+37, min_power=9, max_power=9, replicates=3)
    rates = [engine.estimate(facets, temperatures, **scout).rates_cm3_molecule_s
             for facets in original]
    initial = dict(selected_indices=np.argmin(rates, axis=0))
    controls = dict(pilot_power=10, pilot_replicates=3,
        production_settings=dict(min_power=12, max_power=12, replicates=4))
    controls.update(refinement_controls or {})
    runs = refine_pivots(engine, original, temperatures, initial, partition,
        binding.refinable_sites, seed=seed+37, support=support, **controls)
    parents = {name: i for i, name in enumerate(partition.contact_ids)}
    additions, metadata, evidence = [], [], []
    for run in runs:
        if not run['accepted']:
            continue
        facets = run['selected'][2]
        if facets in original or facets in additions:
            continue
        ownership = run['selected_partition']
        mapping = tuple(parents[name.rsplit(':', 1)[0]] for name in ownership.contact_ids)
        additions.append(facets)
        metadata.append((ownership, mapping))
        evidence.append(dict(temperature_K=run['temperature_K'],
            relative_change=run['candidate_relative_change'],
            twice_standard_error=run['candidate_twice_standard_error'],
            search_converged=run['search_converged'],search_evaluations=run['search_evaluations'],
            baseline_parameters_angstrom=run['baseline_parameters_angstrom'],
            candidate_parameters_angstrom=run['candidate_parameters_angstrom'],
            canonical_rate_cm3_molecule_s=run['selected'][0].rates_cm3_molecule_s[0],
            canonical_standard_error_cm3_molecule_s=run['selected'][0].standard_errors_cm3_molecule_s[0]))
    return (*original, *additions), (None,) * len(original) + tuple(metadata), tuple(evidence)
