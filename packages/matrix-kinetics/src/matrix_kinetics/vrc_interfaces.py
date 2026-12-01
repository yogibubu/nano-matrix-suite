"""Internal interfaces of the ORACLE/SMITH nearest-contact partition."""
from copy import copy
from itertools import combinations

import numpy as np

from .vrc_tst import PivotFacet, _haar_rotations, _normal_inverse_mass, surface_signed_scores


def _perpendicular_axes(axis):
    tangent = np.cross(axis, np.eye(3)[np.argmin(abs(axis), axis=1)])
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    return tangent, np.cross(axis, tangent)


def _interface_geometry(engine, facets, pair, samples, minimum_contact_radius, coverage):
    """Uniform disk or spherical-cap sample of an exact equality of contact scores."""
    i, j = pair
    left, right = facets[i], facets[j]
    ri, rj = left.radius_angstrom, right.radius_angstrom
    rotation = _haar_rotations(samples)
    pa, qa = np.asarray(left.pivot_a_angstrom), np.asarray(right.pivot_a_angstrom)
    pb, qb = rotation @ left.pivot_b_angstrom, rotation @ right.pivot_b_angstrom
    ci, cj = pa-pb, qa-qb
    d = cj-ci
    distance = np.linalg.norm(d, axis=1)
    regular = distance > 1.e-12
    axis = d/np.where(regular, distance, 1.)[:, None]
    axis[~regular] = (1., 0., 0.)
    tangent, bitangent = _perpendicular_axes(axis)
    phi = 2*np.pi*samples[:, 1]
    radial = np.cos(phi)[:, None]*tangent + np.sin(phi)[:, None]*bitangent
    if ri == rj:
        square_radius = np.maximum(ri**2-(distance/2)**2, 0.)
        x = (ci+cj)/2 + np.sqrt(samples[:, 0]*square_radius)[:, None]*radial
        area = np.pi*square_radius
    else:
        # Sample only the cap of the Apollonius sphere inside the left
        # contact. Use the chord height to avoid subtracting large squares.
        ratio = ri/rj
        difference = ((rj-ri)/rj)*(1+ratio)
        radius = distance*ratio/abs(difference)
        gap = distance*ratio/(1+ratio)
        axis_to_ci = np.sign(difference)*axis
        # The nearest point of the interface sphere to ci lies between
        # the contact centers. Its distance from ci is gap.
        length = radius*ratio
        height = np.clip((ri-gap)*(ri+gap)/np.where(regular, 2*length, 1.), 0., 2*radius)
        z = samples[:, 0]*height
        # This expression uses ci as the origin even near equal radii.
        x = (ci + gap[:, None]*axis - z[:, None]*axis_to_ci
             + np.sqrt(np.maximum(z*(2*radius-z), 0.))[:, None]*radial)
        area = 2*np.pi*radius*height

    scores = surface_signed_scores(facets, x, rotation)
    nearest = ((scores[:, i] <= np.min(scores, axis=1)+1.e-9)
               & (scores[:, i] <= 1.e-9) & regular & (area > 0))
    # The user-declared radial support is a bound on the nearest contact
    # distance for the outer interaction. A separate evaluator can narrow it.
    physical = np.column_stack([(scores[:, k]+1)*facet.radius_angstrom
                                for k, facet in enumerate(facets)])
    radial_domain = nearest & (np.min(physical, axis=1) >= minimum_contact_radius)
    accepted = radial_domain.copy()
    if coverage is not None and np.any(accepted):
        candidate = np.flatnonzero(accepted)
        xyz_b = np.einsum('nij,kj->nki', rotation[candidate], engine.b.coordinates_angstrom) + x[candidate, None]
        xyz_a = np.broadcast_to(engine.a.coordinates_angstrom, (len(candidate), *engine.a.coordinates_angstrom.shape))
        mask = np.asarray(coverage(np.concatenate((xyz_a, xyz_b), axis=1)))
        if mask.shape != (len(candidate),) or mask.dtype != bool:
            raise ValueError('coverage evaluator must return one boolean per interface pose')
        accepted[candidate] = mask
    coverage_record = dict(geometric_samples=int(nearest.sum()), radial_samples=int(radial_domain.sum()),
        covered_samples=int(accepted.sum()), geometric_area_A2=float(np.mean(area*nearest)),
        radial_area_A2=float(np.mean(area*radial_domain)), covered_area_A2=float(np.mean(area*accepted)),
        covered_within_radial_domain=bool(np.array_equal(accepted, radial_domain)))

    gi, gj = (x-ci)/ri**2, (x-cj)/rj**2
    normal = gi-gj
    norm = np.linalg.norm(normal, axis=1)
    if np.any(accepted & (norm <= 1.e-14)):
        raise ValueError('degenerate contact interface normal')
    inverse_norm = 1/np.where(norm > 1.e-14, norm, 1.)
    normal *= inverse_norm[:, None]
    ta = (-np.cross(pa, gi)+np.cross(qa, gj))*inverse_norm[:, None]
    tb = (np.cross(pb, gi)-np.cross(qb, gj))*inverse_norm[:, None]
    metric = _normal_inverse_mass(engine.a, engine.b, rotation, normal, ta, tb)
    return (x, rotation, metric, accepted, np.sqrt(area/(4*np.pi)), normal, ta, tb), coverage_record


def resolved_domain_interfaces(engine, facets, exterior, *, minimum_contact_radius_angstrom,
                               coverage=None, cell_mask=None, **settings):
    """Integrate one-way exchange at each E,J without adding it to entrance capture."""
    from .vrc_resolved import resolved_surface_flux

    partition = engine.domain_partition
    facets = tuple(facets)
    if (partition is None or len(facets) != len(partition.contact_ids)
            or not all(isinstance(p, PivotFacet) and not p.shape_a and not p.shape_b for p in facets)
            or engine.relaxation is not None or engine.surface_region != 'union'):
        raise ValueError('automatic internal interfaces require the spherical ORACLE/SMITH contact union')
    if (not np.isfinite(minimum_contact_radius_angstrom) or minimum_contact_radius_angstrom < 0
            or (coverage is not None and not callable(coverage))):
        raise ValueError('explicit finite radial support and optional callable pose coverage required')
    residual = None
    if exterior.replicate_contact_crp is not None:
        summed = sum(partition.aggregate(exterior.replicate_contact_crp, axis=1).values())
        if not np.allclose(summed, exterior.replicate_crp, rtol=1.e-12, atol=1.e-30):
            raise ArithmeticError('exterior channel counts do not close for every replicate and cell')
        residual = float(np.max(abs(summed-exterior.replicate_crp)))
    if cell_mask is None:
        cell_mask = np.ones_like(exterior.crp, dtype=bool)
    net = {channel: np.zeros_like(exterior.crp) for channel in partition.channels}
    exchanges = []
    local = copy(engine)
    local.domain_partition = None
    for i, j in combinations(range(len(facets)), 2):
        ca, cb = partition.channel_ids[i], partition.channel_ids[j]
        if ca == cb:
            continue
        measurements = []
        def geometry(_facets, _index, u, *, kinematics=False):
            result, counts = _interface_geometry(engine, facets, (i, j), u,
                                                minimum_contact_radius_angstrom, coverage)
            measurements.append(counts)
            return result if kinematics else result[:4]
        local.surface_geometry = geometry
        result = resolved_surface_flux(local, (facets[i],), exterior.energy_cm, exterior.j,
            reference=exterior.reference, cell_mask=cell_mask, **settings)
        net[ca] -= result.crp
        net[cb] += result.crp
        exchanges.append(dict(contacts=[partition.contact_ids[i], partition.contact_ids[j]],
            channels=[ca, cb], shape='plane' if facets[i].radius_angstrom == facets[j].radius_angstrom
                else 'sphere', one_way_crp=result.crp, standard_error=result.standard_error,
            coverage=measurements))
    # Each interface has two orientations with the same fixed-(E,J) positive
    # measure. These signed contributions cancel at the common boundary.
    closure = sum(net.values())
    scale = sum(abs(values) for values in net.values())
    if np.any(abs(closure) > 1.e-12*scale):
        raise ArithmeticError('internal interface exchanges do not close')
    return dict(minimum_contact_radius_angstrom=minimum_contact_radius_angstrom,
        interfaces=exchanges, exterior_max_absolute_residual=residual,
        exterior_closure_checked_per_replicate_and_cell=residual is not None,
        maximum_signed_interface_residual=float(np.max(abs(closure))))


def variational_domain_interfaces(engine, surfaces, exterior, *, surface_metadata=None,
                                  minimum_contact_radius_angstrom, coverage=None, **settings):
    """Audit the interfaces on the same finite surfaces selected for each cell."""
    from dataclasses import replace

    selected = np.asarray(exterior.provenance['selected_surface_indices'])
    if selected.shape != exterior.crp.shape or exterior.replicate_contact_crp is None:
        raise ValueError('variational interface audit requires selected cells and exterior contact replicates')
    partition = engine.domain_partition
    if partition is None:
        raise ValueError('variational interface audit requires an ORACLE/SMITH partition')
    total = sum(partition.aggregate(exterior.replicate_contact_crp, axis=1).values())
    if not np.allclose(total, exterior.replicate_crp, rtol=1.e-12, atol=1.e-30):
        raise ArithmeticError('exterior channel counts do not close for every replicate and cell')
    records = []
    # Contact closure is checked once in original ORACLE contact order.
    # Refined surfaces can split contacts and therefore use their own labels.
    evidence = replace(exterior, replicate_contact_crp=None)
    separated = exterior.provenance.get('separated_asymptote_surface_index')
    for index in np.unique(selected):
        if index == separated:
            continue
        mask = selected == index
        local = engine
        entry = None if surface_metadata is None else surface_metadata[index]
        if entry is not None:
            local = copy(engine)
            local.domain_partition = entry[0]
        rows = resolved_domain_interfaces(local, surfaces[index], evidence,
            minimum_contact_radius_angstrom=minimum_contact_radius_angstrom, coverage=coverage,
            cell_mask=mask, **settings)
        for interface in rows['interfaces']:
            for key in ('one_way_crp', 'standard_error'):
                interface[key] = interface[key][mask]
        rows.pop('exterior_closure_checked_per_replicate_and_cell')
        rows.pop('exterior_max_absolute_residual')
        records.append(dict(surface_index=int(index), cell_indices=np.argwhere(mask), **rows))
    return dict(selected_surfaces=records,
        separated_limit_cells=int(np.sum(selected == separated)) if separated is not None else 0,
        exterior_max_absolute_residual=float(np.max(abs(total-exterior.replicate_crp))),
        exterior_closure_checked_per_replicate_and_cell=True)


def frozen_capture_coverage(binding, field):
    """Reuse the acquired radial intervals and active angular patches of the frozen PES."""
    from matrix_architect.capture_batch import (contact_pose_descriptors, inner_residual_window,
                                                _positive_flat_window)

    def covered(geometries):
        xyz = binding.original_atom_order(geometries)
        keep = np.ones(len(xyz), dtype=bool)
        if not field.contact_scans:
            return keep
        poses = contact_pose_descriptors(xyz, field.record)
        pairs = np.asarray(field.record['attachment_pairs'])
        distances = np.linalg.norm(xyz[:, pairs[:, 0]]-xyz[:, pairs[:, 1]], axis=-1)
        for patch, response in field.contact_scans:
            k = patch['contact_index']
            radial = inner_residual_window(distances[:, k], patch['inner_radius_angstrom'],
                                          patch['outer_radius_angstrom'])
            delta = poses[:, 6*k:6*k+5] - patch['orientation_center']
            t = np.einsum('ij,ij->i', delta, delta)/patch['angular_support_radius']**2
            keep &= ~((radial*_positive_flat_window(t) > 0) & (distances[:, k] < response.interval[0]-1.e-10))
        return keep
    return covered


def interface_quadrature_controls(supplied, exterior_options, minimum_contact_radius):
    controls = dict(supplied)
    allowed = ('minimum_contact_radius_angstrom', 'seed', 'power', 'replicates',
               'shell_order', 'angular_sampling', 'shell_integration')
    if set(controls)-set(allowed):
        raise ValueError('unknown domain interface quadrature controls')
    controls.setdefault('minimum_contact_radius_angstrom', minimum_contact_radius)
    controls.setdefault('seed', exterior_options.get('seed', 0)+1)
    for name in allowed[2:]:
        if name in exterior_options:
            controls.setdefault(name, exterior_options[name])
    return controls
