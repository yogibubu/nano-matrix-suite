"""Geometric certificate for inner saturation of spherical capture unions."""
import numpy as np
from .vrc_contact_radii import independent_radius_candidates


def certify_inner_radius_saturation(binding, values, *, enclosed_coordinates):
    """Prove that further inward extension cannot add a new union surface.

    The outer radius template and contact symmetry orbits are held fixed. All
    geometrically enclosing candidates are checked, even if electronic support
    would reject some. For every fragment orientation, the distance between two
    sphere centers is bounded by the sum of the two body-frame pivot distances.
    A smallest-radius sphere is redundant if a larger sphere contains it with
    that bound. Clamping any smaller future radius to the current minimum then
    leaves the complete union unchanged. This certificate concerns geometry,
    not electronic qualification, sampling or continuous outer-radius coverage.
    """
    surfaces, audit = independent_radius_candidates(
        binding, values, support=lambda surface: True,
        enclosed_coordinates=enclosed_coordinates)
    if any(f.shape_a or f.shape_b for surface in surfaces for f in surface):
        raise ValueError('inner saturation certificate requires spherical facets')
    minimum = float(np.min(values))
    rows = []
    for index, surface in enumerate(surfaces):
        for facet_index, facet in enumerate(surface):
            if facet.radius_angstrom != minimum:
                continue
            margins = []
            for other_index, other in enumerate(surface):
                if other.radius_angstrom <= minimum:
                    continue
                distance_bound = (
                    np.linalg.norm(np.asarray(facet.pivot_a_angstrom) - other.pivot_a_angstrom)
                    + np.linalg.norm(np.asarray(facet.pivot_b_angstrom) - other.pivot_b_angstrom))
                margins.append((float(other.radius_angstrom - minimum - distance_bound),
                                other_index))
            clearance, container = max(margins, default=(float('-inf'), None))
            rows.append(dict(surface_index=index, facet_index=facet_index,
                             containing_facet_index=container,
                             clearance_angstrom=clearance if np.isfinite(clearance) else None,
                             contained=bool(clearance >= 0.)))
    return dict(schema='matrix.bane.inner_radius_saturation.v1',
                radius_grid_angstrom=audit['grid_angstrom'],
                minimum_radius_angstrom=minimum,
                enclosing_surface_count=len(surfaces),
                checked_inner_facet_count=len(rows),
                inner_saturation_proved=bool(rows) and all(row['contained'] for row in rows),
                minimum_containment_clearance_angstrom=min(
                    (row['clearance_angstrom'] for row in rows
                     if row['clearance_angstrom'] is not None), default=None),
                scope='fixed outer-radius template, spherical unions, all fragment orientations',
                facets=rows)
