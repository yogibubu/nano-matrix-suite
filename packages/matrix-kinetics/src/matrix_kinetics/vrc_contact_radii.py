"""Symmetry-preserving independent contact radii for complete union surfaces."""
from dataclasses import replace
from itertools import product
import numpy as np


def independent_radius_candidates(binding, values, *, support, enclosed_coordinates=None):
    """Append complete unions; never minimize individual facet fluxes.

    The caller must verify electronic coverage for every trial radius before
    calling. Exact contact orbits share one radius. Enclosure is a geometric
    union condition, separate from the electronic surface-support test.
    """
    grid = np.asarray(values, float)
    if (grid.ndim != 1 or not len(grid) or not np.all(np.isfinite(grid))
            or np.any(grid <= 0) or np.any(np.diff(grid) <= 0)):
        raise ValueError('independent radii must be ordered, finite and positive')
    initial = binding.surfaces[0]
    orbit_by_facet = {}
    for record in binding.provenance['attachment_records']:
        facet, orbit = record['facet_index'], record['symmetry_orbit_id']
        if facet in orbit_by_facet and orbit_by_facet[facet] != orbit:
            raise ValueError('coincident contacts have inconsistent symmetry orbits')
        orbit_by_facet[facet] = orbit
    if set(orbit_by_facet) != set(range(len(initial))):
        raise ValueError('each facet requires a frozen contact symmetry orbit')
    orbits = tuple(dict.fromkeys(orbit_by_facet.values()))
    if len(grid) ** len(orbits) > 4096:
        raise ValueError('independent-radius family exceeds 4096 candidates')
    owner = [orbits.index(orbit_by_facet[i]) for i in range(len(initial))]
    distances = None
    if enclosed_coordinates is not None:
        xyz = np.asarray(enclosed_coordinates, float)
        if xyz.ndim != 3 or not len(xyz) or not np.all(np.isfinite(xyz)):
            raise ValueError('finite enclosed Cartesian configurations required')
        # Frozen domain scores use the contact's distance_scale normalization.
        distances = np.asarray(binding.domain_scores_cartesian(xyz))
        scales = {}
        for row in binding.provenance['attachment_records']:
            scales[row['facet_index']] = row.get('distance_scale', 1.)
        distances *= np.asarray([scales[i] for i in range(len(initial))])
        for index,baseline in enumerate(binding.surfaces):
            margin=np.max(np.array([f.radius_angstrom for f in baseline])[None]-distances,axis=1)
            if np.any(margin<=0):
                raise ValueError(f'baseline capture surface {index} cuts a declared enclosed basin')
    surfaces = list(binding.surfaces)
    seen = set(surfaces)
    audit = []
    for combination in product(grid, repeat=len(orbits)):
        radii = np.asarray([combination[i] for i in owner])
        candidate = tuple(replace(facet, radius_angstrom=float(radius))
                          for facet, radius in zip(initial, radii, strict=True))
        if candidate in seen:
            continue
        margin = None if distances is None else np.max(radii[None] - distances, axis=1)
        enclosed = margin is None or bool(np.all(margin > 0))
        passed = enclosed and bool(support(candidate))
        audit.append(dict(radii_angstrom=radii.tolist(), encloses_references=enclosed,
                          minimum_enclosure_margin_angstrom=None if margin is None else float(margin.min()),
                          surface_support_pass=passed))
        if passed:
            seen.add(candidate)
            surfaces.append(candidate)
    return tuple(surfaces), dict(grid_angstrom=grid.tolist(), symmetry_orbits=list(orbits),
                                facet_orbit_indices=owner, baseline_count=len(binding.surfaces),
                                accepted_count=len(surfaces)-len(binding.surfaces), candidates=audit)
