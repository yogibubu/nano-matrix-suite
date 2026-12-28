"""Angular cosine-power models before the frozen SONIC combinations.

Each elementary angular channel uses z=cos(angle)-cos(reference), with a
leading z**2 potential. Applying cos to an antisymmetric SALC itself would
destroy its rank at zero; form the primitive working functions first and
reuse the existing full-rank projected-map owner instead.
"""
from __future__ import annotations

import math
import numpy as np

from .quadraticized_coordinates import (
    COSINE, PLANAR_COSINE, ProjectedQuadraticizedCoordinateMap, QuadraticizedCoordinateMap,
)


def build_cosine_power_angular_map(
    service, component_map, angular_indices, *, primitive_ids=None, coordinates_angstrom=None,
):
    """Keep the task tangent, primitive units and all force connections.

    Elementary angular directions are obtained from the existing frozen
    primitive atlas and the LINK coordinate tangent. Rank-deficient cosine
    primitives are omitted only if the remaining angular pool retains the
    complete requested tangent. There is no sine/Fourier or Morse fallback.
    """
    from matrix_smith.numerics import _analytic_b_row, _primitive_value

    definition = service._sonic_definition
    xyz = np.asarray(service.reference_coordinates if coordinates_angstrom is None
                     else coordinates_angstrom, dtype=float)
    tangent = np.asarray(service._sonic_cartesian_from_q(
        xyz, apply_variable_projection=False), dtype=float)
    n = component_map.size
    if tangent.shape != (xyz.size, n):
        raise ValueError("cosine-power construction needs the complete frozen SONIC tangent")
    angular = np.asarray(sorted(set(angular_indices)), dtype=int)
    if angular.size == 0:
        return component_map
    rows = []
    kinds = []
    scales = []
    periods = []
    alphas = []
    references = []
    identifiers = []
    skipped = []
    planar_ids = []
    seen = set()
    for primitive in definition.primitives:
        function = str(primitive.function).upper()
        if function not in {"A", "D"}:
            continue
        if primitive_ids is not None and str(primitive.identifier) not in primitive_ids:
            continue
        atoms = tuple(int(a) for a in primitive.atoms)
        signature = (function, min(atoms, atoms[::-1]), int(getattr(primitive, "mode", 0)))
        if signature in seen:
            continue
        seen.add(signature)
        value = float(_primitive_value(primitive, xyz))
        row = np.zeros(n)
        native = np.asarray(_analytic_b_row(primitive, xyz), dtype=float).reshape(-1) @ tangent
        row[angular] = native[angular]
        if np.linalg.norm(row) <= 1.0e-12:
            continue
        kind = COSINE
        if abs(math.sin(value)) < 1.0e-6:
            if function != "D":
                skipped.append(str(primitive.identifier))
                continue
            kind = PLANAR_COSINE
            value = round(value / math.pi) * math.pi
            planar_ids.append(str(primitive.identifier))
        rows.append(row)
        kinds.append(kind)
        scales.append(1.0)
        periods.append(np.nan)
        alphas.append(1.0)
        references.append(value)
        identifiers.append(str(primitive.identifier))
    angular_rank = (int(np.linalg.matrix_rank(np.asarray(rows)[:, angular], tol=1.0e-10))
                    if rows else 0)
    if angular_rank != len(angular):
        raise ValueError(
            "cosine-power angular primitive block loses rank "
            f"({angular_rank}/{len(angular)}); select a regular complete primitive block; "
            "cosine turning points cannot be replaced silently by Morse or sine maps; "
            f"singular primitive IDs: {skipped}"
        )
    angular_set = set(map(int, angular))
    for i, kind in enumerate(component_map.kinds):
        if i in angular_set:
            continue
        row = np.zeros(n)
        row[i] = 1.0
        rows.append(row)
        kinds.append(kind)
        scales.append(component_map.scales[i])
        periods.append(component_map.periods[i])
        alphas.append(component_map.alphas[i])
        references.append(component_map.reference_angles[i])
    source_from_task = np.asarray(rows)
    projection = service.coordinate_model.sonic_from_coordinates
    if projection is not None:
        source_from_task = source_from_task @ np.asarray(projection, dtype=float)
    primitive_map = QuadraticizedCoordinateMap(
        tuple(kinds), np.asarray(scales), np.asarray(periods),
        alphas=np.asarray(alphas), reference_angles=np.asarray(references),
    )
    return ProjectedQuadraticizedCoordinateMap(
        primitive_map, source_from_task,
        model_metadata={
            "angular_variable": "cos(angle)-cos(reference_angle)",
            "potential_basis": "centered cosine powers: first power for planar dihedrals, second otherwise",
            "planar_dihedral_ids": planar_ids,
            "angular_primitive_ids": identifiers,
            "angular_tangent_rank": angular_rank,
            "singular_primitives_omitted_with_full_rank_retained": skipped,
            "primitive_maps_before_salc": True,
        },
    )
