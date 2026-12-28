"""Preserve native ring variables when a reduced molecular complement degenerates.

This explicit SMITH operation consumes frozen topology. It does not reperceive
bonds, replace ring primitives, change activation states or launch an engine.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from collections import Counter
import hashlib
import json
from numbers import Integral
from typing import Iterable

import numpy as np
from matrix_chem import Primitive, grad_primitive
from matrix_numerics import singular_spectrum

from .runtime.gicforge_python import GICForgePythonCoordinate, GICForgePythonModel

SCHEMA = "matrix.smith.ring_working_set_completion.v1"


class RingWorkingSetError(ValueError):
    """The supplied molecular working set cannot be completed safely."""


@dataclass(frozen=True)
class RingWorkingSetCompletion:
    model: GICForgePythonModel
    audit: dict[str, object]


def _index(value: object, natoms: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise RingWorkingSetError("Topology indices must be integers")
    index = int(value)
    if not 0 <= index < natoms:
        raise RingWorkingSetError("Topology atom index is out of range")
    return index


def _ring_bends(rings, bonds, natoms):
    edges = set()
    for pair in bonds:
        pair = tuple(pair)
        if len(pair) != 2:
            raise RingWorkingSetError("A topology bond needs two atom indices")
        a, b = (_index(i, natoms) for i in pair)
        if a == b:
            raise RingWorkingSetError("A topology bond cannot join an atom to itself")
        edges.add(tuple(sorted((a, b))))
    bends = set()
    for ring in rings:
        atoms = tuple(_index(i, natoms) for i in ring)
        if len(atoms) < 3 or len(set(atoms)) != len(atoms):
            raise RingWorkingSetError("A ring needs at least three distinct atoms")
        if any(
            tuple(sorted((a, atoms[(i + 1) % len(atoms)]))) not in edges
            for i, a in enumerate(atoms)
        ):
            raise RingWorkingSetError("Ring edges disagree with the frozen bond graph")
        for i, center in enumerate(atoms):
            a, b = sorted((atoms[i - 1], atoms[(i + 1) % len(atoms)]))
            bends.add((a, center, b))
    if not bends:
        raise RingWorkingSetError("No frozen ring topology was supplied")
    return tuple(Primitive("angle", atoms) for atoms in sorted(bends)), tuple(sorted(edges))


def _rows(coordinates, geometry):
    try:
        rows = np.array(
            [
                sum(
                    (float(c) * grad_primitive(p, geometry).reshape(-1) for c, p in coord.terms),
                    start=np.zeros(geometry.size),
                )
                for coord in coordinates
            ],
            dtype=float,
        )
    except (ValueError, FloatingPointError, IndexError, ZeroDivisionError) as exc:
        raise RingWorkingSetError("A working-coordinate derivative is singular") from exc
    if rows.ndim != 2 or not np.isfinite(rows).all():
        raise RingWorkingSetError("Working-coordinate derivatives must be finite")
    return rows


def _spectrum(rows, expected_rank, relative_rank_tolerance):
    # Row normalization makes the decision independent of the units and scale
    # of each supplied scalar. Zero rows remain zero; they are not discarded.
    norms = np.linalg.norm(rows, axis=1)
    normalized = np.divide(rows, norms[:, None], out=np.zeros_like(rows), where=norms[:, None] > 0)
    certificate = singular_spectrum(normalized, relative_tolerance=relative_rank_tolerance)
    values = certificate.singular_values
    largest = float(values[0]) if len(values) else 0.0
    smallest = float(values[expected_rank - 1]) if len(values) >= expected_rank else 0.0
    rank = certificate.rank
    condition = largest / smallest if smallest > 0 else None
    return {
        "rank": rank,
        "expected_rank": expected_rank,
        "rows": len(rows),
        "condition": condition,
        "smallest_vibrational_singular_value": smallest,
        "largest_singular_value": largest,
    }


def complete_ring_working_set(
    model: GICForgePythonModel,
    coordinates_angstrom,
    *,
    rings: Iterable[Iterable[int]],
    topology_bonds: Iterable[Iterable[int]],
    maximum_condition: float = 1000.0,
    relative_rank_tolerance: float = 1.0e-7,
) -> RingWorkingSetCompletion:
    """Retain the scalar model and complete its complement with ring bends.

    Call with the last evaluated geometry and the *original frozen* bond graph
    and ring list. A safe model is returned unchanged. An unsafe set receives
    distinct endocyclic angle primitives only if the augmented, row-normalized
    Wilson matrix has the requested rank and condition. Otherwise raise, so an
    engine cannot receive an unqualified continuation. Original terms, names,
    reference geometry and rank target are preserved. The returned model may
    be redundant; use its full definition in the engine's redundant GIC path.
    """
    if not np.isfinite(maximum_condition) or maximum_condition < 1:
        raise RingWorkingSetError("maximum_condition must be finite and at least one")
    if not np.isfinite(relative_rank_tolerance) or not 0 < relative_rank_tolerance < 1:
        raise RingWorkingSetError("relative_rank_tolerance must lie between zero and one")
    reference = np.asarray(model.coordinates_angstrom, dtype=float)
    geometry = np.asarray(coordinates_angstrom, dtype=float)
    natoms = len(model.atom_symbols)
    if (
        reference.shape != (natoms, 3)
        or geometry.shape != reference.shape
        or not np.isfinite(geometry).all()
        or not np.isfinite(reference).all()
    ):
        raise RingWorkingSetError("Geometry must be a finite array matching the model atom order")
    if len(model.atomic_numbers) != natoms or not 0 < model.target_rank <= geometry.size:
        raise RingWorkingSetError("Invalid molecular rank target or atom identity")
    if not any(c.type_index == 15 for c in model.coordinates):
        raise RingWorkingSetError("The model has no protected native ring variables")
    bends, frozen_bonds = _ring_bends(rings, topology_bonds, natoms)
    names = {c.name.casefold() for c in model.coordinates}
    if len(names) != len(model.coordinates):
        raise RingWorkingSetError("Working-coordinate names must be distinct")
    rows = _rows(model.coordinates, geometry)
    before = _spectrum(rows, model.target_rank, relative_rank_tolerance)
    identity = {
        "atoms": list(model.atom_symbols),
        "reference": reference.tolist(),
        "evaluated_geometry": geometry.tolist(),
        "target_rank": model.target_rank,
        "coordinates": [
            {
                "name": c.name,
                "block": c.block,
                "type_index": c.type_index,
                "terms": [(float(w), asdict(p)) for w, p in c.terms],
            }
            for c in model.coordinates
        ],
        "ring_bends": [p.atoms for p in bends],
        "frozen_bonds": frozen_bonds,
    }
    audit = {
        "schema": SCHEMA,
        "input_sha256": hashlib.sha256(
            json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest(),
        "maximum_condition": float(maximum_condition),
        "relative_rank_tolerance": float(relative_rank_tolerance),
        "row_normalized": True,
        "before": before,
        "after": before,
        "completion_used": False,
        "added_coordinate_names": [],
        "added_bends": [],
    }
    if before["rank"] == model.target_rank and before["condition"] <= maximum_condition:
        return RingWorkingSetCompletion(model, audit)
    existing = {
        p.atoms
        for c in model.coordinates
        for w, p in c.terms
        if p.kind == "angle" and len(c.terms) == 1 and w != 0
    }
    existing |= {(p[2], p[1], p[0]) for p in tuple(existing)}
    names.update(c.name.casefold() for c in model.primitive_candidates)
    additions = []
    serial = 1
    for primitive in bends:
        if primitive.atoms in existing:
            continue
        while f"RB{serial:03d}".casefold() in names:
            serial += 1
        name = f"RB{serial:03d}"
        names.add(name.casefold())
        serial += 1
        additions.append(
            GICForgePythonCoordinate(
                name=name,
                block="RingBendComplement",
                terms=((1.0, primitive),),
                diagnostic="NATIVE_RING_PRESERVING_COMPLETION",
            )
        )
    coordinates = (*model.coordinates, *additions)
    after = _spectrum(_rows(coordinates, geometry), model.target_rank, relative_rank_tolerance)
    if (
        after["rank"] != model.target_rank
        or after["condition"] is None
        or after["condition"] > maximum_condition
    ):
        raise RingWorkingSetError(
            "Endocyclic bends do not restore the requested molecular rank and condition"
        )
    audit.update(
        after=after,
        completion_used=True,
        added_coordinate_names=[c.name for c in additions],
        added_bends=[list(c.terms[0][1].atoms) for c in additions],
    )
    diagnostics = dict(model.diagnostics)
    diagnostics["ring_working_set_completion"] = audit
    diagnostics.update(
        final_count=len(coordinates),
        final_rank=after["rank"],
        rank_complete=True,
        count_complete=len(coordinates) == model.target_rank,
        normalized_b_condition_number=after["condition"],
        redundant_working_set=len(coordinates) > model.target_rank,
    )
    candidates = (*model.primitive_candidates, *additions)
    candidate_counts = dict(Counter(c.block for c in candidates))
    final_counts = dict(Counter(c.block for c in coordinates))
    diagnostics.update(
        candidate_count=len(candidates),
        candidate_counts_by_block=candidate_counts,
        final_counts_by_block=final_counts,
        removed_counts_by_block={
            block: candidate_counts.get(block, 0) - final_counts.get(block, 0)
            for block in candidate_counts.keys() | final_counts.keys()
        },
        condition_accepted=True,
        condition_within_policy=after["condition"]
        <= diagnostics.get("max_normalized_b_condition_number", maximum_condition),
    )
    completed = replace(
        model,
        coordinates=coordinates,
        primitive_candidates=candidates,
        diagnostics=diagnostics,
    )
    return RingWorkingSetCompletion(completed, audit)


def prepare_ring_optimization_working_set(
    model: GICForgePythonModel,
    coordinates_angstrom,
    *,
    rings: Iterable[Iterable[int]],
    topology_bonds: Iterable[Iterable[int]],
    maximum_condition: float = 1000.0,
    relative_rank_tolerance: float = 1.0e-7,
) -> RingWorkingSetCompletion:
    """Use full endocyclic bends from the start of a finite optimization.

    Replace only the non-protected combinations made entirely of endocyclic
    valence angles. Native ring variables and stretches remain unchanged.
    The full valence-angle complement avoids carrying a locally reduced
    angular subspace through a large conformational change. If it is still
    unsafe, enabled primitive completion extends the molecular complement
    and anchors linear bends to real atoms under the same numerical policy.
    """
    rings = tuple(tuple(r) for r in rings)
    bonds = tuple(tuple(b) for b in topology_bonds)
    bends, _ = _ring_bends(rings, bonds, len(model.atom_symbols))
    bend_atoms = {p.atoms for p in bends}

    def complete(complement):
        try:
            return complete_ring_working_set(
                complement,
                coordinates_angstrom,
                rings=rings,
                topology_bonds=bonds,
                maximum_condition=maximum_condition,
                relative_rank_tolerance=relative_rank_tolerance,
            )
        except RingWorkingSetError as exc:
            if not model.primitive_fallback or str(exc) != (
                "Endocyclic bends do not restore the requested molecular rank and condition"
            ):
                raise
            return _complete_molecular_optimization_complement(
                complement, coordinates_angstrom, rings=rings, topology_bonds=bonds,
                maximum_condition=maximum_condition,
                relative_rank_tolerance=relative_rank_tolerance,
            )

    def canonical(p):
        if p.kind != "angle" or len(p.atoms) != 3:
            return None
        a, b = sorted((p.atoms[0], p.atoms[2]))
        return a, p.atoms[1], b

    angular = tuple(
        c
        for c in model.coordinates
        if c.type_index != 15 and c.terms and all(canonical(p) in bend_atoms for _, p in c.terms)
    )
    already_complete = (
        len(angular) == len(bends)
        and all(len(c.terms) == 1 and c.terms[0][0] == 1.0 for c in angular)
        and {canonical(c.terms[0][1]) for c in angular} == bend_atoms
    )
    if already_complete:
        return complete(model)
    if len({c.name.casefold() for c in model.coordinates}) != len(model.coordinates):
        raise RingWorkingSetError("Working-coordinate names must be distinct")
    removed_names = {c.name for c in angular}
    retained = tuple(c for c in model.coordinates if c.name not in removed_names)
    reduced = replace(model, coordinates=retained)
    result = complete(reduced)
    audit = {
        **result.audit,
        "schema": "matrix.smith.ring_optimization_working_set.v1",
        "original_coordinate_count": len(model.coordinates),
        "retained_coordinate_count": len(retained),
        "replaced_angle_combinations": [c.name for c in angular],
    }
    diagnostics = dict(result.model.diagnostics)
    diagnostics["ring_optimization_working_set"] = audit
    return RingWorkingSetCompletion(replace(result.model, diagnostics=diagnostics), audit)


def _complete_molecular_optimization_complement(
    model, coordinates_angstrom, *, rings, topology_bonds,
    maximum_condition, relative_rank_tolerance,
):
    """Complete an unsafe molecular complement without replacing ring rows.

    Reuse the native primitive pool, with real-atom references for linear
    bends and regular torsions across complete linear links. The original
    rank and condition policy still certifies the resulting redundant set.
    This recovery is reached only when the endocyclic complement failed and
    the caller enabled primitive completion.
    """
    from matrix_chem.primitive_coordinates import angle, linear_bend_reference_atom
    from .runtime.gicforge_python import LINEAR_THRESHOLD_RAD

    geometry = np.asarray(coordinates_angstrom, dtype=float)
    reference = np.asarray(model.coordinates_angstrom, dtype=float)
    bends, frozen_bonds = _ring_bends(rings, topology_bonds, len(geometry))
    replaced_linear = []

    def referenced(primitive):
        if primitive.kind == "linear_bend" and len(primitive.atoms) == 3 and not primitive.ref:
            atom = linear_bend_reference_atom(primitive.atoms, reference)
            if atom is not None:
                return replace(primitive, ref=(atom,))
        return primitive

    coordinates = []
    for coordinate in model.coordinates:
        if coordinate.type_index == 15:
            coordinates.append(coordinate)
            continue
        terms = tuple((w, referenced(p)) for w, p in coordinate.terms)
        if terms != coordinate.terms:
            replaced_linear.append(coordinate.name)
            coordinate = replace(coordinate, terms=terms)
        coordinates.append(coordinate)
    names = {c.name.casefold() for c in (*model.coordinates, *model.primitive_candidates)}
    def primitive_identity(primitive):
        if primitive.kind in {"bond", "angle"}:
            return replace(primitive, atoms=min(primitive.atoms, tuple(reversed(primitive.atoms))))
        return primitive

    seen = {
        primitive_identity(p)
        for c in coordinates if len(c.terms) == 1 for w, p in c.terms if w
    }
    pool = list(bends)
    pool.extend(
        referenced(p)
        for c in model.primitive_candidates if c.type_index != 15
        for w, p in c.terms if w
    )
    adjacency = [set() for _ in geometry]
    for a, b in frozen_bonds:
        adjacency[a].add(b)
        adjacency[b].add(a)
    ring_edges = {
        tuple(sorted((a, ring[(i + 1) % len(ring)])))
        for ring in rings for i, a in enumerate(ring)
    }
    links = set()
    for a, b in frozen_bonds:
        if (a, b) in ring_edges:
            continue
        path = [a, b]
        for reverse in (False, True):
            if reverse:
                path.reverse()
            while len(adjacency[path[-1]]) == 2:
                previous, center = path[-2:]
                far = next(iter(adjacency[center] - {previous}))
                if far in path or tuple(sorted((center, far))) in ring_edges:
                    break
                if angle(previous, center, far, reference) < LINEAR_THRESHOLD_RAD:
                    break
                path.append(far)
        if len(path) <= 2:
            continue
        canonical = min(tuple(path), tuple(reversed(path)))
        if canonical in links:
            continue
        links.add(canonical)
        left, right = path[0], path[-1]
        for outer_left in sorted(adjacency[left] - {path[1]}):
            for outer_right in sorted(adjacency[right] - {path[-2]}):
                atoms = (outer_left, left, right, outer_right)
                if len(set(atoms)) != 4:
                    continue
                if any(
                    not 1e-3 < angle(i, j, k, reference) < np.pi - 1e-3
                    for i, j, k in (atoms[:3], atoms[1:])
                ):
                    continue
                pool.append(Primitive("dihedral", min(atoms, tuple(reversed(atoms)))))
    additions = []
    for primitive in pool:
        identity = primitive_identity(primitive)
        if identity in seen:
            continue
        seen.add(identity)
        try:
            row = grad_primitive(primitive, geometry)
        except (ValueError, FloatingPointError, IndexError, ZeroDivisionError):
            continue
        if not np.isfinite(row).all() or np.linalg.norm(row) < 1e-14:
            continue
        serial = len(additions) + 1
        while f"MC{serial:04d}".casefold() in names:
            serial += 1
        name = f"MC{serial:04d}"
        names.add(name.casefold())
        additions.append(GICForgePythonCoordinate(
            name=name, block="MolecularComplement", terms=((1.0, primitive),),
            diagnostic="NATIVE_RING_PRESERVING_MOLECULAR_COMPLETION",
        ))
    augmented = replace(
        model, coordinates=tuple((*coordinates, *additions)),
        primitive_candidates=tuple((*model.primitive_candidates, *additions)),
    )
    qualified = complete_ring_working_set(
        augmented, geometry, rings=rings, topology_bonds=frozen_bonds,
        maximum_condition=maximum_condition,
        relative_rank_tolerance=relative_rank_tolerance,
    )
    after = qualified.audit["after"]
    audit = {
        **qualified.audit,
        "before": _spectrum(_rows(model.coordinates, geometry), model.target_rank,
                            relative_rank_tolerance),
        "completion_used": True,
        "molecular_primitive_completion_used": True,
        "referenced_linear_bend_replacements": replaced_linear,
        "added_coordinate_names": [c.name for c in additions],
        "added_primitives": [asdict(c.terms[0][1]) for c in additions],
        "linear_links": [list(path) for path in sorted(links)],
    }
    diagnostics = dict(qualified.model.diagnostics)
    candidate_counts = dict(Counter(c.block for c in augmented.primitive_candidates))
    final_counts = dict(Counter(c.block for c in qualified.model.coordinates))
    diagnostics.update(
        ring_working_set_completion=audit,
        final_count=len(qualified.model.coordinates), final_rank=after["rank"],
        rank_complete=True, count_complete=len(qualified.model.coordinates) == model.target_rank,
        normalized_b_condition_number=after["condition"],
        redundant_working_set=len(qualified.model.coordinates) > model.target_rank,
        candidate_count=len(augmented.primitive_candidates),
        candidate_counts_by_block=candidate_counts, final_counts_by_block=final_counts,
        removed_counts_by_block={
            block: candidate_counts.get(block, 0) - final_counts.get(block, 0)
            for block in candidate_counts.keys() | final_counts.keys()
        },
        condition_accepted=True,
        condition_within_policy=after["condition"] <= diagnostics.get(
            "max_normalized_b_condition_number", maximum_condition
        ),
    )
    return RingWorkingSetCompletion(replace(qualified.model, diagnostics=diagnostics), audit)
