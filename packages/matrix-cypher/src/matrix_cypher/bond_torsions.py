"""Measure chemically annotated torsions along a colored connectivity graph."""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, degrees, radians

import networkx as nx
import numpy as np


@dataclass(frozen=True)
class BondTorsion:
    angle_deg: float | None
    central_bond_order: float | None
    classification: str
    near_orthogonal: bool


def bonded_paths(graph):
    """Enumerate proper four-atom paths once, in central-bond order."""
    return tuple(
        (a, b, c, d)
        for b, c in sorted(tuple(sorted(edge)) for edge in graph.edges)
        for a in sorted(set(graph[b]) - {c})
        for d in sorted(set(graph[c]) - {a, b})
    )


def measure_torsions(paths, coordinates):
    """Measure signed Newman angles, rejecting poorly defined planes."""
    if not paths:
        return {}
    a, b, c, d = np.asarray(paths).T
    axis = coordinates[c] - coordinates[b]
    start, end = coordinates[a] - coordinates[b], coordinates[d] - coordinates[c]
    axis_norm = np.linalg.norm(axis, axis=1)
    unit = np.divide(axis, axis_norm[:, None], out=np.zeros_like(axis),
                     where=axis_norm[:, None] > 1e-8)
    u = start - np.sum(start * unit, axis=1)[:, None] * unit
    v = end - np.sum(end * unit, axis=1)[:, None] * unit
    # A nearly collinear flank makes the angle very sensitive to small displacements.
    minimum_sine = np.sin(np.radians(10))
    defined = ((axis_norm > 1e-8)
               & (np.linalg.norm(u, axis=1) > minimum_sine * np.linalg.norm(start, axis=1))
               & (np.linalg.norm(v, axis=1) > minimum_sine * np.linalg.norm(end, axis=1)))
    sine = np.sum(np.cross(unit, u) * v, axis=1)
    cosine = np.sum(u * v, axis=1)
    return {path: degrees(atan2(y, x)) if ok else None
            for path, y, x, ok in zip(paths, sine, cosine, defined, strict=True)}


def _equivalent_substituents(graph, center, other):
    substituents = sorted(set(graph[center]) - {other})
    if len(substituents) != 2:
        return False
    first, second = substituents
    if graph.nodes[first]['atom'] != graph.nodes[second]['atom']:
        return False
    left, right = graph.copy(), graph.copy()
    nx.set_node_attributes(left, {center: 1, other: 2, first: 3}, 'root')
    nx.set_node_attributes(right, {center: 1, other: 2, second: 3}, 'root')
    return nx.is_isomorphic(left, right, node_match=nx.algorithms.isomorphism.categorical_node_match(
        ['atom', 'root'], [None, None],
    ))


def classify_bond_torsions(graph, angles, orders, *, single_min=0.65, single_max=1.20,
                            double_min=1.60,
                            double_max=2.30, planar_deg=30, orthogonal_deg=15):
    """Describe candidate configurational and conformational torsions.

    Fractional bond orders are method-dependent. Candidate cis/trans labels
    describe the explicitly indexed flanking atoms. They are not CIP assignments.
    """
    bridges = {tuple(sorted(edge)) for edge in nx.bridges(graph)}
    bond_types = {}
    output = {}
    for path, angle in angles.items():
        _, b, c, _ = path
        bond = (b, c)
        order = None if orders is None else float((orders[b, c] + orders[c, b]) / 2)
        if bond not in bond_types:
            kind = 'order_unavailable'
            if bond not in bridges:
                kind = 'ring'
            elif order is not None:
                if single_min <= order <= single_max:
                    kind = 'single_bond'
                elif double_min <= order <= double_max:
                    if max(graph.degree[b], graph.degree[c]) > 3:
                        kind = 'multiple_bond_review'
                    elif _equivalent_substituents(graph, b, c) or _equivalent_substituents(graph, c, b):
                        kind = 'equivalent_substituents'
                    else:
                        kind = 'cis_trans_candidate'
                else:
                    kind = 'bond_order_review'
            bond_types[bond] = kind
        label = bond_types[bond]
        if angle is None:
            label = 'undefined'
        elif label == 'cis_trans_candidate':
            cosine = cos(radians(angle))
            planar_limit = cos(radians(planar_deg))
            if abs(cosine) >= planar_limit - 1e-12:
                label = 'cis_candidate' if cosine > 0 else 'trans_candidate'
            else:
                label = 'multiple_bond_review'
        output[path] = BondTorsion(
            angle, order, label, angle is not None and abs(abs(angle) - 90) <= orthogonal_deg,
        )
    return output
