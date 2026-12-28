"""Enumerate small colored connectivity graphs and make electronic-search seeds."""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations, permutations, product
from numbers import Integral
from typing import Mapping, Sequence

from matrix_chem.topology.elements import atomic_number, atomic_symbol

SCHEMA = "matrix.oracle.connectivity_seeds.v1"


def enumerate_connectivities(
    elements: Sequence[str],
    max_degree: Mapping[str, int],
    *,
    min_degree: Mapping[str, int] | None = None,
    allowed_pairs: Sequence[tuple[str, str]] | None = None,
    strategy: str = "auto",
    search_budget: int = 2_000_000,
) -> dict:
    """Return all connected simple graphs, modulo identical-atom permutations.

    Degree bounds and allowed pairs are constraints on the graph search only.
    Auto uses a canonical edge prefix through six atoms and exact colored
    connected vertex augmentation for larger systems. A budget violation
    raises rather than silently returning an incomplete enumeration.
    """
    numbers = [atomic_number(element) for element in elements]
    if len(numbers) < 2 or any(z is None or not 1 <= z <= 118 for z in numbers):
        raise ValueError("Provide at least two real atoms, with element symbols")
    atoms = tuple(atomic_symbol(z) for z in sorted(numbers))
    if set(atoms) != set(max_degree) or any(
        not isinstance(cap, Integral) or isinstance(cap, bool) or cap < 1
        for cap in max_degree.values()
    ):
        raise ValueError("Provide one positive integer degree cap for every element")
    minima = dict.fromkeys(atoms, 1)
    if min_degree:
        if set(min_degree) - set(atoms) or any(
            not isinstance(d, Integral)
            or isinstance(d, bool)
            or not 1 <= d <= min(len(atoms) - 1, max_degree[a])
            for a, d in min_degree.items()
            if a in max_degree
        ):
            raise ValueError(
                "Minimum degrees must be positive, applicable and within the degree caps"
            )
        minima.update(min_degree)
    allowed = None
    if allowed_pairs is not None:
        if any(len(pair) != 2 or set(pair) - set(atoms) for pair in allowed_pairs):
            raise ValueError("Allowed edge pairs must name two elements present in the formula")
        allowed = {tuple(sorted(pair)) for pair in allowed_pairs}
    if (
        not isinstance(search_budget, Integral)
        or isinstance(search_budget, bool)
        or search_budget < 1
    ):
        raise ValueError("search_budget must be a positive integer")
    if strategy == "auto":
        strategy = "prefix" if len(atoms) <= 6 else "growth"
    if strategy == "prefix" and len(atoms) <= 6:
        graphs, visited = _enumerate_prefix(atoms, max_degree, minima, allowed, search_budget)
    elif strategy == "growth":
        graphs, visited = _enumerate_growth(atoms, max_degree, minima, allowed, search_budget)
    else:
        raise ValueError("Choose auto, growth, or prefix (prefix supports up to six atoms)")
    return dict(
        schema=SCHEMA,
        elements=list(atoms),
        max_degree=dict(sorted(max_degree.items())),
        min_degree=dict(sorted(minima.items())),
        allowed_pairs=sorted(allowed) if allowed is not None else None,
        strategy=strategy,
        visited_nodes=visited,
        search_budget=int(search_budget),
        index_base=0,
        graphs=graphs,
    )


def _allow(a, b, allowed):
    return allowed is None or tuple(sorted((a, b))) in allowed


def _enumerate_prefix(atoms, max_degree, minima, allowed, budget):
    n = len(atoms)
    caps = [min(n - 1, max_degree[a]) for a in atoms]
    floors = [minima[a] for a in atoms]
    pairs = [(i, j) for i, j in combinations(range(n), 2) if _allow(atoms[i], atoms[j], allowed)]
    n_edges = len(pairs)
    indices = {edge: i for i, edge in enumerate(pairs)}
    groups = [[i for i, a in enumerate(atoms) if a == element] for element in dict.fromkeys(atoms)]
    relabelings = []
    for assignments in product(*(permutations(group) for group in groups)):
        p = list(range(n))
        for group, assignment in zip(groups, assignments, strict=True):
            for i, j in zip(group, assignment, strict=True):
                p[i] = j
        relabelings.append([indices[tuple(sorted((p[i], p[j])))] for i, j in pairs])
    # Visit highest bits first. An already decided leading difference under
    # a color-preserving relabeling can reject the entire remaining branch.
    identity = list(range(n_edges))
    relabelings = [p for p in relabelings if p != identity]
    degree = [0] * n
    neighbor_bits = [0] * n
    incident_below = [[0] * n for _ in range(n_edges)]
    for k, (i, j) in enumerate(pairs):
        if k:
            incident_below[k] = incident_below[k - 1].copy()
        incident_below[k][i] += 1
        incident_below[k][j] += 1
    graphs = []
    visited = 0

    def smaller_decided_prefix(mask, k):
        for p in relabelings:
            for index in range(n_edges - 1, k, -1):
                mapped = p[index]
                if mapped <= k:
                    break
                a = (mask >> index) & 1
                b = (mask >> mapped) & 1
                if a != b:
                    if b < a:
                        return True
                    break
        return False

    def visit(k, mask, used):
        nonlocal visited
        visited += 1
        if visited > budget:
            raise ValueError(
                f"Graph search budget ({budget}) exceeded; no partial inventory returned"
            )
        if used + k + 1 < n - 1 or sum(cap - d for cap, d in zip(caps, degree, strict=True)) < 2 * (
            n - 1 - used
        ):
            return
        left = incident_below[k] if k >= 0 else [0] * n
        if any(d + avail < floor for d, avail, floor in zip(degree, left, floors, strict=True)):
            return
        if smaller_decided_prefix(mask, k):
            return
        if k < 0:
            seen, pending = 0, 1
            while pending:
                bit = pending & -pending
                pending ^= bit
                seen |= bit
                pending |= neighbor_bits[bit.bit_length() - 1] & ~seen
            if seen == (1 << n) - 1:
                edges = [list(edge) for i, edge in enumerate(pairs) if mask & (1 << i)]
                graphs.append(
                    dict(id=f"g{mask:0{(n_edges + 3) // 4}x}", edges=edges, cycle_rank=used - n + 1)
                )
            return
        i, j = pairs[k]
        visit(k - 1, mask, used)
        if degree[i] < caps[i] and degree[j] < caps[j]:
            degree[i] += 1
            degree[j] += 1
            neighbor_bits[i] ^= 1 << j
            neighbor_bits[j] ^= 1 << i
            visit(k - 1, mask | (1 << k), used + 1)
            neighbor_bits[i] ^= 1 << j
            neighbor_bits[j] ^= 1 << i
            degree[i] -= 1
            degree[j] -= 1

    visit(n_edges - 1, 0, 0)
    return graphs, visited


def _enumerate_growth(atoms, caps, minima, allowed, budget):
    """Grow connected graphs; exact isomorphism resolves invariant collisions."""
    import networkx as nx

    target = Counter(atoms)
    species = list(target)
    node_match = nx.algorithms.isomorphism.categorical_node_match("element", None)
    frontier = [nx.Graph([(0, 0)]) for _ in species]
    for g, a in zip(frontier, species, strict=True):
        g.remove_edge(0, 0)
        g.nodes[0]["element"] = a
    visited = 0
    for size in range(1, len(atoms)):
        buckets = defaultdict(list)
        fresh = []
        for graph in frontier:
            elements = nx.get_node_attributes(graph, "element")
            present = Counter(elements.values())
            for a in species:
                if present[a] >= target[a]:
                    continue
                eligible = [
                    i
                    for i in graph
                    if graph.degree(i) < caps[elements[i]] and _allow(a, elements[i], allowed)
                ]
                remaining = target - present - Counter({a: 1})

                def can_grow(g):
                    eligible_future = {
                        b: sum(count for c, count in remaining.items() if _allow(b, c, allowed))
                        for b in species
                    }
                    return all(
                        g.degree(i) + eligible_future[g.nodes[i]["element"]]
                        >= minima[g.nodes[i]["element"]]
                        for i in g
                    )

                for k in range(1, min(caps[a], len(eligible)) + 1):
                    for neighborhood in combinations(eligible, k):
                        visited += 1
                        if visited > budget:
                            raise ValueError(
                                f"Graph search budget ({budget}) exceeded; no partial inventory returned"
                            )
                        child = graph.copy()
                        child.add_node(size, element=a)
                        child.add_edges_from((i, size) for i in neighborhood)
                        if not can_grow(child):
                            continue
                        label = nx.weisfeiler_lehman_graph_hash(
                            child, node_attr="element", iterations=3
                        )
                        group = buckets[label]
                        if any(
                            nx.is_isomorphic(child, old, node_match=node_match) for old in group
                        ):
                            continue
                        group.append(child)
                        fresh.append(child)
        frontier = fresh
    pairs = list(combinations(range(len(atoms)), 2))
    index = {edge: i for i, edge in enumerate(pairs)}
    graphs = []
    for graph in frontier:
        order = sorted(graph, key=lambda i: atomic_number(graph.nodes[i]["element"]))
        p = {i: j for j, i in enumerate(order)}
        edges = sorted(tuple(sorted((p[i], p[j]))) for i, j in graph.edges)
        mask = sum(1 << index[edge] for edge in edges)
        graphs.append(
            dict(
                id=f"a{mask:0{(len(pairs) + 3) // 4}x}",
                edges=[list(edge) for edge in edges],
                cycle_rank=len(edges) - len(atoms) + 1,
            )
        )
    return sorted(graphs, key=lambda g: g["id"]), visited


def build_connectivity_seeds(
    elements: Sequence[str],
    max_degree: Mapping[str, int],
    *,
    starts: int = 3,
    seed: int = 0,
    min_degree: Mapping[str, int] | None = None,
    allowed_pairs: Sequence[tuple[str, str]] | None = None,
    strategy: str = "auto",
    search_budget: int = 2_000_000,
) -> dict:
    """Embed each graph in 3D without optimizing an electronic energy."""
    import numpy as np
    from scipy.optimize import least_squares
    from matrix_chem.topology.covalent_radii import covalent_radius

    if not isinstance(starts, Integral) or isinstance(starts, bool) or not 1 <= starts <= 64:
        raise ValueError("starts must be an integer between 1 and 64")
    if not isinstance(seed, Integral) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    result = enumerate_connectivities(
        elements,
        max_degree,
        min_degree=min_degree,
        allowed_pairs=allowed_pairs,
        strategy=strategy,
        search_budget=search_budget,
    )
    atoms = result["elements"]
    i, j = np.triu_indices(len(atoms), k=1)
    radii = np.array([covalent_radius(atomic_number(a)) for a in atoms])
    radius_sums = radii[i] + radii[j]
    result.update(
        starts_per_graph=int(starts),
        seed=int(seed),
        coordinate_unit="angstrom",
        embedding="random_distance_fit_v1",
    )
    for graph in result["graphs"]:
        edge_set = {tuple(edge) for edge in graph["edges"]}
        bonded = np.array([(a, b) in edge_set for a, b in zip(i, j, strict=True)])
        nonbonded_limit = 1.28 * radius_sums
        row = np.arange(len(i))[:, None]
        xyz_columns = np.arange(3)
        ji, jj = 3 * i[:, None] + xyz_columns, 3 * j[:, None] + xyz_columns
        anchor_jac = 0.035 * np.eye(3 * len(atoms))

        def residual(flat):
            xyz = flat.reshape(-1, 3)
            d = np.linalg.norm(xyz[i] - xyz[j], axis=1)
            fit = np.where(bonded, 3 * (d - radius_sums), 2 * np.minimum(0.0, d - nonbonded_limit))
            return np.r_[fit, 0.035 * (flat - anchor)]

        def jacobian(flat):
            xyz = flat.reshape(-1, 3)
            difference = xyz[i] - xyz[j]
            d = np.linalg.norm(difference, axis=1)
            weight = np.where(bonded, 3.0, 2.0 * (d < nonbonded_limit))
            slopes = difference * (weight / np.maximum(d, 1e-14))[:, None]
            jac = np.zeros((len(i), flat.size))
            jac[row, ji] = slopes
            jac[row, jj] = -slopes
            return np.vstack((jac, anchor_jac))

        graph["seeds"] = []
        for start in range(starts):
            rng = np.random.default_rng([seed, int(graph["id"][1:], 16), start])
            xyz = rng.normal(size=(len(atoms), 3))
            xyz -= xyz.mean(0)
            anchor = xyz.ravel()
            opt = least_squares(residual, anchor, jac=jacobian, max_nfev=300)
            coords = opt.x.reshape(-1, 3)
            coords -= coords.mean(0)
            d = np.linalg.norm(coords[i] - coords[j], axis=1)
            graph["seeds"].append(
                dict(
                    id=f"{graph['id']}-s{start + 1:02d}",
                    coordinates_angstrom=coords.tolist(),
                    converged=bool(opt.success),
                    max_bond_error_angstrom=float(np.max(abs(d[bonded] - radius_sums[bonded]))),
                )
            )
    return result
