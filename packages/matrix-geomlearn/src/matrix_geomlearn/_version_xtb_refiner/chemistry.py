"""Dependency-free chemistry helpers used during dataset preparation."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from itertools import combinations


# Elements present in the current LCB25 HPCS2/PCS2 intersection. Values are
# atomic number, standard atomic weight, and single-bond covalent radius (A).
ELEMENTS: dict[str, tuple[int, float, float]] = {
    "H": (1, 1.008, 0.31),
    "B": (5, 10.81, 0.84),
    "C": (6, 12.011, 0.76),
    "N": (7, 14.007, 0.71),
    "O": (8, 15.999, 0.66),
    "F": (9, 18.998, 0.57),
    "P": (15, 30.974, 1.07),
    "S": (16, 32.06, 1.05),
    "Cl": (17, 35.45, 1.02),
}

MAX_COORDINATION = {
    "H": 1,
    "B": 4,
    "C": 4,
    "N": 4,
    "O": 2,
    "F": 1,
    "P": 6,
    "S": 6,
    "Cl": 1,
}


@dataclass(frozen=True)
class Atom:
    symbol: str
    xyz: tuple[float, float, float]

    @property
    def atomic_number(self) -> int:
        return ELEMENTS[self.symbol][0]

    @property
    def mass(self) -> float:
        return ELEMENTS[self.symbol][1]

    @property
    def covalent_radius(self) -> float:
        return ELEMENTS[self.symbol][2]


def distance(a: Atom, b: Atom) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a.xyz, b.xyz)))


def infer_bonds(atoms: list[Atom], tolerance: float = 0.40) -> list[tuple[int, int]]:
    """Infer a valence-constrained covalent graph from interatomic distances.

    Short strained-ring contacts make an unconstrained radius cutoff assign five
    neighbors to carbon in this dataset. Candidate pairs are therefore ranked by
    normalized distance and accepted only while both coordination caps allow it.
    """
    candidates: list[tuple[float, int, int]] = []
    for i, j in combinations(range(len(atoms)), 2):
        d = distance(atoms[i], atoms[j])
        radii_sum = atoms[i].covalent_radius + atoms[j].covalent_radius
        cutoff = radii_sum + tolerance
        if 0.4 < d <= cutoff:
            candidates.append((d / radii_sum, i, j))
    degree = [0] * len(atoms)
    bonds: list[tuple[int, int]] = []
    for _, i, j in sorted(candidates):
        if degree[i] >= MAX_COORDINATION[atoms[i].symbol]:
            continue
        if degree[j] >= MAX_COORDINATION[atoms[j].symbol]:
            continue
        bonds.append((i, j))
        degree[i] += 1
        degree[j] += 1
    return sorted(bonds)


def graph_distances(n_atoms: int, bonds: list[tuple[int, int]], start: int) -> list[int]:
    neighbors = neighbor_lists(n_atoms, bonds)
    distances = [-1] * n_atoms
    distances[start] = 0
    queue = [start]
    for atom in queue:
        for neighbor in neighbors[atom]:
            if distances[neighbor] < 0:
                distances[neighbor] = distances[atom] + 1
                queue.append(neighbor)
    return distances


def hydrogen_bond_candidates(
    atoms: list[Atom],
    bonds: list[tuple[int, int]],
    max_ha: float = 3.20,
    max_da: float = 3.80,
    min_angle_degrees: float = 90.0,
) -> list[dict[str, float | list[int] | str]]:
    """Find broad, smoothly scored intramolecular D-H...A candidates.

    Donor/acceptor chemistry is necessarily approximate for XYZ input. The
    broad candidate definition is intentional: the network receives a strength
    rather than a brittle binary label. Graph-near contacts are excluded.
    """
    neighbors = neighbor_lists(len(atoms), bonds)
    donors = [
        (d, h)
        for d, ns in enumerate(neighbors)
        if atoms[d].symbol in {"N", "O", "S"}
        for h in ns
        if atoms[h].symbol == "H"
    ]
    acceptors = [
        i
        for i, atom in enumerate(atoms)
        if atom.symbol in {"N", "O", "S", "F", "Cl"}
        and len(neighbors[i]) <= MAX_COORDINATION[atom.symbol]
    ]
    result: list[dict[str, float | list[int] | str]] = []
    min_cosine = math.cos(math.radians(min_angle_degrees))
    for donor, hydrogen in donors:
        topological = graph_distances(len(atoms), bonds, hydrogen)
        for acceptor in acceptors:
            if acceptor in {donor, hydrogen} or 0 <= topological[acceptor] <= 2:
                continue
            r_ha = distance(atoms[hydrogen], atoms[acceptor])
            r_da = distance(atoms[donor], atoms[acceptor])
            cosine = angle_cosine(atoms[donor], atoms[hydrogen], atoms[acceptor])
            if r_ha > max_ha or r_da > max_da or cosine > min_cosine:
                continue
            distance_score = 1.0 / (1.0 + math.exp((r_ha - 2.60) / 0.25))
            donor_acceptor_score = 1.0 / (1.0 + math.exp((r_da - 3.50) / 0.25))
            angular_score = ((1.0 - cosine) * 0.5) ** 2
            score = distance_score * donor_acceptor_score * angular_score
            result.append(
                {
                    "atoms": [donor, hydrogen, acceptor],
                    "donor_type": atoms[donor].symbol,
                    "acceptor_type": atoms[acceptor].symbol,
                    "h_acceptor_distance": r_ha,
                    "donor_acceptor_distance": r_da,
                    "angle_cosine": cosine,
                    "score": score,
                }
            )
    return result


def pauling_bond_order(a: Atom, b: Atom, decay: float = 0.30) -> float:
    """Continuous Pauling order P=exp((r_single-r)/b), using covalent radii.

    The descriptor is deliberately continuous: it is not claimed to be a
    discrete chemical bond order. The decay is configurable during preparation.
    """
    r_single = a.covalent_radius + b.covalent_radius
    return math.exp((r_single - distance(a, b)) / decay)


def neighbor_lists(n_atoms: int, bonds: list[tuple[int, int]]) -> list[list[int]]:
    neighbors = [[] for _ in range(n_atoms)]
    for i, j in bonds:
        neighbors[i].append(j)
        neighbors[j].append(i)
    return neighbors


def angle_cosine(a: Atom, center: Atom, c: Atom) -> float:
    u = tuple(x - y for x, y in zip(a.xyz, center.xyz))
    v = tuple(x - y for x, y in zip(c.xyz, center.xyz))
    nu = math.sqrt(sum(x * x for x in u))
    nv = math.sqrt(sum(x * x for x in v))
    return sum(x * y for x, y in zip(u, v)) / max(nu * nv, 1e-12)


def atom_descriptors(
    atoms: list[Atom],
    bonds: list[tuple[int, int]],
    decay: float = 0.30,
    hydrogen_bonds: list[dict[str, float | list[int] | str]] | None = None,
) -> list[dict[str, float]]:
    """Compute delocalization, coordination, and normalized angular rigidity.

    D_i follows the requested product exactly. log_D is stored as a numerically
    stable companion feature. C_i is the Pauling-order weighted neighbor Z.

    Rigidity improves the raw sum of cos^2(theta) by weighting each angular pair
    with P_ij*P_ik and normalizing by the total pair weight. This keeps R in
    [0,1] and prevents coordination number from being counted twice.
    """
    neighbors = neighbor_lists(len(atoms), bonds)
    result: list[dict[str, float]] = []
    donor_strength = [0.0] * len(atoms)
    hydrogen_strength = [0.0] * len(atoms)
    acceptor_strength = [0.0] * len(atoms)
    hbond_count = [0.0] * len(atoms)
    for candidate in hydrogen_bonds or []:
        donor, hydrogen, acceptor = candidate["atoms"]
        score = float(candidate["score"])
        donor_strength[donor] += score
        hydrogen_strength[hydrogen] += score
        acceptor_strength[acceptor] += score
        for index in (donor, hydrogen, acceptor):
            hbond_count[index] += 1.0
    for i, atom in enumerate(atoms):
        orders = {j: pauling_bond_order(atom, atoms[j], decay) for j in neighbors[i]}
        delocalization = math.prod(1.0 + p for p in orders.values())
        order_sum = sum(orders.values())
        coordination = (
            sum(p * atoms[j].atomic_number for j, p in orders.items()) / order_sum
            if order_sum
            else 0.0
        )
        rigid_num = 0.0
        rigid_den = 0.0
        for j, k in combinations(neighbors[i], 2):
            weight = orders[j] * orders[k]
            cosine = angle_cosine(atoms[j], atom, atoms[k])
            rigid_num += weight * cosine * cosine
            rigid_den += weight
        rigidity = rigid_num / rigid_den if rigid_den else 0.0
        result.append(
            {
                "delocalization": delocalization,
                "log_delocalization": math.log(max(delocalization, 1e-12)),
                "coordination": coordination,
                "rigidity": rigidity,
                "weighted_degree": order_sum,
                "degree": float(len(neighbors[i])),
                "hbond_donor_strength": donor_strength[i],
                "hbond_hydrogen_strength": hydrogen_strength[i],
                "hbond_acceptor_strength": acceptor_strength[i],
                "hbond_count": hbond_count[i],
            }
        )
    return result


def valence_angles(n_atoms: int, bonds: list[tuple[int, int]]) -> list[tuple[int, int, int]]:
    neighbors = neighbor_lists(n_atoms, bonds)
    return [(j, i, k) for i, ns in enumerate(neighbors) for j, k in combinations(ns, 2)]


def valence_quartets(
    n_atoms: int, bonds: list[tuple[int, int]]
) -> list[tuple[int, int, int, int]]:
    """Return unique bonded 1-4 paths, canonicalized under path reversal."""
    neighbors = neighbor_lists(n_atoms, bonds)
    quartets: set[tuple[int, int, int, int]] = set()
    for j, k in bonds:
        for i in neighbors[j]:
            if i == k:
                continue
            for l in neighbors[k]:
                if l == j or l == i:
                    continue
                path = (i, j, k, l)
                quartets.add(min(path, path[::-1]))
    return sorted(quartets)


def scaffold_hash(atoms: list[Atom], bonds: list[tuple[int, int]], rounds: int = 3) -> str:
    """Small WL-style heavy-atom graph hash for leakage-resistant splitting."""
    heavy = [i for i, atom in enumerate(atoms) if atom.symbol != "H"]
    heavy_set = set(heavy)
    neighbors = neighbor_lists(len(atoms), bonds)
    colors = {i: atoms[i].symbol for i in heavy}
    for _ in range(rounds):
        colors = {
            i: hashlib.sha1(
                (colors[i] + "|" + "|".join(sorted(colors[j] for j in neighbors[i] if j in heavy_set))).encode()
            ).hexdigest()[:12]
            for i in heavy
        }
    signature = ";".join(sorted(colors.values())) or "hydrogen-only"
    return hashlib.sha1(signature.encode()).hexdigest()[:16]
