"""Identify equivalent MOUSE minima before acquiring any L1 energies."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from functools import cached_property, lru_cache
from itertools import islice
from math import isfinite

import networkx as nx
import numpy as np

from matrix_chem.average_atomic_masses import atomic_mass
from matrix_chem.geometry_alignment import kabsch_rotation
from matrix_chem.isotopes_table import get_default_isotope
from matrix_chem.topology.pipeline import build_topology_objects

from .bond_torsions import bonded_paths, classify_bond_torsions, measure_torsions

HARTREE_TO_KCAL_MOL = 627.5094740631


@dataclass(frozen=True)
class MouseDuplicateThresholds:
    energy_kcal_mol: float = 0.15
    rmsd_angstrom: float = 0.08
    max_displacement_angstrom: float = 0.16
    charge_electron: float = 0.03
    bond_order: float = 0.08
    spin_electron: float = 0.03
    synthon: tuple[float, float, float, float] = (0.03, 0.10, 0.10, 0.10)
    max_mappings: int = 4096
    torsion_deg: float = 30.0

    def __post_init__(self):
        bounds = (
            self.energy_kcal_mol, self.rmsd_angstrom, self.max_displacement_angstrom,
            self.charge_electron, self.bond_order, self.spin_electron, *self.synthon,
        )
        if len(self.synthon) != 4 or any(not isfinite(x) or x < 0 for x in bounds):
            raise ValueError("duplicate thresholds must be finite and nonnegative")
        if not 0 < self.torsion_deg <= 180:
            raise ValueError("torsion_deg must be in (0, 180]")
        if not isinstance(self.max_mappings, int) or self.max_mappings < 1:
            raise ValueError("max_mappings must be a positive integer")


def mouse_endpoint_record(seed, atomic_numbers, edges, optimization, *, state):
    """Create a JSON-ready endpoint from a converged resident MOUSE optimization."""
    if not optimization.converged or optimization.population is None:
        raise ValueError("a converged MOUSE optimization with retain_population=True is required")
    population = optimization.population
    return {
        "id": seed, "state": state, "atomic_numbers": list(map(int, atomic_numbers)),
        "edges": [list(map(int, edge)) for edge in edges],
        "energy_hartree": float(optimization.energy_hartree),
        "coordinates_angstrom": optimization.coordinates_angstrom.tolist(),
        "charges_electron": population.charges_electron.tolist(),
        "bond_orders": np.asarray(population.bond_orders).tolist(),
        "spin_populations": (
            None if population.spin_populations is None else population.spin_populations.tolist()
        ),
    }


def _optional_array(row, key, shape):
    data = row.get(key)
    if data is None:
        return None
    array = np.asarray(data, dtype=float)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{row['id']}: invalid {key}")
    return array


@lru_cache(maxsize=118)
def _default_mass(number):
    isotope = get_default_isotope(number)
    return isotope.mass if isotope is not None else atomic_mass(number)


class _Endpoint:
    def __init__(self, row, graphs):
        self.seed = row["id"]
        self.state = row["state"]
        self.energy = float(row["energy_hartree"])
        self.numbers = np.asarray(row["atomic_numbers"], dtype=int)
        size = len(self.numbers)
        coordinates = _optional_array(row, "coordinates_angstrom", (size, 3))
        if not isinstance(self.state, str) or not self.state or not size or coordinates is None or not isfinite(self.energy):
            raise ValueError(f"{self.seed}: incomplete MOUSE endpoint")
        self.masses = _optional_array(row, "atomic_masses_amu", (size,))
        if self.masses is None:
            self.masses = np.asarray([_default_mass(number) for number in self.numbers])
        if np.any(~np.isfinite(self.masses)) or np.any(self.masses <= 0):
            raise ValueError(f"{self.seed}: atomic masses must be finite and positive")
        self.coordinates = coordinates - coordinates.mean(axis=0)
        self.charges = _optional_array(row, "charges_electron", (size,))
        self.orders = _optional_array(row, "bond_orders", (size, size))
        self.spins = _optional_array(row, "spin_populations", (size,))
        self.synthons = _optional_array(row, "synthon_descriptors", (size, 4))
        edges = set()
        for left, right in row["edges"]:
            if left == right or not (0 <= left < size and 0 <= right < size):
                raise ValueError(f"{self.seed}: invalid bond edge")
            edges.add((min(left, right), max(left, right)))
        atoms = tuple(zip(self.numbers, self.masses, strict=True))
        key = atoms, tuple(sorted(edges))
        if key not in graphs:
            graph = nx.Graph()
            graph.add_nodes_from((index, {"atom": label}) for index, label in enumerate(atoms))
            graph.add_edges_from(key[1])
            graphs[key] = graph, nx.weisfeiler_lehman_graph_hash(graph, node_attr="atom"), bonded_paths(graph)
        self.graph, graph_hash, self.paths = graphs[key]
        self.bucket = self.state, size, graph_hash

    @cached_property
    def torsions(self):
        return measure_torsions(self.paths, self.coordinates)

    @cached_property
    def axes(self):
        centered = self.coordinates - np.average(self.coordinates, axis=0, weights=self.masses)
        values = np.linalg.svd(centered * np.sqrt(self.masses[:, None]), compute_uv=False)
        return np.pad(values, (0, 3 - len(values)))

    @cached_property
    def principal_moments(self):
        covariance_eigenvalues = self.axes**2
        return covariance_eigenvalues.sum() - covariance_eigenvalues

    @cached_property
    def distances(self):
        pairs = np.triu_indices(len(self.numbers), k=1)
        return np.sort(np.linalg.norm(
            self.coordinates[pairs[0]] - self.coordinates[pairs[1]], axis=1,
        ))

    def synthon_features(self):
        if self.synthons is None and self.charges is not None and self.orders is not None:
            pairs = np.triu_indices(len(self.numbers), k=1)
            orders = dict(zip(zip(*pairs, strict=True), self.orders[pairs], strict=True))
            *_, synthons, _aromaticity = build_topology_objects(
                self.coordinates, self.numbers,
                external_charges=dict(enumerate(self.charges)), bond_order_overrides=orders,
                charge_source="MOUSE GFN2-xTB SCC charge", bond_order_source="MOUSE GFN2-xTB Mayer",
            )
            self.synthons = np.asarray([
                synthons.synthon_feature_vector(index) for index in range(len(self.numbers))
            ])
        return self.synthons

def _matches(left, right, thresholds, *, geometry_only):
    if not geometry_only and any(
        values is None for values in (left.charges, right.charges, left.orders, right.orders)
    ):
        return None
    size = len(left.numbers)
    # Singular values of the mass-centered Cartesian matrix determine the
    # principal moments. Their difference bounds the mass-weighted fit from
    # below, even for an exactly or nearly degenerate inertia tensor.
    inertia_bound = np.linalg.norm(left.axes - right.axes) / np.sqrt(size * left.masses.max())
    if inertia_bound > thresholds.rmsd_angstrom:
        return None
    if np.linalg.norm(left.distances - right.distances) > size * thresholds.rmsd_angstrom:
        return None
    matcher = nx.algorithms.isomorphism.GraphMatcher(
        left.graph, right.graph, node_match=nx.algorithms.isomorphism.categorical_node_match("atom", None),
    )
    for mapping in islice(matcher.isomorphisms_iter(), thresholds.max_mappings):
        order = np.fromiter((mapping[index] for index in range(size)), dtype=np.intp, count=size)
        moving = right.coordinates[order]
        displacement = np.linalg.norm(moving @ kabsch_rotation(moving, left.coordinates) - left.coordinates, axis=1)
        rmsd = float(np.linalg.norm(displacement) / np.sqrt(size))
        if rmsd > thresholds.rmsd_angstrom or displacement.max() > thresholds.max_displacement_angstrom:
            continue
        evidence = {
            "rmsd_angstrom": rmsd, "permutation": order.tolist(),
            "principal_moment_deltas_amu_angstrom2": np.abs(
                left.principal_moments - right.principal_moments,
            ).tolist(),
        }
        if not geometry_only:
            charge_diff = float(np.abs(left.charges - right.charges[order]).max())
            order_diff = float(np.abs(left.orders - right.orders[np.ix_(order, order)]).max())
            if charge_diff > thresholds.charge_electron or order_diff > thresholds.bond_order:
                continue
            # Compare the same physical torsion under the graph/geometry atom mapping.
            # A class boundary (including exactly 90 degrees) is not a veto by itself.
            max_torsion_delta = 0.0
            for path, angle in left.torsions.items():
                target = tuple(mapping[index] for index in path)
                other = right.torsions[target if target[1] < target[2] else target[::-1]]
                if angle is not None and other is not None:
                    delta = abs((angle - other + 180) % 360 - 180)
                    max_torsion_delta = max(max_torsion_delta, delta)
            if max_torsion_delta > thresholds.torsion_deg:
                continue
            if (left.spins is None) != (right.spins is None):
                continue
            if left.spins is not None and np.abs(left.spins - right.spins[order]).max() > thresholds.spin_electron:
                continue
            synthon_diff = np.abs(left.synthon_features() - right.synthon_features()[order]).max(axis=0)
            if np.any(~np.isfinite(synthon_diff)) or np.any(synthon_diff > thresholds.synthon):
                continue
            evidence.update(charge_delta_electron=charge_diff, bond_order_delta=order_diff,
                            synthon_deltas=synthon_diff.tolist(), torsion_delta_deg=max_torsion_delta)
        return evidence
    return None


def deduplicate_mouse_endpoints(records, *, thresholds=None, geometry_only=False, report_torsions=False):
    """Map endpoints directly to surviving representatives using one atom mapping.

    Graph and energy buckets reject most pairs before geometric alignment. A
    mapping cap retains uncertain candidates instead of treating approximate
    or unsearched mappings as evidence of equivalence.
    """
    thresholds = thresholds or MouseDuplicateThresholds()
    graphs = {}
    endpoints = sorted((_Endpoint(row, graphs) for row in records), key=lambda row: (row.energy, row.seed))
    if len({item.seed for item in endpoints}) != len(endpoints):
        raise ValueError("MOUSE endpoint IDs must be unique")
    buckets = defaultdict(deque)
    representatives = []
    duplicate_map = {}
    evidence = {}
    for endpoint in endpoints:
        active = buckets[endpoint.bucket]
        limit = thresholds.energy_kcal_mol / HARTREE_TO_KCAL_MOL
        while active and endpoint.energy - active[0].energy > limit:
            active.popleft()
        for representative in active:
            details = _matches(representative, endpoint, thresholds, geometry_only=geometry_only)
            if details is not None:
                duplicate_map[endpoint.seed] = representative.seed
                evidence[endpoint.seed] = {
                    **details, "energy_delta_kcal_mol": (endpoint.energy - representative.energy) * HARTREE_TO_KCAL_MOL,
                }
                break
        else:
            active.append(endpoint)
            representatives.append(endpoint.seed)
            duplicate_map[endpoint.seed] = endpoint.seed
    report = {"representatives": representatives, "duplicate_map": duplicate_map, "evidence": evidence}
    if report_torsions:
        report["bond_torsions"] = {
            endpoint.seed: [
                {"path": list(path), **vars(torsion)}
                for path, torsion in classify_bond_torsions(
                    endpoint.graph, endpoint.torsions, endpoint.orders,
                ).items()
            ]
            for endpoint in endpoints if duplicate_map[endpoint.seed] == endpoint.seed
        }
    return report


def deduplicate_l1_geometries(records):
    """Remove repeated QM inputs before scoring endpoints or rescuing graphs."""
    thresholds = MouseDuplicateThresholds(
        energy_kcal_mol=0.0, rmsd_angstrom=0.001, max_displacement_angstrom=0.002,
    )
    return deduplicate_mouse_endpoints(
        (dict(row, energy_hartree=0.0) for row in records),
        thresholds=thresholds, geometry_only=True,
    )
