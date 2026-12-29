"""Bulk-referenced metal coordination, separate from legacy covalent CNA.

Distances are in angstrom.  Neither these channels nor their references alter
organic graph perception, Pauling orders, or calibrated synthon descriptors.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from types import MappingProxyType
from typing import Mapping

import numpy as np

from matrix_numerics import resolve_native_backend
from .. import native_topology
from ..spatial_regions import SpatialRegions
from .covalent_radii import covalent_radius
from .gpu_perception import gpu_screen_candidate_pairs
from .metals import is_metal_atomic_number

METAL_COORDINATION_SCHEMA = "matrix.oracle.metal-coordination.v1"


class MissingMetalCoordinationReference(ValueError):
    """The requested bulk pair has no sourced reference in the active table."""


@dataclass(frozen=True)
class CoordinationReference:
    """Plateau boundary and compact-support boundary, with scientific provenance."""

    inner_angstrom: float
    outer_angstrom: float
    source: str

    def __post_init__(self):
        if (not np.isfinite(self.inner_angstrom)
                or not np.isfinite(self.outer_angstrom)
                or not 0 < self.inner_angstrom < self.outer_angstrom
                or not isinstance(self.source, str) or not self.source.strip()):
            raise ValueError("coordination reference requires 0 < inner < outer and a source")


@dataclass(frozen=True)
class BulkCoordinationReference:
    """First and second bulk shells for one explicitly identified crystal phase."""

    first_neighbor_angstrom: float
    second_neighbor_angstrom: float
    phase: str
    source: str

    def __post_init__(self):
        first, second = self.first_neighbor_angstrom, self.second_neighbor_angstrom
        if (not np.isfinite(first) or not np.isfinite(second)
                or not 0 < 1.05 * first < 0.5 * (first + second)
                or not isinstance(self.phase, str) or not self.phase.strip()
                or not isinstance(self.source, str) or not self.source.strip()):
            raise ValueError("bulk reference requires separated positive shells, phase and source")

    def pair_reference(self):
        # The nearest bulk shell has unit weight. The switch ends halfway to
        # the second shell; its value and first two derivatives vanish there.
        return CoordinationReference(
            1.05 * self.first_neighbor_angstrom,
            0.5 * (self.first_neighbor_angstrom + self.second_neighbor_angstrom),
            f"{self.phase}; {self.source}",
        )


# These are the bulk length conventions already used by the Gupta owner.
# A missing element/phase or unlike-metal pair is never assigned an invented
# bulk distance: callers must provide a sourced reference for that pair.
BULK_COORDINATION_REFERENCES = MappingProxyType({
    47: BulkCoordinationReference(
        2.89, np.sqrt(2.0) * 2.89, "fcc",
        "Cleri and Rosato, Phys. Rev. B 48, 22 (1993), doi:10.1103/PhysRevB.48.22",
    ),
    79: BulkCoordinationReference(
        2.88, np.sqrt(2.0) * 2.88, "fcc",
        "Rogan et al., J. Phys.: Condens. Matter 21, 084209 (2009), "
        "doi:10.1088/0953-8984/21/8/084209; Gupta owner length convention",
    ),
})


def coordination_switch_jets(distances, inner, outer, *, backend=None):
    """Return compact C2 weights and radial first/second derivatives.

    This is the quintic plateau switch also used by Gupta angular terms,
    evaluated in a nonnegative factored form. No erf tail is hard-truncated.
    """
    distance, on, off = np.broadcast_arrays(
        np.asarray(distances, dtype=float), np.asarray(inner, dtype=float),
        np.asarray(outer, dtype=float),
    )
    if (not np.isfinite(distance).all() or np.any(distance < 0)
            or not np.isfinite(on).all() or not np.isfinite(off).all()
            or np.any(on <= 0) or np.any(off <= on)):
        raise ValueError("finite nonnegative distances and 0 < inner < outer are required")
    shape = distance.shape
    values = np.column_stack((distance.ravel(), on.ravel(), off.ravel()))
    available = native_topology.has_compiled_coordination_switch()
    selected = resolve_native_backend(
        extension_available=available,
        extension_name="matrix_chem._chem_native.coordination_switch_jets",
        workload_size=distance.size, requested=backend,
    )
    if selected.accelerated:
        return native_topology.compiled_coordination_switch_jets(values).reshape(shape + (3,))
    length = off - on
    t = np.clip((distance - on) / length, 0.0, 1.0)
    u = 1.0 - t
    return np.stack((
        u**3 * (1.0 + 3.0*t + 6.0*t*t),
        -30.0*t*t*u*u / length,
        -60.0*t*u*(1.0 - 2.0*t) / length**2,
    ), axis=-1)


@dataclass(frozen=True)
class MetalCoordination:
    metal_metal: np.ndarray
    metal_ligand: np.ndarray
    pair_indices: np.ndarray
    pair_jets: np.ndarray
    pair_channels: tuple[str, ...]
    references: Mapping[tuple[int, int], CoordinationReference]
    screening_backend: str

    def __post_init__(self):
        for array in (self.metal_metal, self.metal_ligand, self.pair_indices, self.pair_jets):
            array.setflags(write=False)
        object.__setattr__(self, "references", MappingProxyType(dict(self.references)))

    def __reduce__(self):
        return (type(self), (self.metal_metal, self.metal_ligand, self.pair_indices,
                            self.pair_jets, self.pair_channels, dict(self.references),
                            self.screening_backend))

    def to_dict(self):
        """Export both channels, the actual pair references, units and sources."""
        return {"schema": METAL_COORDINATION_SCHEMA, "distance_unit": "angstrom",
                "atom_index_base": 0, "screening_backend": self.screening_backend,
                "metal_metal": self.metal_metal.tolist(),
                "metal_ligand": self.metal_ligand.tolist(),
                "pair_indices": self.pair_indices.tolist(),
                "pair_channels": list(self.pair_channels),
                "pair_jets": self.pair_jets.tolist(),
                "pair_jet_units": ["1", "angstrom^-1", "angstrom^-2"],
                "references": [{"atomic_numbers": list(pair),
                                "inner_angstrom": ref.inner_angstrom,
                                "outer_angstrom": ref.outer_angstrom, "source": ref.source}
                               for pair, ref in self.references.items()]}

    def record(self, atom: int):
        return {"schema": METAL_COORDINATION_SCHEMA,
                "metal_metal": float(self.metal_metal[atom]),
                "metal_ligand": float(self.metal_ligand[atom])}


def _reference_map(overrides):
    result = {}
    for key, reference in (overrides or {}).items():
        if (not isinstance(key, tuple) or len(key) != 2
                or any(not isinstance(z, (int, np.integer)) or not 1 <= z <= 118 for z in key)
                or not isinstance(reference, CoordinationReference)):
            raise ValueError("pair references require two atomic numbers and a CoordinationReference")
        pair = tuple(sorted(map(int, key)))
        if pair in result and result[pair] != reference:
            raise ValueError("conflicting references for the same unordered element pair")
        result[pair] = reference
    return result


def calculate_metal_coordination(coordinates, atomic_numbers, *,
                                 bulk_references=None, pair_references=None, backend=None):
    """Compute separate symmetric atom-wise metal-metal and metal-ligand sums.

    Explicit pair references override bulk values and the declared covalent
    fallback for metal-ligand pairs. There is no unlike-metal mixing rule.
    Nonmetals retain zero metal-metal coordination; metal-ligand coordination
    is reported at both ends of a contact, without entering covalent CNA.
    """
    xyz = np.asarray(coordinates, dtype=float)
    raw = np.asarray(atomic_numbers)
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all()
            or raw.ndim != 1 or len(raw) != len(xyz)
            or not np.issubdtype(raw.dtype, np.integer)
            or np.any(raw < 1) or np.any(raw > 118)):
        raise ValueError("metal coordination requires finite (n,3) coordinates and integer Z in 1..118")
    z = raw.astype(np.intp, copy=False)
    pairs_override = _reference_map(pair_references)
    bulk = dict(BULK_COORDINATION_REFERENCES)
    for number, reference in (bulk_references or {}).items():
        if (not isinstance(number, (int, np.integer)) or not is_metal_atomic_number(number)
                or not isinstance(reference, BulkCoordinationReference)):
            raise ValueError("bulk overrides require a metal atomic number and BulkCoordinationReference")
        bulk[int(number)] = reference
    unique, counts = np.unique(z, return_counts=True)
    references = {}
    for a, left in enumerate(unique):
        for b in range(a, len(unique)):
            right = unique[b]
            if left == right and counts[a] < 2:
                continue
            lm, rm = is_metal_atomic_number(left), is_metal_atomic_number(right)
            if not lm and not rm:
                continue
            pair = (int(left), int(right))
            if pair in pairs_override:
                ref = pairs_override[pair]
            elif lm and rm:
                if left != right or int(left) not in bulk:
                    raise MissingMetalCoordinationReference(
                        f"explicit bulk/pair reference required for metal pair {pair}")
                ref = bulk[int(left)].pair_reference()
            else:
                # Metal-ligand distances are chemical contact references, not
                # metal bulk distances. This fallback is explicit in provenance;
                # it does not change legacy organic CNA or nonbonded exclusions.
                radius = float(covalent_radius(int(left))) + float(covalent_radius(int(right)))
                ref = CoordinationReference(
                    1.05 * radius, (4.0/3.0) * radius,
                    "metal-ligand covalent-radius fallback; Mantina-Truhlar radii; "
                    "inner=1.05*(ri+rj), outer=(4/3)*(ri+rj)",
                )
            references[pair] = ref
    empty = np.zeros(len(z))
    if not references:
        return MetalCoordination(empty, empty.copy(), np.empty((0, 2), dtype=np.intp),
                                 np.empty((0, 3)), (), MappingProxyType({}), "none")
    cutoff = max(ref.outer_angstrom for ref in references.values())
    gpu = gpu_screen_candidate_pairs(xyz, cutoff=cutoff)
    if gpu is None:
        regions = SpatialRegions.build(xyz, cell_size=cutoff)
        candidates = sorted(regions.candidate_pairs(cutoff))
        screening = "spatial-regions-cpu"
    else:
        candidates = sorted(zip(map(int, gpu.left), map(int, gpu.right)))
        screening = f"{gpu.backend}-{gpu.device}-{gpu.screening_precision}/float64-certified"
    selected, distances, on, off, channels = [], [], [], [], []
    for i, j in candidates:
        ref = references.get(tuple(sorted((int(z[i]), int(z[j])))))
        if ref is None:
            continue
        distance = float(np.linalg.norm(xyz[i] - xyz[j]))
        if distance > ref.outer_angstrom:
            continue
        if distance == 0:
            raise ValueError("coincident atoms in metal coordination")
        selected.append((i, j)); distances.append(distance)
        on.append(ref.inner_angstrom); off.append(ref.outer_angstrom)
        channels.append("metal-metal" if is_metal_atomic_number(z[i])
                        and is_metal_atomic_number(z[j]) else "metal-ligand")
    indices = np.asarray(selected, dtype=np.intp).reshape(-1, 2)
    jets = coordination_switch_jets(distances, on, off, backend=backend)
    sums = []
    for channel in ("metal-metal", "metal-ligand"):
        mask = np.array([value == channel for value in channels], dtype=bool)
        sums.append(np.bincount(indices[mask, 0], weights=jets[mask, 0], minlength=len(z))
                    + np.bincount(indices[mask, 1], weights=jets[mask, 0], minlength=len(z)))
    return MetalCoordination(*sums, indices, jets, tuple(channels),
                             MappingProxyType(references), screening)


def metal_coordination_section_lines(graph):
    """Automatic XYXIN/XYZIN output, keeping the legacy SYNTHONS schema intact."""
    if not any(is_metal_atomic_number(number) for number in graph.Z):
        return []
    lines = [f"SCHEMA {METAL_COORDINATION_SCHEMA}", "INDEXING ATOMS=ONE_BASED",
             "UNITS DISTANCE=ANGSTROM", "COVALENT_CNA_POLICY LEGACY_UNCHANGED"]
    try:
        result = graph.metal_coordination
    except MissingMetalCoordinationReference as exc:
        return [*lines, "STATUS MISSING_REFERENCE", f"REASON {exc}"]
    lines.extend(["STATUS AVAILABLE", "COLUMNS ATOM COVALENT_CNA METAL_METAL METAL_LIGAND"])
    for atom in range(graph.natoms):
        lines.append(f"{atom+1} {graph.coordination_numbers[atom]:.12g} "
                     f"{result.metal_metal[atom]:.12g} {result.metal_ligand[atom]:.12g}")
    lines.append("REFERENCES_JSON " + json.dumps(result.to_dict()["references"], sort_keys=True))
    return lines
