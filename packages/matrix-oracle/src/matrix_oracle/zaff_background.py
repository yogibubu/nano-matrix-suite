"""Authoritative ORACLE chemical background for every ZAFF0 construction.

ZAFF0 must not reconstruct chemistry inside ARCHITECT.  This module owns the
geometry-first fallback used when no frozen ORACLE artifact is supplied and
separates multicentre haptic contacts from the covalent graph used for atom
typing, valence angles, and torsions.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from matrix_chem import build_topology_objects
from matrix_chem.topology.atomic_synthons import AtomicSynthons
from matrix_chem.topology.metals import is_metal_atomic_number
from matrix_chem.topology.ringset import RingSet


ORACLE_ZAFF0_BACKGROUND_SCHEMA = "matrix.oracle.zaff0-background.v1"


@dataclass(frozen=True)
class OracleHapticInteraction:
    metal_atom: int
    donor_atoms: tuple[int, ...]
    source: str

    @property
    def spokes(self) -> tuple[tuple[int, int], ...]:
        return tuple(
            sorted(tuple(sorted((self.metal_atom, atom))) for atom in self.donor_atoms)
        )


@dataclass(frozen=True)
class OracleZaff0Background:
    continuous_graph: object
    interaction_graph: object
    valence_graph: object
    rings: object
    synthons: AtomicSynthons
    aromaticity: object
    haptic_interactions: tuple[OracleHapticInteraction, ...]
    schema: str = ORACLE_ZAFF0_BACKGROUND_SCHEMA

    @property
    def interaction_bonds(self) -> tuple[tuple[int, int], ...]:
        return tuple(tuple(map(int, pair)) for pair in self.interaction_graph.bonds)

    def torsion_rule(self, atoms) -> dict[str, object]:
        """Freeze the rotor classification from this already perceived graph."""
        from matrix_chem.topology.torsion_policy import torsion_chemical_rule, saturated_torsion_center
        atoms=tuple(map(int,atoms))
        if len(atoms)!=4 or len(set(atoms))!=4:
            raise ValueError('ORACLE torsion rule requires four distinct atoms')
        pair=tuple(sorted(atoms[1:3]))
        if pair not in {tuple(sorted(map(int,p))) for p in self.valence_graph.bonds}:
            raise ValueError('torsion central bond is absent from the ORACLE covalent graph')
        rings=self.rings.bond_to_rings.get(pair,())
        record=torsion_chemical_rule(
            [self.synthons.Z[i] for i in pair],
            [len(self.valence_graph.adjacency[i]) for i in pair],
            [self.synthons.electron_domains(i) for i in pair],
            [self.synthons.pi_index(i) for i in pair],
            central_bond_order=self.synthons.bond_order(*pair),
            ring_size=min((len(self.rings.rings[i].atoms) for i in rings),default=0))
        return {**record,'owner':'ORACLE','central_bond':list(pair),'atoms':list(atoms),
            'terminal_saturated_centres':[saturated_torsion_center(
                len(self.valence_graph.adjacency[i]),self.synthons.electron_domains(i),
                self.synthons.pi_index(i)) for i in (atoms[0],atoms[3])]}

    def provenance(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "owner": "ORACLE",
            "interaction_graph_bond_count": len(self.interaction_bonds),
            "covalent_valence_bond_count": len(self.valence_graph.bonds),
            "haptic_interactions": [
                {
                    "metal_atom": item.metal_atom,
                    "donor_atoms": list(item.donor_atoms),
                    "hapticity": len(item.donor_atoms),
                    "source": item.source,
                }
                for item in self.haptic_interactions
            ],
        }


def build_zaff0_background(
    coordinates_angstrom: np.ndarray,
    atomic_numbers: Sequence[int],
    *,
    external_charges: Mapping[int, float] | None = None,
    bond_order_overrides: Mapping[tuple[int, int], float] | None = None,
    charge_source: str = "ORACLE electronegativity estimate",
    bond_order_source: str = "ORACLE Pauling estimate",
) -> OracleZaff0Background:
    """Build the only permitted perception background for ZAFF0.

    The interaction graph retains metal--donor spokes needed by radial and
    non-bonded terms.  When ORACLE recognizes an eta-coordinated aromatic
    ring, those spokes are removed from the covalent valence graph.  They can
    therefore neither change ligand hybridization nor generate the pairwise
    donor--metal--donor angle explosion of an atom-centred graph.
    """

    continuous, interaction, _rings, raw_synthons, aromaticity = build_topology_objects(
        coordinates_angstrom,
        atomic_numbers,
        external_charges=external_charges,
        bond_order_overrides=bond_order_overrides,
        charge_source=charge_source,
        bond_order_source=bond_order_source,
    )
    haptic = _recognized_haptic_interactions(interaction, aromaticity, atomic_numbers)
    spokes = {pair for item in haptic for pair in item.spokes}
    if not spokes:
        return OracleZaff0Background(
            continuous_graph=continuous,
            interaction_graph=interaction,
            valence_graph=interaction,
            rings=_rings,
            synthons=raw_synthons,
            aromaticity=aromaticity,
            haptic_interactions=(),
        )

    valence = deepcopy(interaction)
    if spokes:
        valence.bonds = [
            pair for pair in valence.bonds if tuple(sorted(map(int, pair))) not in spokes
        ]
        for left, right in spokes:
            valence.adjacency[left].discard(right)
            valence.adjacency[right].discard(left)
        # A native cycle cache belongs to the unmodified interaction graph.
        for name in (
            "native_cycle_basis",
            "native_cycle_candidate_count",
            "native_cycle_rank",
            "native_cycle_bonds",
        ):
            if hasattr(valence, name):
                delattr(valence, name)

    rings = RingSet(valence, coords=np.asarray(coordinates_angstrom, dtype=float))
    synthons = AtomicSynthons(
        Z=np.asarray(atomic_numbers, dtype=int),
        coords=np.asarray(coordinates_angstrom, dtype=float),
        neighbors=[sorted(map(int, values)) for values in valence.adjacency],
        # Descriptor coordination is covalent here.  Multicentre coordination
        # is retained separately and must not turn an aromatic donor into an
        # apparent tetrahedral atom.
        coordination_numbers=np.asarray(
            [len(values) for values in valence.adjacency], dtype=float
        ),
    )
    synthons._external_charges = getattr(raw_synthons, "_external_charges", None)
    synthons._external_bond_orders = getattr(raw_synthons, "_external_bond_orders", None)
    synthons._charge_source = getattr(raw_synthons, "_charge_source", charge_source)
    synthons._bond_order_source = getattr(
        raw_synthons, "_bond_order_source", bond_order_source
    )
    return OracleZaff0Background(
        continuous_graph=continuous,
        interaction_graph=interaction,
        valence_graph=valence,
        rings=rings,
        synthons=synthons,
        # Keep ORACLE's metal-aware aromatic assignment.  Recomputing it after
        # removing eta spokes would discard the six-electron Cp assignment.
        aromaticity=aromaticity,
        haptic_interactions=haptic,
    )


def _recognized_haptic_interactions(
    graph, aromaticity, atomic_numbers: Sequence[int]
) -> tuple[OracleHapticInteraction, ...]:
    numbers = tuple(map(int, atomic_numbers))
    result: list[OracleHapticInteraction] = []
    seen: set[tuple[int, tuple[int, ...]]] = set()
    for assignment in aromaticity.assignments:
        donors = tuple(sorted(map(int, assignment.atoms)))
        if len(donors) < 3:
            continue
        common_metals = set(graph.adjacency[donors[0]])
        for donor in donors[1:]:
            common_metals.intersection_update(graph.adjacency[donor])
        for metal in sorted(common_metals):
            if not is_metal_atomic_number(numbers[int(metal)]):
                continue
            key = (int(metal), donors)
            if key in seen:
                continue
            seen.add(key)
            result.append(
                OracleHapticInteraction(
                    metal_atom=int(metal),
                    donor_atoms=donors,
                    source=f"ORACLE_AROMATICITY:{assignment.criterion}",
                )
            )
    return tuple(result)


__all__ = [
    "ORACLE_ZAFF0_BACKGROUND_SCHEMA",
    "OracleHapticInteraction",
    "OracleZaff0Background",
    "build_zaff0_background",
]
