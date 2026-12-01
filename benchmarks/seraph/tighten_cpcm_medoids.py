"""Rebuild a tight CPCM cavity and rerank pooled CYPHER medoids.

The GA keeps one broad, frozen exploration cavity.  This utility is the
second pass: it clusters the archived Pareto records, builds a cavity around
each full supermolecule, and evaluates CPCM plus the repulsive wall there.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from matrix_chem.geometry_io import read_xyz_atoms_coords
from matrix_cypher import reduce_optimized_structure_records
from matrix_zaff import ellipsoidal_repulsive_site_boundary
from matrix_zaff.cpcm import CPCMConfinement, CPCMReactionField

from solvator_comparison.run_sentinel_ga import (
    BOHR_PER_ANGSTROM,
    _adaptive_cavity_geometry,
    _cm5_monomer_charges,
)
import solvator_comparison.run_sentinel_ga as _sentinel


def ellipsoid_area_knud_thomsen(axes: np.ndarray) -> float:
    """Analytic ellipsoid-area approximation (axes in angstrom)."""
    a, b, c = np.asarray(axes, dtype=float)
    p = 1.6075
    return float(4.0 * np.pi * ((a**p * b**p + a**p * c**p + b**p * c**p) / 3.0) ** (1.0 / p))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", type=Path, required=True)
    ap.add_argument("--solute-xyz", type=Path, required=True)
    ap.add_argument("--solute-name", required=True, help="ZAFF/CM5 library name")
    ap.add_argument("--solvent-xyz", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--dielectric", type=float, default=80.2)
    ap.add_argument("--surface-tension-kcal-mol-a2", type=float, default=0.0)
    ap.add_argument("--rmsd", type=float, default=0.60)
    args = ap.parse_args()
    campaign = args.campaign.resolve()
    solute_elements, solute_coords, _ = read_xyz_atoms_coords(args.solute_xyz)
    solvent_elements, solvent_coords, _ = read_xyz_atoms_coords(args.solvent_xyz)
    records = []
    for path in campaign.rglob("*composition_records.json"):
        payload = json.loads(path.read_text())
        for comp in payload.get("records", []):
            records.extend(comp.get("retained_candidate_records", []))
    # Resolve candidate paths relative to the MATRIX checkout.
    repo = Path(__file__).resolve().parents[2]
    for record in records:
        candidate = Path(str(record.get("xyz", "")))
        record["xyz_path"] = str(candidate if candidate.is_absolute() else (repo / candidate).resolve())
    molecules = [{"xyz_path": str(args.solute_xyz.resolve()), "count": 1},
                 {"xyz_path": str(args.solvent_xyz.resolve()), "count": int(records[0].get("water_count", 4))}]
    reduced = reduce_optimized_structure_records(
        records, molecules, rmsd_threshold_angstrom=args.rmsd,
        retention_policy="thermodynamic",
    )
    # The production GA used a broad exploration envelope.  The family pass
    # deliberately uses one solvent-radius layer around the final
    # supermolecule, while retaining the same principal-axis convention.
    _sentinel.CAVITY_SHELL_COUNT = 1
    water_charges = _cm5_monomer_charges("water")
    solute_charges = _cm5_monomer_charges(args.solute_name)
    output = []
    for index, record in enumerate(reduced.records, 1):
        elements, coords, _ = read_xyz_atoms_coords(Path(record["xyz_path"]))
        center, axes, rotation, padding = _adaptive_cavity_geometry(
            np.asarray(coords), tuple(elements), type("Solvent", (), {"elements": tuple(solvent_elements)})()
        )
        field = CPCMReactionField.compile(CPCMConfinement(
            center_bohr=center * BOHR_PER_ANGSTROM,
            semiaxes_bohr=axes * BOHR_PER_ANGSTROM,
            rotation=rotation, dielectric=args.dielectric, maximum_degree=6,
        ))
        charges = np.concatenate((solute_charges, np.tile(water_charges, int(record.get("water_count", 4)))))
        xyz_bohr = np.asarray(coords) * BOHR_PER_ANGSTROM
        wall = ellipsoidal_repulsive_site_boundary(
            center * BOHR_PER_ANGSTROM, axes * BOHR_PER_ANGSTROM, rotation, tuple(elements)
        )
        cpcm = float(field.reaction_energy(xyz_bohr, charges))
        wall_energy = float(wall.evaluate(xyz_bohr, tuple(elements)).energy_hartree)
        area = ellipsoid_area_knud_thomsen(axes)
        cavitation = float(args.surface_tension_kcal_mol_a2) * area
        result = dict(record)
        result.update({
            "tight_cavity_semiaxes_angstrom": [float(x) for x in axes],
            "tight_cavity_center_angstrom": [float(x) for x in center],
            "tight_cavity_padding_angstrom": float(padding),
            "tight_cpcm_reaction_energy_hartree": cpcm,
            "tight_wall_energy_hartree": wall_energy,
            "tight_ellipsoid_area_angstrom2": area,
            "tight_cavitation_energy_kcal_mol": cavitation,
            "tight_total_energy_hartree": float(record.get("electronic_energy_hartree", 0.0)) + cpcm + wall_energy + cavitation / 627.5094740631,
            "tight_cavity_family_index": index,
        })
        output.append(result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"schema": "seraph.tight-cpcm-medoids.v1", "records": output}, indent=2) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
