#!/usr/bin/env python3
"""Build one portable ZAFF monomer reference from a rigid geometry."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from matrix_architect import (
    add_monomer_reference_to_library,
    promote_monomer_reference_in_library,
)
from matrix_chem import build_topology_objects, read_xyz_atoms_coords
from matrix_chem.topology.elements import atomic_number
from matrix_pyscf.population import population_observables_from_pyscf
from matrix_zaff import (
    SYNTHON_DESCRIPTOR_FIELDS,
    ZAFF_MONOMER_REFERENCE_SCHEMA,
    descriptors_from_atomic_synthons,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("geometry", type=Path)
    parser.add_argument("--identifier", required=True)
    parser.add_argument("--alias", action="append", default=[])
    parser.add_argument("--geometry-source", required=True)
    parser.add_argument("--geometry-level", required=True)
    parser.add_argument(
        "--electronic-level",
        default="PBE0/def2-TZVP",
    )
    parser.add_argument("--source-library", default="SERAPH")
    parser.add_argument("--source-dataset", default="rigid-monomer-reference")
    parser.add_argument("--charge", type=int, default=0)
    parser.add_argument("--multiplicity", type=int, default=1)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--optimize",
        action="store_true",
        help="optimize canonical PBE0/def2-TZVP L0 using the PySCF backend",
    )
    parser.add_argument(
        "--optimized-geometry",
        type=Path,
        help="write the canonical optimized XYZ geometry",
    )
    parser.add_argument("--max-optimization-steps", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--library", type=Path)
    parser.add_argument(
        "--promote-library-record",
        action="store_true",
        help="replace the matching transitional record with this definitive L0 record",
    )
    return parser


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    args = _parser().parse_args()
    geometry = args.geometry.resolve()
    atoms, coordinates, _comment = read_xyz_atoms_coords(geometry)
    numbers = tuple(int(atomic_number(atom) or 0) for atom in atoms)
    from pyscf import dft, gto, lib

    if args.threads < 1:
        raise ValueError("thread count must be positive")
    if args.optimize and args.optimized_geometry is None:
        raise ValueError("--optimize requires --optimized-geometry")
    lib.num_threads(args.threads)
    molecule = gto.M(
        atom=[
            (atom, tuple(float(value) for value in xyz))
            for atom, xyz in zip(atoms, coordinates, strict=True)
        ],
        basis="def2-tzvp",
        unit="Angstrom",
        charge=args.charge,
        spin=args.multiplicity - 1,
        verbose=0,
    )
    def _mean_field(mol):
        result = dft.RKS(mol) if args.multiplicity == 1 else dft.UKS(mol)
        result.xc = "pbe0"
        result.grids.level = 4
        result.conv_tol = 1.0e-10
        return result

    if args.optimize:
        if args.max_optimization_steps < 1:
            raise ValueError("maximum optimization steps must be positive")
        from pyscf.geomopt.geometric_solver import optimize

        molecule = optimize(
            _mean_field(molecule),
            maxsteps=args.max_optimization_steps,
        )
        coordinates = molecule.atom_coords(unit="Angstrom")
        atoms = tuple(molecule.atom_symbol(index) for index in range(molecule.natm))
        if args.optimized_geometry is not None:
            optimized_geometry = args.optimized_geometry.resolve()
            optimized_geometry.parent.mkdir(parents=True, exist_ok=True)
            lines = [
                str(len(atoms)),
                "PBE0/def2-TZVP optimized with PySCF; canonical ZAFF L0 rigid monomer",
                *[
                    f"{atom:<2s} {xyz[0]: .10f} {xyz[1]: .10f} {xyz[2]: .10f}"
                    for atom, xyz in zip(atoms, coordinates, strict=True)
                ],
            ]
            optimized_geometry.write_text("\n".join(lines) + "\n", encoding="utf-8")
            geometry = optimized_geometry

    mean_field = _mean_field(molecule)
    energy = float(mean_field.kernel())
    if not mean_field.converged:
        raise RuntimeError("PBE0/def2-TZVP monomer calculation did not converge")
    observables = population_observables_from_pyscf(
        molecule,
        mean_field.make_rdm1(),
        grid_level=4,
    )
    population_backend = "PySCF/APOC canonical PBE0/def2-TZVP state"
    mayer_overrides = {
        (left, right): float(observables.mayer_bond_orders[left, right])
        for left in range(len(atoms))
        for right in range(left + 1, len(atoms))
    }
    _continuous, _graph, _rings, synthons, _aromaticity = build_topology_objects(
        coordinates,
        numbers,
        bond_order_overrides=mayer_overrides,
        external_charges={
            atom: float(value)
            for atom, value in enumerate(observables.cm5_charges)
        },
        charge_source="intrinsic gas-phase CM5",
        bond_order_source="intrinsic gas-phase Mayer",
    )
    descriptors = descriptors_from_atomic_synthons(
        synthons,
        intrinsic_cm5_charges_e=observables.cm5_charges,
    )
    record = {
        "schema": ZAFF_MONOMER_REFERENCE_SCHEMA,
        "reference_status": "DEFINITIVE",
        "id": args.identifier,
        "aliases": sorted(set(args.alias)),
        "atoms": list(atoms),
        "coordinates_angstrom": coordinates.tolist(),
        "charge": args.charge,
        "multiplicity": args.multiplicity,
        "geometry": {
            "source": args.geometry_source,
            "level": (
                "PBE0/def2-TZVP optimized"
                if args.optimize
                else args.geometry_level
            ),
            "sha256": _sha256(geometry),
        },
        "electronic_observables": {
            "level": args.electronic_level,
            "environment": "isolated rigid monomer",
            "energy_hartree": energy,
            "charge_model": "CM5",
            "bond_order_model": "Mayer",
            "backend": population_backend,
            "hirshfeld_charges_e": observables.hirshfeld_charges.tolist(),
        },
        "intrinsic_cm5_charges_e": observables.cm5_charges.tolist(),
        "mayer_bond_orders": [
            [left + 1, right + 1, float(observables.mayer_bond_orders[left, right])]
            for left in range(len(atoms))
            for right in range(left + 1, len(atoms))
        ],
        "atomic_synthons": [
            {
                "atom": index + 1,
                "atomic_number": descriptor.atomic_number,
                "descriptor": {
                    field: value
                    for field, value in zip(
                        SYNTHON_DESCRIPTOR_FIELDS,
                        descriptor.values,
                        strict=True,
                    )
                },
                "canonical_signature": [
                    int(value) for value in synthons.canonical_signature(index)
                ],
            }
            for index, descriptor in enumerate(descriptors)
        ],
        "provenance": {
            "source_library": args.source_library,
            "source_dataset": args.source_dataset,
            "intramolecular_only": True,
            "noncovalent_contacts_modify_intrinsic_state": False,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    if args.library is not None:
        if args.promote_library_record:
            promote_monomer_reference_in_library(args.library, record)
        else:
            add_monomer_reference_to_library(args.library, record)
    print(args.output)


if __name__ == "__main__":
    main()
