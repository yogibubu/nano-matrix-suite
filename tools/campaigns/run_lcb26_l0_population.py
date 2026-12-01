#!/usr/bin/env python3
"""Populate an LCB26 cache with raw L0 CM5/Mayer observables.

The output intentionally stores raw CM5 charges.  H-bond/X-bond depuration is
an applied, reversible response model and must not overwrite this reference
population.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import threading

import numpy as np

from matrix_chem import build_topology_objects, read_xyz_atoms_coords
from matrix_chem.topology.elements import atomic_number
from matrix_oracle.electronic_population import (
    OracleElectronicPopulationWorkflow,
    PySCFOraclePopulationBackend,
)


SCHEMA = "matrix.lcb26.electronic_enrichment.v1"
PROTOCOL_SCHEMA = "matrix.architect.zaff_force_field_protocol.v1"
_PYSCF_LOCK = threading.Lock()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _identifier(path: Path, root: Path) -> str:
    relative = path.relative_to(root).with_suffix("")
    return "LCB26:" + ":".join(re.sub(r"[^A-Za-z0-9_.-]+", "_", part) for part in relative.parts)


def _output_path(path: Path, root: Path, output: Path) -> Path:
    relative = path.relative_to(root).with_suffix(".cm5_mayer.json")
    return output / relative


def _write_manifest(output: Path, records: list[dict[str, str]]) -> None:
    """Checkpoint protocol status so an interrupted batch remains auditable."""

    summary = {
        "schema": "oracle.lcb26.enrichment_manifest.v1",
        "protocol_schema": PROTOCOL_SCHEMA,
        "protocol_stage": "LCB26_ELECTRONIC_ENRICHMENT_L0",
        "geometry_source": "LCB26",
        "library": "LCB26",
        "electronic_level": "L0:PBE0/def2-TZVP",
        "raw_cm5_preserved": True,
        "hbond_depuration": "deferred_to_use_time",
        "records": records,
    }
    output.mkdir(parents=True, exist_ok=True)
    temporary = output / "manifest.json.tmp"
    temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(output / "manifest.json")


def _spin_population_payload(observables, *, multiplicity: int) -> dict[str, object]:
    """Serialize spin density only for an explicitly open-shell state."""

    if int(multiplicity) == 1:
        return {"spin_population_status": "NOT_REQUIRED_CLOSED_SHELL"}
    raw_spin = getattr(observables, "spin_populations", None)
    if raw_spin is None:
        raise RuntimeError(
            "the open-shell LCB26 population result is missing atomic spin populations"
        )
    spin = np.asarray(raw_spin, dtype=float).reshape(-1)
    if not np.all(np.isfinite(spin)):
        raise RuntimeError("the open-shell LCB26 spin populations are not finite")
    return {
        "spin_populations_e": spin.tolist(),
        "spin_population_present": True,
        "spin_population_status": "CALCULATED_OPEN_SHELL",
    }


def calculate_one(
    path: Path,
    root: Path,
    output: Path,
    workflow: OracleElectronicPopulationWorkflow,
) -> tuple[str, str]:
    geometry_hash = _sha256(path)
    target = _output_path(path, root, output)
    if target.is_file():
        try:
            existing = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing = {}
        if (
            existing.get("geometry_sha256") == geometry_hash
            and existing.get("converged")
            and existing.get("protocol_schema") == PROTOCOL_SCHEMA
            and existing.get("cm5_baseline_status") == "DEFERRED_TO_ARCHITECT_FIELD_BUILD"
            and existing.get("mayer_bond_components")
            and existing.get("synthon_hash")
        ):
            return _identifier(path, root), "SKIP"

    atoms, coordinates, comment = read_xyz_atoms_coords(path)
    # Preserve the closed-shell default while supporting neutral radicals in
    # the electronic library.  PySCF expects multiplicity = 2S+1; an odd
    # electron count cannot be represented by the singlet default.
    electron_count = sum(int(atomic_number(atom) or 0) for atom in atoms)
    multiplicity = 2 if electron_count % 2 else 1
    # PySCF's global numerical backend is not re-entrant when each backend
    # changes its BLAS thread count.  Isolate caches per worker and serialize
    # only this critical section; file parsing/serialization remains parallel.
    with _PYSCF_LOCK:
        calculation = workflow.calculate(
            _identifier(path, root),
            atoms,
            coordinates,
            charge=0,
            multiplicity=multiplicity,
            accuracy_level="L0",
            basis="def2-TZVP",
        )
    observables = calculation.observables
    numbers = tuple(int(atomic_number(atom) or 0) for atom in atoms)
    mayer_overrides = {
        (left, right): float(observables.mayer_bond_orders[left, right])
        for left in range(len(atoms))
        for right in range(left + 1, len(atoms))
    }
    _continuous, graph, _rings, synthons, _aromaticity = build_topology_objects(
        coordinates,
        numbers,
        external_charges={index: float(value) for index, value in enumerate(observables.cm5_charges)},
        bond_order_overrides=mayer_overrides,
        charge_source="intrinsic gas-phase CM5",
        bond_order_source="intrinsic gas-phase Mayer",
    )
    synthon_descriptors = [
        {
            "atom": index + 1,
            "atomic_number": int(numbers[index]),
            "cm5_charge_e": float(observables.cm5_charges[index]),
            "zeff": float(synthons.Zeff(index)),
            "zeff_normalized": float(
                (synthons.Zeff(index) - (numbers[index] - 0.5)) / 5.5
            ),
            "covalency": float(synthons.covalency(index)),
            "sigma_index": float(synthons.sigma_index(index)),
            "pi_index": float(synthons.pi_index(index)),
            "pi_pi_index": float(synthons.pi_pi_index(index)),
            "canonical_signature": [
                int(value) if not isinstance(value, bool) else value
                for value in synthons.canonical_signature(index)
            ],
        }
        for index in range(len(atoms))
    ]
    synthon_hash = hashlib.sha256(
        json.dumps(synthon_descriptors, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    bond_components = [
        {
            "atoms": [left + 1, right + 1],
            "total": float(synthons.bond_order(left, right)),
            "sigma": float(synthons.bond_order_sigma(left, right)),
            "pi": float(synthons.bond_order_pi(left, right)),
            "pi_pi": float(synthons.bond_order_pi_pi(left, right)),
        }
        for left, right in graph.bonds
    ]
    cm5 = observables.cm5_charges.astype(float)
    payload = {
        "schema": SCHEMA,
        "protocol_schema": PROTOCOL_SCHEMA,
        "protocol_stage": "LCB26_ELECTRONIC_ENRICHMENT_L0",
        "geometry_source": "LCB26",
        "identifier": _identifier(path, root),
        "source_library": "LCB26",
        "source_dataset": path.relative_to(root).parts[0],
        "source_geometry": str(path),
        "geometry_comment": comment,
        "geometry_sha256": geometry_hash,
        "geometry_level": "LCB26 rigid",
        "electronic_level": calculation.request,
        "molecular_charge": calculation.charge,
        "multiplicity": calculation.multiplicity,
        "backend": calculation.backend,
        "energy_hartree": calculation.energy_hartree,
        "converged": calculation.converged,
        "atoms": list(atoms),
        "coordinates_angstrom": coordinates.tolist(),
        "cm5_charges_e": observables.cm5_charges.tolist(),
        "hirshfeld_charges_e": observables.hirshfeld_charges.tolist(),
        "mayer_bond_orders": observables.mayer_bond_orders.tolist(),
        "charge_sum_cm5_e": float(observables.cm5_charges.sum()),
        "charge_sum_hirshfeld_e": float(observables.hirshfeld_charges.sum()),
        "r0_geometry_hash": geometry_hash,
        "synthon_hash": synthon_hash,
        "synthon_descriptors": synthon_descriptors,
        "cm5_raw_e": cm5.tolist(),
        "cm5_baseline_status": "DEFERRED_TO_ARCHITECT_FIELD_BUILD",
        "mayer_bond_components": bond_components,
        "cm5_provenance": {"kind": "RAW_ISOLATED_MONOMER_CM5", "baseline": "ARCHITECT_DERIVED_AT_FIELD_BUILD"},
        "mayer_provenance": {
            "kind": "RAW_COMPLETE_MAYER_MATRIX",
            "total_source": "QM_APOC_MAYER_MATRIX",
            "component_source": "ORACLE_SYNTHON_DECOMPOSITION_OF_MAYER_TOTAL",
            "component_semantics": "DERIVED_SIGMA_PI_PI_PI_NOT_DIRECT_QM_COMPONENTS",
        },
        "intrinsic_no_hbond": True,
        "promotion_status": "ELECTRONICALLY_ENRICHED_PROVISIONAL",
        "skipped_stages": [
            "PRIMITIVE_B_CONTRACT_UNAVAILABLE_IN_BATCH_RUNNER",
            "OVERLAP_ATTACHMENT_PROMOTION_PENDING",
            "E_G_H_ACCEPTANCE_PENDING",
        ],
        "acceptance_diagnostics": {
            "cm5_charge_residual_e": float(cm5.sum() - calculation.charge),
            "raw_cm5_finite": bool(np.isfinite(cm5).all()),
            "mayer_finite": bool(np.isfinite(observables.mayer_bond_orders).all()),
            "geometry_hash_matches_r0": True,
        },
        "response_model": "H_BOND_AND_X_BOND_DEPURATION_APPLIED_AT_USE_TIME",
    }
    payload.update(
        _spin_population_payload(observables, multiplicity=calculation.multiplicity)
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(target)
    return _identifier(path, root), "DONE"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        raise SystemExit("--workers must be positive")
    root = args.root.resolve()
    output = args.output.resolve()
    geometries = tuple(sorted(root.rglob("*.xyz")))
    if not geometries:
        raise SystemExit(f"no LCB26 XYZ geometries found under {root}")
    if args.threads < 1:
        raise SystemExit("--threads must be positive")
    cpu_count = os.cpu_count() or 1
    if args.workers * args.threads > cpu_count:
        raise SystemExit(
            f"workers*threads ({args.workers}*{args.threads}) exceeds available CPUs ({cpu_count}); "
            "reduce --workers/--threads to prevent PySCF oversubscription"
        )
    worker_local = threading.local()

    def worker_workflow() -> OracleElectronicPopulationWorkflow:
        workflow = getattr(worker_local, "workflow", None)
        if workflow is None:
            worker_id = threading.get_ident()
            workflow = OracleElectronicPopulationWorkflow(
                PySCFOraclePopulationBackend(threads=args.threads),
                cache_directory=output / ".oracle-cache" / str(worker_id),
            )
            worker_local.workflow = workflow
        return workflow
    records: list[dict[str, str]] = []

    def run_one(geometry: Path) -> dict[str, str]:
        identifier = _identifier(geometry, root)
        try:
            _, status = calculate_one(geometry, root, output, worker_workflow())
            return {"identifier": identifier, "status": status}
        except Exception as exc:  # keep the batch checkpointed per molecule
            return {"identifier": identifier, "status": "FAILED", "error": str(exc)}

    if args.workers == 1:
        completed = (run_one(geometry) for geometry in geometries)
        for record in completed:
            records.append(record)
            print(f"{record['status']} {record['identifier']}", flush=True)
            _write_manifest(output, records)
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(run_one, geometry) for geometry in geometries]
            for future in as_completed(futures):
                record = future.result()
                records.append(record)
                print(f"{record['status']} {record['identifier']}", flush=True)
                _write_manifest(output, records)
        records.sort(key=lambda record: record["identifier"])
    _write_manifest(output, records)
    return 0 if not any(record["status"] == "FAILED" for record in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
