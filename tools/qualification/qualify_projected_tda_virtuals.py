#!/usr/bin/env python3
"""Qualify MINAO-projected virtuals against the complete imported Ohno TDA.

PySCF is used only for the additional one-electron overlap matrices. Ground
states and the unchanged kernel come from the previous HF/DFT qualification.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import platform
import sys

from qualify_imported_ohno_tda import (
    ROOT, np, gto, lib, pyscf, EV, expanded, match, write_json,
    ImportedTDAReference, ImportedTDAOperator, ImportedTDASelection,
    OhnoTDAParameters, imported_ohno_tda,
)
from matrix_gfn2 import build_projected_tda_virtual_space


def expanded_projected(reference, result):
    occupied = np.flatnonzero(reference.occupations > 1)
    space = result.virtual_space
    x = space.expand_amplitudes(result.amplitudes, len(occupied))
    nmo = reference.coefficients.shape[1]
    tensor = np.zeros((len(x), nmo, nmo))
    tensor[:, occupied[:, None], space.parent_virtual_orbitals[None, :]] = x
    return tensor.reshape(len(x), -1)


def operator_checks(reference, space, params, full_operator):
    operator = ImportedTDAOperator(reference, parameters=params, virtual_space=space)
    parent_lookup = {int(a): k for k, a in enumerate(space.parent_virtual_orbitals)}
    rotation = space.rotation[[parent_lookup[int(a)] for a in full_operator.virtual]]
    rng = np.random.default_rng(19)
    block = rng.normal(size=(operator.dimension, 3))
    compressed = block.reshape(*operator.shape, 3)
    lifted = np.einsum("iak,ba->ibk", compressed, rotation).reshape(full_operator.dimension, 3)
    full_product = full_operator.apply_block(lifted).reshape(*full_operator.shape, 3)
    projected = np.einsum("ibk,ba->iak", full_product, rotation).reshape(block.shape)
    galerkin_error = float(np.max(np.abs(operator.apply_block(block) - projected)))
    r, _ = np.linalg.qr(rng.normal(size=(space.dimension, space.dimension)))
    rotated = replace(space, rotation=space.rotation @ r, fock_hartree=r.T @ space.fock_hartree @ r)
    rotated_operator = ImportedTDAOperator(reference, parameters=params, virtual_space=rotated)
    old_block = np.einsum("iak,ba->ibk", compressed, r).reshape(block.shape)
    expected = np.einsum("ibk,ba->iak", operator.apply_block(old_block).reshape(*operator.shape, 3),
                         r).reshape(block.shape)
    rotation_error = float(np.max(np.abs(rotated_operator.apply_block(block) - expected)))
    cv = operator.virtual_coefficients
    co = reference.coefficients[:, operator.occupied]
    overlap_error = float(np.max(np.abs(cv.T @ reference.overlap @ cv - np.eye(space.dimension))))
    occupied_error = float(np.max(np.abs(co.T @ reference.overlap @ cv)))
    return {"galerkin_operator_max_error_hartree": galerkin_error,
            "virtual_rotation_covariance_max_error_hartree": rotation_error,
            "virtual_orthogonality_max_error": overlap_error,
            "occupied_virtual_overlap_max_error": occupied_error,
            "virtual_fock_offdiagonal_max_ev": float(np.max(np.abs(
                space.fock_hartree - np.diag(np.diag(space.fock_hartree))))) * EV,
            "passed": bool(max(galerkin_error, rotation_error, overlap_error, occupied_error) < 1e-9)}


def evaluate(system, previous, output):
    folder = output / f"{system}_b3lyp"
    folder.mkdir(exist_ok=True)
    ref_path = previous / folder.name / "reference.npz"
    reference = ImportedTDAReference.from_npz(ref_path)
    atoms = [(int(z), xyz) for z, xyz in zip(reference.atomic_numbers, reference.coordinates_bohr)]
    mol = gto.M(atom=atoms, basis="6-31+g*", unit="Bohr", cart=True, spin=0, charge=0, verbose=0)
    seed = gto.M(atom=atoms, basis="minao", unit="Bohr", spin=0, charge=0, verbose=0)
    overlap_error = float(np.max(np.abs(mol.intor("int1e_ovlp") - reference.overlap)))
    if overlap_error > 1e-10:
        raise RuntimeError("qualification AO basis differs from imported reference")
    cross = gto.intor_cross("int1e_ovlp", mol, seed)
    metric = seed.intor("int1e_ovlp")
    occupied = np.flatnonzero(reference.occupations > 1)
    count = seed.nao_nr() - len(occupied)
    np.savez_compressed(folder / "projection_inputs.npz", cross_overlap=cross, seed_overlap=metric,
                        virtual_count=count, reference_sha256=hashlib.sha256(ref_path.read_bytes()).hexdigest())
    params = OhnoTDAParameters(.2, extent_exchange_damping=0)
    full_operator = ImportedTDAOperator(reference, parameters=params, selection=ImportedTDASelection(2000))
    full = imported_ohno_tda(reference, parameters=params, selection=ImportedTDASelection(2000), roots=24,
                             tolerance_hartree=1e-9, maximum_iterations=500, maximum_subspace=140)
    full_x = expanded(full, reference.coefficients.shape[1])
    with np.load(previous / folder.name / "full_response.npz") as baseline:
        canonical_error = float(np.max(np.abs(full.excitation_energies_hartree[:len(baseline["energies_hartree"])]
            - baseline["energies_hartree"])) * EV)
    record = {"system": system, "reference": str(ref_path), "seed_basis": "MINAO",
              "reference_sha256": hashlib.sha256(ref_path.read_bytes()).hexdigest(),
              "ao_overlap_reconstruction_max_error": overlap_error,
              "noccupied": len(occupied), "nseed": seed.nao_nr(), "valence_virtual_count": count,
              "parent_virtual_count": len(full.retained_virtual_orbitals),
              "full_roots_ev": (full.excitation_energies_hartree * EV).tolist(),
              "full_oscillator_strengths": full.oscillator_strengths.tolist(),
              "full_converged": full.converged,
              "canonical_baseline_max_error_ev": canonical_error,
              "full_max_residual_hartree": float(np.max(full.residual_norms_hartree)), "spaces": []}
    windows = (None, 10, 15, 20, 30, 50)
    if system in {"formaldehyde", "ethylene"}:
        windows += (2000,)
    canonical_by_count = {}
    for window in windows:
        space = build_projected_tda_virtual_space(reference, cross, metric, virtual_count=count,
                                                  augment_virtual_window_ev=window)
        result = imported_ohno_tda(reference, parameters=params, virtual_space=space, roots=24,
                                   tolerance_hartree=1e-9, maximum_iterations=500, maximum_subspace=140)
        x = expanded_projected(reference, result)
        # Match complete-space reference states to compressed candidates, retaining
        # explicit low-overlap/ambiguous records rather than forcing assignments.
        assignments = match(full_x, x, full.excitation_energies_hartree * EV,
                            result.excitation_energies_hartree * EV)
        for row in assignments:
            original, candidate = row["root"] - 1, row["reference_root"] - 1
            row["compressed_root"] = row.pop("reference_root")
            row["difference_compressed_minus_full_ev"] = -row.pop("difference_ev")
            row["full_oscillator_strength"] = float(full.oscillator_strengths[original])
            row["compressed_oscillator_strength"] = float(result.oscillator_strengths[candidate])
        captures = []
        for vector in full_x.reshape(len(full_x), reference.coefficients.shape[1], -1):
            original_x = vector[np.ix_(occupied, space.parent_virtual_orbitals)]
            captures.append(float(np.sum((original_x @ space.rotation)**2)))
        checks = operator_checks(reference, space, params, full_operator)
        if window is None:
            transform = np.random.default_rng(41).normal(size=(len(metric), len(metric)))
            transform, _ = np.linalg.qr(transform)
            transform *= np.linspace(.7, 1.3, len(metric))
            changed = build_projected_tda_virtual_space(reference, cross @ transform,
                transform.T @ metric @ transform, virtual_count=count)
            projector_error = float(np.max(np.abs(space.rotation @ space.rotation.T
                - changed.rotation @ changed.rotation.T)))
            checks["seed_basis_change_projector_max_error"] = projector_error
            checks["passed"] = checks["passed"] and projector_error < 1e-9
        entry = {"augmentation_window_ev": window, "nvirtual": space.dimension,
                 "nconfig": len(result.occupied_orbitals), "singular_values": space.singular_values.tolist(),
                 "converged": result.converged,
                 "max_residual_hartree": float(np.max(result.residual_norms_hartree)),
                 "roots_ev": (result.excitation_energies_hartree * EV).tolist(),
                 "oscillator_strengths": result.oscillator_strengths.tolist(),
                 "full_state_captured_weights": captures, "assignments": assignments, "checks": checks}
        if space.dimension not in canonical_by_count:
            capped = imported_ohno_tda(reference, parameters=params,
                selection=ImportedTDASelection(2000, maximum_virtuals=space.dimension), roots=24,
                tolerance_hartree=1e-9, maximum_iterations=500, maximum_subspace=140)
            capped_assignments = match(full_x, expanded(capped, reference.coefficients.shape[1]),
                full.excitation_energies_hartree * EV, capped.excitation_energies_hartree * EV)
            for row in capped_assignments:
                i, j = row["root"] - 1, row["reference_root"] - 1
                row["compressed_root"] = row.pop("reference_root")
                row["difference_compressed_minus_full_ev"] = -row.pop("difference_ev")
                row["full_oscillator_strength"] = float(full.oscillator_strengths[i])
                row["compressed_oscillator_strength"] = float(capped.oscillator_strengths[j])
            canonical_by_count[space.dimension] = {
                "converged": capped.converged,
                "max_residual_hartree": float(np.max(capped.residual_norms_hartree)),
                "assignments": capped_assignments}
        entry["canonical_same_count"] = canonical_by_count[space.dimension]
        if space.dimension == len(full.retained_virtual_orbitals):
            entry["full_space_recovery_max_error_ev"] = float(np.max(np.abs(
                result.excitation_energies_hartree - full.excitation_energies_hartree)) * EV)
        record["spaces"].append(entry)
        np.savez_compressed(folder / f"space_{'valence' if window is None else window}.npz",
                            rotation=space.rotation, virtual_fock_hartree=space.fock_hartree,
                            parent_virtual_orbitals=space.parent_virtual_orbitals,
                            amplitudes=result.amplitudes, energies_hartree=result.excitation_energies_hartree,
                            transition_dipoles_au=result.transition_dipoles_au,
                            oscillator_strengths=result.oscillator_strengths)
        print(json.dumps({"system": system, "window": window, "virtuals": space.dimension,
                          "checks": checks["passed"], "converged": result.converged}), flush=True)
        write_json(folder / "result.json", record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    lib.num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    source = (Path(__file__), ROOT / "packages/matrix-gfn2/src/matrix_gfn2/imported_tda.py",
              ROOT / "packages/matrix-gfn2/src/matrix_gfn2/tda_virtual_space.py")
    document = {"host": platform.node(), "python": sys.version, "pyscf": pyscf.__version__,
                "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source},
                "cases": [], "errors": []}
    for system in ("formaldehyde", "ethylene", "acrolein", "aminobenzonitrile"):
        try:
            document["cases"].append(evaluate(system, args.references, args.output))
        except Exception as exc:
            import traceback
            traceback.print_exc()
            document["errors"].append({"system": system, "type": type(exc).__name__, "message": str(exc)})
        write_json(args.output / "qualification.json", document)
    return int(bool(document["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
