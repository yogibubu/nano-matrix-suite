"""Diagnostic true two-electron integrals for frozen local GFN2 bond pairs.

This is an experiment, not a production correction. PySCF/libcint evaluates
the same contracted Cartesian Gaussian basis used by MATRIX, as certified by
the AO overlap matrix before any ERI is accepted.
"""

from __future__ import annotations

import json
import copy
from pathlib import Path

import numpy as np
from pyscf import gto
from scipy.linalg import eigh

from matrix_gfn2 import GFN2Calculator
from matrix_gfn2.calculator import ANGSTROM_TO_BOHR
from matrix_gfn2.hybrid_basis import build_hybrid_atomic_basis
from matrix_oracle import perceive_orbital_regions


ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "docs/reports/localized_gfn2_lcb26_bond_fit_data_20261003.json"
VALIDATION = ROOT / "docs/reports/localized_gfn2_lcb26_optimized_validation_atomic_morse_20261003.json"
OUTPUT = ROOT / "docs/reports/localized_gfn2_lcb26_true_bond_eri_audit_20261003.json"
STEP_BOHR = 0.01


def _pyscf_molecule(symbols, positions_bohr, basis, atoms=None):
    if atoms is None:
        atoms = tuple(range(len(symbols)))
    shells = {}
    ao_indices = []
    for atom in atoms:
        symbol = symbols[atom]
        rows = []
        seen = set()
        for index, orbital in enumerate(basis.cartesian_orbitals):
            if orbital.atom_index != atom or orbital.shell in seen:
                continue
            seen.add(orbital.shell)
            ao_indices.extend(
                local for local, item in enumerate(basis.cartesian_orbitals)
                if item.atom_index == atom and item.shell == orbital.shell
            )
            rows.append([
                sum(orbital.angular),
                *[[primitive.exponent, primitive.coefficient]
                  for primitive in orbital.primitives],
            ])
        shells[f"{symbol}{atom}"] = rows
    molecule = gto.M(
        atom=[(f"{symbols[atom]}{atom}", positions_bohr[atom]) for atom in atoms],
        basis=shells,
        unit="Bohr",
        cart=True,
        spin=sum(gto.charge(symbols[atom]) for atom in atoms) % 2,
        verbose=0,
    )
    if molecule.nao_nr() != len(ao_indices):
        raise RuntimeError("PySCF local AO count mismatch")
    return molecule, np.asarray(ao_indices, dtype=int)


def _integral(molecule, pair):
    # Coulomb self-energy of the bonding->antibonding transition density.
    pair_metric = pair.T @ molecule.intor("int1e_ovlp_cart") @ pair
    eigenvalues, eigenvectors = eigh(pair_metric)
    if min(eigenvalues) <= 0:
        raise RuntimeError("nonpositive displaced bond-pair metric")
    metric_inverse_sqrt = (eigenvectors / np.sqrt(eigenvalues)) @ eigenvectors.T
    bonding, antibonding = (pair @ metric_inverse_sqrt).T
    eri = molecule.intor("int2e_cart")
    transition = np.outer(bonding, antibonding)
    return float(np.einsum("pqrs,pq,rs->", eri, transition, transition, optimize=True))


def _audit_case(case, *, calculator_kwargs=None):
    symbols = case["symbols"]
    positions = np.asarray(case["coordinates_angstrom"], dtype=float)
    calculator = GFN2Calculator(
        symbols, charge=case["charge"], multiplicity=case["multiplicity"],
        temperature_kelvin=0.0, density_solver="diagonalization",
        **({} if calculator_kwargs is None else calculator_kwargs),
    )
    result = calculator.evaluate(positions, retain_orbitals=True,
                                 compute_bond_orders=False, collect_telemetry=False)
    if not result.converged or result.orbital_state is None:
        raise RuntimeError(f"GFN2 did not converge: {case['id']}")
    basis, overlap, _, _, _, partition = calculator._model(
        positions * ANGSTROM_TO_BOHR, relocate_basis=True
    )[:6]
    molecule, all_indices = _pyscf_molecule(symbols, positions * ANGSTROM_TO_BOHR, basis)
    if not np.array_equal(all_indices, np.arange(len(basis.cartesian_orbitals))):
        raise RuntimeError("PySCF AO ordering differs from MATRIX")
    transform = basis.cartesian_to_spherical
    overlap_error = float(np.max(np.abs(
        transform.T @ molecule.intor("int1e_ovlp_cart") @ transform - overlap
    )))
    if overlap_error > 1e-10:
        raise RuntimeError(f"Gaussian AO basis mismatch: {case['id']}: {overlap_error}")
    plan = perceive_orbital_regions(positions, calculator._atomic_number_array)
    hybrid = build_hybrid_atomic_basis(
        positions, np.asarray(basis.spherical_atom), basis.spherical_shell,
        partition.orbital_shell, partition.reference_population,
        overlap, tuple(plan.bonds),
    )
    fock = hybrid.transform_operator(result.orbital_state.fock)
    metric = hybrid.transform_operator(result.orbital_state.overlap)
    hybrid_to_ao = hybrid._sparse_transformation()
    rows = []
    for item in case["bonds"]:
        left, right = item["atoms_zero_based"]
        left_column = int(hybrid.atom_orbitals[left][hybrid.bond_columns_by_atom[left][right]])
        right_column = int(hybrid.atom_orbitals[right][hybrid.bond_columns_by_atom[right][left]])
        indices = [left_column, right_column]
        energies, vectors = eigh(fock[np.ix_(indices, indices)],
                                 metric[np.ix_(indices, indices)])
        pair = hybrid_to_ao[:, indices].toarray() @ vectors
        pair = transform @ pair
        pair_atoms = (left, right)
        bond_molecule, bond_ao = _pyscf_molecule(
            symbols, positions * ANGSTROM_TO_BOHR, basis, atoms=pair_atoms
        )
        k0 = _integral(bond_molecule, pair[bond_ao])
        axis = positions[right] - positions[left]
        axis /= np.linalg.norm(axis)
        values = []
        for sign in (-1, 1):
            shifted = positions * ANGSTROM_TO_BOHR
            shifted[right] += sign * STEP_BOHR * axis
            moved, moved_ao = _pyscf_molecule(
                symbols, shifted, basis, atoms=pair_atoms
            )
            if not np.array_equal(moved_ao, bond_ao):
                raise RuntimeError("displaced bond AO ordering changed")
            values.append(_integral(moved, pair[bond_ao]))
        derivative = (values[1] - values[0]) / (2 * STEP_BOHR)
        curvature = (values[1] - 2 * k0 + values[0]) / STEP_BOHR**2
        rows.append({
            "atoms_zero_based": [left, right],
            "elements": [symbols[left], symbols[right]],
            "distance_bohr": item["distance_bohr"],
            "pauling_order": item["pauling_order"],
            "local_gap_hartree": float(energies[1] - energies[0]),
            "eri_ia_ia_hartree": k0,
            "frozen_eri_radial_derivative_hartree_per_bohr": derivative,
            "frozen_eri_radial_curvature_hartree_per_bohr2": curvature,
            "negative_mp2_like_energy_hartree": -k0**2 / (energies[1] - energies[0]),
        })
    return {"id": case["id"], "split": case["split"],
            "basis_overlap_max_error": overlap_error, "bonds": rows}


def main():
    source = json.loads(INPUT.read_text())
    validation = json.loads(VALIDATION.read_text())
    optimized_by_id = {case["id"]: case for case in validation["cases"]}
    selected = list(source["cases"])
    selected.insert(0, {
        "id": "synthetic:H2:0.74angstrom", "split": "diagnostic",
        "symbols": ["H", "H"], "charge": 0, "multiplicity": 1,
        "coordinates_angstrom": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]],
        "bonds": [{"atoms_zero_based": [0, 1],
                   "distance_bohr": 0.74 * ANGSTROM_TO_BOHR,
                   "pauling_order": 1.0}],
    })
    cases = []
    for case in selected:
        audited = _audit_case(case)
        if case["id"] in {"synthetic:H2:0.74angstrom", "LCB26:harmonic:water"}:
            left, right = case["bonds"][0]["atoms_zero_based"]
            positions = np.asarray(case["coordinates_angstrom"], dtype=float)
            direction = positions[right] - positions[left]
            direction /= np.linalg.norm(direction)
            displaced = []
            for sign in (-1, 1):
                copy_case = copy.deepcopy(case)
                moved = positions.copy()
                moved[right] += sign * (STEP_BOHR / 2) / ANGSTROM_TO_BOHR * direction
                copy_case["coordinates_angstrom"] = moved.tolist()
                displaced.append(_audit_case(copy_case)["bonds"][0])
            audited["relaxed_wavefunction_radial_derivative_first_bond"] = {
                "step_bohr": STEP_BOHR / 2,
                "negative_mp2_like_energy_hartree_per_bohr": (
                    displaced[1]["negative_mp2_like_energy_hartree"]
                    - displaced[0]["negative_mp2_like_energy_hartree"]
                ) / STEP_BOHR,
                "local_gap_hartree_per_bohr": (
                    displaced[1]["local_gap_hartree"]
                    - displaced[0]["local_gap_hartree"]
                ) / STEP_BOHR,
            }
        if case["id"] in optimized_by_id:
            optimized = np.asarray(
                optimized_by_id[case["id"]]["baseline"]["optimized_coordinates_angstrom"],
                dtype=float,
            )
            reference = np.asarray(case["coordinates_angstrom"], dtype=float)
            for bond in audited["bonds"]:
                left, right = bond["atoms_zero_based"]
                bond["baseline_minus_reference_bond_length_angstrom"] = float(
                    np.linalg.norm(optimized[left] - optimized[right])
                    - np.linalg.norm(reference[left] - reference[right])
                )
        cases.append(audited)
        print(f"completed {case['id']}", flush=True)
    result = {
        "schema": "matrix.localized_gfn2_true_bond_eri_audit.v1",
        "source": str(INPUT.relative_to(ROOT)),
        "integral": "(bonding antibonding|bonding antibonding) in the exact contracted GFN2 Gaussian basis",
        "radial_derivative": "central finite difference with frozen local coefficients and basis exponents, orthonormalized in the displaced AO metric; move second atom along bond by +/-0.01 bohr",
        "scope": "diagnostic only; no fit or analytic geometry derivative; two first-bond radial differences recompute GFN2 orbital response",
        "validation_geometry_source": str(VALIDATION.relative_to(ROOT)),
        "cases": cases,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Wrote {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
