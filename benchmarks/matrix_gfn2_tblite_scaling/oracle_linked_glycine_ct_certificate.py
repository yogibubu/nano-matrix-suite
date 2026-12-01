"""Finite-difference certificate for ORACLE-linked embedded glycine12 CT.

Run from the repository root with the package source directories on
``PYTHONPATH``. The three CT evaluations are intentionally a slow integration
audit rather than part of the fast unit-test suite.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from matrix_fragment_ndo.oracle_linked import (
    evaluate_oracle_linked_ct,
    prepare_oracle_linked_fragment_reference,
)
from matrix_gfn2 import GFN2Calculator
from matrix_oracle import assemble_quasi_neutral_fragments, perceive_orbital_regions


ROOT = Path(__file__).resolve().parents[2]
GEOMETRY = ROOT / "tests/data/occupied_glycine12_extended.xyz"
REPORT = ROOT / "docs/reports/oracle_linked_glycine12_ct_certificate_20261002.json"
BOHR_PER_ANGSTROM = 1.8897261246257702


def _read_xyz(path: Path) -> tuple[tuple[str, ...], np.ndarray]:
    lines = path.read_text(encoding="utf-8").splitlines()
    count = int(lines[0])
    rows = [line.split() for line in lines[2:2 + count]]
    return tuple(row[0] for row in rows), np.asarray(
        [[float(value) for value in row[1:4]] for row in rows], dtype=float
    )


def _evaluate(symbols, coordinates, plan, proposals, *, compute_gradient=True):
    system = prepare_oracle_linked_fragment_reference(
        symbols,
        coordinates,
        plan=plan,
        proposals=proposals,
        embedding_radius_angstrom=12.0,
    )
    ct = evaluate_oracle_linked_ct(
        system, range_bohr=12.0, ct_cutoff_bohr=30.0,
        compute_gradient=compute_gradient,
    )
    return system, ct


def main() -> None:
    symbols, coordinates = _read_xyz(GEOMETRY)
    parent = GFN2Calculator(symbols)
    plan = perceive_orbital_regions(coordinates, parent._atomic_number_array)
    proposals = assemble_quasi_neutral_fragments(
        plan,
        parent._basis_template.spherical_atom,
        maximum_fragment_orbitals=48,
    )
    system, ct = _evaluate(symbols, coordinates, plan, proposals)
    states = system.reference.fragment_orbital_states
    occupations_integer = all(
        np.allclose(state.alpha_occupations, np.rint(state.alpha_occupations), atol=1e-10)
        and np.allclose(state.beta_occupations, np.rint(state.beta_occupations), atol=1e-10)
        for state in states
    )
    if len(system.fragments) != 7 or not occupations_integer:
        raise RuntimeError("glycine12 fragments did not retain the expected integer-occupation state")

    assert ct.gradient_hartree_per_bohr is not None
    reference_gradient = system.reference_gradient_hartree_per_bohr()
    # Check four distinct atoms ranked by the analytic CT-gradient magnitude,
    # and repeat the strongest two at a second step to expose step sensitivity.
    ranked_atoms = np.argsort(-np.max(np.abs(ct.gradient_hartree_per_bohr), axis=1))
    selected: list[tuple[int, int]] = []
    used_atoms: set[int] = set()
    for flat in np.argsort(-np.abs(ct.gradient_hartree_per_bohr.ravel())):
        atom, axis = np.unravel_index(flat, ct.gradient_hartree_per_bohr.shape)
        if int(atom) not in used_atoms:
            selected.append((int(atom), int(axis)))
            used_atoms.add(int(atom))
        if len(selected) == 4:
            break
    del ranked_atoms
    finite_difference_checks = []
    for check_index, (atom, axis) in enumerate(selected):
        steps = (1.0e-4, 5.0e-5) if check_index < 2 else (1.0e-4,)
        for step_angstrom in steps:
            energies = []
            reference_energies = []
            for sign in (1.0, -1.0):
                geometry = coordinates.copy()
                geometry[atom, axis] += sign * step_angstrom
                displaced_system, displaced_ct = _evaluate(
                    symbols, geometry, plan, proposals, compute_gradient=False
                )
                energies.append(displaced_ct.energy_hartree)
                reference_energies.append(displaced_system.reference.energy_hartree)
            denominator = 2.0 * step_angstrom * BOHR_PER_ANGSTROM
            ct_fd = (energies[0] - energies[1]) / denominator
            reference_fd = (reference_energies[0] - reference_energies[1]) / denominator
            ct_analytic = float(ct.gradient_hartree_per_bohr[atom, axis])
            reference_analytic = float(reference_gradient[atom, axis])
            finite_difference_checks.append({
                "atom_zero_based": atom,
                "axis": "xyz"[axis],
                "step_angstrom": step_angstrom,
                "ct_gradient_analytic_hartree_per_bohr": ct_analytic,
                "ct_gradient_finite_difference_hartree_per_bohr": ct_fd,
                "ct_gradient_absolute_error_hartree_per_bohr": abs(ct_analytic - ct_fd),
                "reference_gradient_analytic_hartree_per_bohr": reference_analytic,
                "reference_gradient_finite_difference_hartree_per_bohr": reference_fd,
                "reference_gradient_absolute_error_hartree_per_bohr": abs(reference_analytic - reference_fd),
            })
            print(json.dumps(finite_difference_checks[-1]), flush=True)
    worst_ct_error = max(item["ct_gradient_absolute_error_hartree_per_bohr"] for item in finite_difference_checks)
    worst_reference_error = max(item["reference_gradient_absolute_error_hartree_per_bohr"] for item in finite_difference_checks)
    report = {
        "system": "occupied_glycine12_extended.xyz",
        "atom_count": len(symbols),
        "fragment_count": len(system.fragments),
        "integer_occupations": occupations_integer,
        "embedding_sites_total": sum(len(frame.embedding_atoms) for frame in system.frames),
        "ct_parameters": {"range_bohr": 12.0, "pair_cutoff_bohr": 30.0},
        "ct_energy_hartree": ct.energy_hartree,
        "ct_single_excitations": ct.included_single_excitations,
        "finite_difference_checks": finite_difference_checks,
        "ct_gradient_absolute_error_hartree_per_bohr": worst_ct_error,
        "reference_gradient_absolute_error_hartree_per_bohr": worst_reference_error,
        "ct_gradient_tolerance_hartree_per_bohr": 5.0e-5,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if worst_ct_error > report["ct_gradient_tolerance_hartree_per_bohr"]:
        raise AssertionError("analytic embedded CT gradient failed the glycine12 finite-difference tolerance")
    if report["reference_gradient_absolute_error_hartree_per_bohr"] > 2.0e-5:
        raise AssertionError("embedded fragment reference gradient failed the glycine12 finite-difference tolerance")


if __name__ == "__main__":
    main()
