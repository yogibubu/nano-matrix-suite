"""A/B check of scalar localized groups versus matrix Fock blocks."""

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

from benchmarks.matrix_gfn2_tblite_scaling.oracle_linked_ct_general_validation import (
    BOHR_PER_ANGSTROM,
    CT_CUTOFF_BOHR,
    CT_RANGE_BOHR,
    EMBEDDING_RADIUS_ANGSTROM,
    FD_STEP_ANGSTROM,
    _prepare_topology,
    _validation_set,
)


ROOT = Path(__file__).resolve().parents[2]
GLYCINE_XYZ = ROOT / "tests/data/occupied_glycine12_extended.xyz"
REPORT = ROOT / "docs/reports/oracle_linked_ct_fock_group_vs_orbital_20261003.json"


def _prepare(symbols, coordinates, plan, proposals):
    return prepare_oracle_linked_fragment_reference(
        symbols,
        coordinates,
        plan=plan,
        proposals=proposals,
        embedding_radius_angstrom=EMBEDDING_RADIUS_ANGSTROM,
    )


def _ct(system, *, block: bool, gradient: bool):
    return evaluate_oracle_linked_ct(
        system,
        range_bohr=CT_RANGE_BOHR,
        ct_cutoff_bohr=CT_CUTOFF_BOHR,
        compute_gradient=gradient,
        resolve_degenerate_ct_blocks=block,
    )


def _read_xyz(path: Path):
    lines = path.read_text(encoding="utf-8").splitlines()
    count = int(lines[0])
    rows = [line.split() for line in lines[2:2 + count]]
    return tuple(row[0] for row in rows), np.asarray(
        [[float(value) for value in row[1:4]] for row in rows], dtype=float
    )


def _summarize_case(
    name, symbols, coordinates, plan, proposals, checks, *, base_system=None, base_old=None,
    base_block=None,
):
    system = _prepare(symbols, coordinates, plan, proposals) if base_system is None else base_system
    old = _ct(system, block=False, gradient=True) if base_old is None else base_old
    block = _ct(system, block=True, gradient=True) if base_block is None else base_block
    if old.gradient_hartree_per_bohr is None or block.gradient_hartree_per_bohr is None:
        raise RuntimeError(f"{name}: analytic CT gradient is missing")
    energy_difference = block.energy_hartree - old.energy_hartree
    gradient_delta = block.gradient_hartree_per_bohr - old.gradient_hartree_per_bohr
    fd_errors = {"orbital_groups": [], "localized_fock_groups": []}
    for atom, axis, step in checks:
        values = {"orbital_groups": {}, "localized_fock_groups": {}}
        for sign in (1.0, -1.0):
            displaced = coordinates.copy()
            displaced[atom, axis] += sign * step
            displaced_system = _prepare(symbols, displaced, plan, proposals)
            for label, use_block in (("orbital_groups", False), ("localized_fock_groups", True)):
                result = _ct(displaced_system, block=use_block, gradient=False)
                values[label][sign] = result.energy_hartree
        denom = 2.0 * step * BOHR_PER_ANGSTROM
        for label, use_block in (("orbital_groups", False), ("localized_fock_groups", True)):
            numerical = (values[label][1.0] - values[label][-1.0]) / denom
            analytic = float((block if use_block else old).gradient_hartree_per_bohr[atom, axis])
            fd_errors[label].append({
                "atom_zero_based": int(atom),
                "axis": "xyz"[axis],
                "step_angstrom": float(step),
                "analytic_hartree_per_bohr": analytic,
                "finite_difference_hartree_per_bohr": numerical,
                "absolute_error_hartree_per_bohr": abs(analytic - numerical),
            })
    return {
        "name": name,
        "atoms": len(symbols),
        "fragments": len(system.fragments),
        "orbital_group_channels": old.included_single_excitations,
        "localized_fock_group_channels": block.included_single_excitations,
        "orbital_group_ct_energy_hartree": old.energy_hartree,
        "localized_fock_group_ct_energy_hartree": block.energy_hartree,
        "localized_fock_minus_orbital_ct_energy_hartree": energy_difference,
        "ct_gradient_delta_max_hartree_per_bohr": float(np.max(np.abs(gradient_delta))),
        "ct_gradient_delta_rms_hartree_per_bohr": float(np.sqrt(np.mean(gradient_delta**2))),
        "finite_difference_checks": fd_errors,
    }


def main():
    cases = []
    for name, symbols, coordinates, _label, max_orbitals in _validation_set():
        plan, proposals = _prepare_topology(symbols, coordinates, max_orbitals)
        system = _prepare(symbols, coordinates, plan, proposals)
        old = _ct(system, block=False, gradient=True)
        block = _ct(system, block=True, gradient=True)
        # Probe coordinates with appreciable CT response; exact-symmetry ethane
        # uses its known worst component to retain the instability diagnostic.
        if name == "ethane_oracle_cut":
            checks = [(0, 1, FD_STEP_ANGSTROM), (2, 1, FD_STEP_ANGSTROM)]
        else:
            assert block.gradient_hartree_per_bohr is not None
            checks = []
            used = set()
            for flat in np.argsort(-np.abs(block.gradient_hartree_per_bohr.ravel())):
                atom, axis = np.unravel_index(flat, block.gradient_hartree_per_bohr.shape)
                if int(atom) in used:
                    continue
                checks.append((int(atom), int(axis), FD_STEP_ANGSTROM))
                used.add(int(atom))
                if len(checks) == 3:
                    break
        cases.append(_summarize_case(
            name, symbols, coordinates, plan, proposals, checks,
            base_system=system, base_old=old, base_block=block,
        ))
        print(json.dumps(cases[-1], separators=(",", ":")), flush=True)

    symbols, coordinates = _read_xyz(GLYCINE_XYZ)
    parent = GFN2Calculator(symbols)
    plan = perceive_orbital_regions(coordinates, parent._atomic_number_array)
    proposals = assemble_quasi_neutral_fragments(
        plan, parent._basis_template.spherical_atom, maximum_fragment_orbitals=48
    )
    base_system = _prepare(symbols, coordinates, plan, proposals)
    old = _ct(base_system, block=False, gradient=True)
    block = _ct(base_system, block=True, gradient=True)
    if len(base_system.fragments) != 7 or block.gradient_hartree_per_bohr is None:
        raise RuntimeError("glycine12 failed the expected fragment/gradient prerequisites")
    checks = []
    used = set()
    for flat in np.argsort(-np.abs(block.gradient_hartree_per_bohr.ravel())):
        atom, axis = np.unravel_index(flat, block.gradient_hartree_per_bohr.shape)
        if int(atom) in used:
            continue
        checks.append((int(atom), int(axis), 1.0e-4))
        used.add(int(atom))
        if len(checks) == 1:
            break
    cases.append(_summarize_case(
        "glycine12_embedded", symbols, coordinates, plan, proposals, checks,
        base_system=base_system, base_old=old, base_block=block,
    ))
    print(json.dumps(cases[-1], separators=(",", ":")), flush=True)

    report = {
        "status": "complete",
        "scope": "same geometries, fragment references, embedding, cutoffs, and parameter values; compares only the CT denominator treatment",
        "orbital_group_model": "localized channels with scalar mean-energy denominators",
        "localized_fock_group_model": (
            "same localized channels with matrix-valued Fock denominators inside each group"
        ),
        "not_certified": [
            "agreement of either CT model with full-molecule GFN2-xTB",
            "transferability beyond the listed geometries",
            "performance or scaling",
        ],
        "systems": cases,
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(REPORT), "cases": len(cases)}))


if __name__ == "__main__":
    main()
