"""Certify analytic first derivatives of geometry-current local ERI and gap.

This experimental H/C/N/O reference combines GFN2 CPSCF Fock response,
analytic directed-hybrid Gram-Schmidt response, generalized two-state orbital
response, and PySCF Gaussian ERI center derivatives. It does not enter the
production calculator.
"""

from __future__ import annotations

import copy
import json

import numpy as np
from scipy.linalg import eigh

from matrix_gfn2 import GFN2Calculator
from matrix_gfn2.calculator import ANGSTROM_TO_BOHR
from matrix_gfn2.hybrid_basis import build_hybrid_atomic_basis
from matrix_oracle import perceive_orbital_regions

from audit_targets import ROOT
from audit_true_bond_eri import _audit_case, _pyscf_molecule


DATA = ROOT / "docs/reports/localized_gfn2_lcb26_bond_fit_data_20261003.json"
REPORT = ROOT / "docs/reports/localized_gfn2_lcb26_true_eri_orbital_response_20261003.json"
CASES = {
    "LCB26:harmonic:water": (0, 1),
    "LCB26:harmonic:ethene": (0, 1),
    "LCB26:harmonic:formaldehyde": (0, 1),
    "LCB26:harmonic:phenol": (11, 12),
}
STEP_BOHR = 1e-4
DIAGNOSTIC_SCF = {
    "scf_energy_tolerance_hartree": 1e-10,
    "scf_wavefunction_tolerance_electron": 1e-9,
    "scf_mixer_tolerance": 1e-9,
}


def _hybrid_directional_derivative(
    coordinates_bohr, direction_bohr, basis, hybrid, bonds,
):
    """JVP of the directed sp Gram-Schmidt transform at fixed connectivity."""
    n = hybrid.size
    derivative = np.zeros((n, n))
    adjacency = [set() for _ in coordinates_bohr]
    for left, right in bonds:
        adjacency[left].add(right)
        adjacency[right].add(left)
    for atom, indices in enumerate(hybrid.atom_orbitals):
        size = len(indices)
        local_shells = [basis.spherical_shell[index] for index in indices]
        s = [i for i, label in enumerate(local_shells) if label.endswith("s")]
        p = [i for i, label in enumerate(local_shells) if label.endswith("p")]
        d = [i for i, label in enumerate(local_shells) if label.endswith("d")]
        if d:
            raise NotImplementedError("this H/C/N/O certificate excludes d hybrids")
        s = s[-1] if s else None
        p = p[-3:] if len(p) >= 3 else []
        candidates = []
        if s is not None and p:
            for neighbor in sorted(adjacency[atom]):
                displacement = coordinates_bohr[neighbor] - coordinates_bohr[atom]
                radius = np.linalg.norm(displacement)
                unit = displacement / radius
                velocity = direction_bohr[neighbor] - direction_bohr[atom]
                unit_derivative = (velocity - unit * (unit @ velocity)) / radius
                candidate = np.zeros(size)
                candidate_derivative = np.zeros(size)
                candidate[s] = 1.0
                candidate[p] = np.sqrt(3.0) * unit
                candidate_derivative[p] = np.sqrt(3.0) * unit_derivative
                candidates.append((candidate, candidate_derivative))
        elif s is not None and size == 1 and len(adjacency[atom]) == 1:
            candidates.append((np.ones(1), np.zeros(1)))
        candidates.extend((np.eye(size)[:, index], np.zeros(size))
                          for index in range(size))
        columns = []
        column_derivatives = []
        for candidate, candidate_derivative in candidates:
            vector = candidate.copy()
            vector_derivative = candidate_derivative.copy()
            for column, column_derivative in zip(
                columns, column_derivatives, strict=True,
            ):
                projection = column @ vector
                projection_derivative = (
                    column_derivative @ vector + column @ vector_derivative
                )
                vector_derivative -= (column_derivative * projection
                                      + column * projection_derivative)
                vector -= column * projection
            norm = np.linalg.norm(vector)
            if norm <= 1e-10:
                continue
            column = vector / norm
            column_derivative = (
                vector_derivative - column * (column @ vector_derivative)
            ) / norm
            columns.append(column)
            column_derivatives.append(column_derivative)
            if len(columns) == size:
                break
        block = np.column_stack(columns)
        reconstruction_error = np.max(np.abs(block - hybrid.blocks[atom]))
        if reconstruction_error > 1e-9:
            raise RuntimeError(
                "analytic hybrid reconstruction differs from production: "
                f"atom={atom}, max_error={reconstruction_error:.3e}"
            )
        derivative[np.ix_(indices, indices)] = np.column_stack(column_derivatives)
    return derivative


def _orbital_derivatives(fock, metric, fock_derivative, metric_derivative):
    values, vectors = eigh(fock, metric)
    derivatives = np.zeros_like(vectors)
    energy_derivatives = np.zeros(2)
    for index in range(2):
        orbital = vectors[:, index]
        energy_derivatives[index] = (
            orbital @ (fock_derivative - values[index] * metric_derivative) @ orbital
        )
        derivatives[:, index] = (
            -0.5 * orbital * (orbital @ metric_derivative @ orbital)
        )
        other = 1 - index
        derivatives[:, index] += vectors[:, other] * (
            vectors[:, other] @ (
                fock_derivative - values[index] * metric_derivative
            ) @ orbital
        ) / (values[index] - values[other])
    return values, vectors, energy_derivatives, derivatives


def _prepare_analytic(raw):
    symbols = raw["symbols"]
    coordinates = np.asarray(raw["coordinates_angstrom"], dtype=float)
    coordinates_bohr = coordinates * ANGSTROM_TO_BOHR
    calculator = GFN2Calculator(
        symbols, charge=raw["charge"], multiplicity=raw["multiplicity"],
        temperature_kelvin=0.0, density_solver="diagonalization",
        **DIAGNOSTIC_SCF,
    )
    result = calculator.evaluate(
        coordinates, retain_orbitals=True,
        compute_bond_orders=False, collect_telemetry=False,
    )
    if not result.converged or result.orbital_state is None:
        raise RuntimeError(f"GFN2 did not converge: {raw['id']}")
    state = result.orbital_state
    basis, overlap, _, _, _, partition = calculator._model(
        coordinates_bohr, relocate_basis=True
    )[:6]
    plan = perceive_orbital_regions(coordinates, calculator._atomic_number_array)
    hybrid = build_hybrid_atomic_basis(
        coordinates, np.asarray(basis.spherical_atom), basis.spherical_shell,
        partition.orbital_shell, partition.reference_population,
        overlap, tuple(plan.bonds),
    )
    transform = hybrid._sparse_transformation().toarray()
    coupled = calculator.ground_state_coupled_response(state)
    derivatives = calculator.ground_state_derivative_matrices(state)
    return {
        "coordinates_bohr": coordinates_bohr, "basis": basis,
        "hybrid": hybrid, "bonds": tuple(plan.bonds),
        "transform": transform, "state": state, "coupled": coupled,
        "derivatives": derivatives, "result": result,
        "bond_integrals": {}, "direction_cache": {},
        "fock_hybrid": transform.T @ state.fock @ transform,
        "metric_hybrid": transform.T @ state.overlap @ transform,
    }


def _analytic_case(raw, bond_atoms, direction=None, *, prepared=None):
    context = _prepare_analytic(raw) if prepared is None else prepared
    symbols = raw["symbols"]
    coordinates_bohr = context["coordinates_bohr"]
    left, right = bond_atoms
    axis = coordinates_bohr[right] - coordinates_bohr[left]
    axis /= np.linalg.norm(axis)
    if direction is None:
        direction = np.zeros_like(coordinates_bohr)
        direction[right] = axis
    else:
        direction = np.asarray(direction, dtype=float)
        if direction.shape != coordinates_bohr.shape:
            raise ValueError("direction must have one Cartesian vector per atom")
    basis = context["basis"]
    hybrid = context["hybrid"]
    transform = context["transform"]
    state = context["state"]
    coupled = context["coupled"]
    derivatives = context["derivatives"]
    direction_key = direction.tobytes()
    if direction_key not in context["direction_cache"]:
        transform_derivative = _hybrid_directional_derivative(
            coordinates_bohr, direction, basis, hybrid, context["bonds"]
        )
        fock_derivative = np.einsum(
            "ac,acpq->pq", direction, coupled.fock_derivative
        )
        metric_derivative = np.einsum(
            "ac,acpq->pq", direction, derivatives.overlap_per_bohr
        )
        fock_hybrid_derivative = (
            transform_derivative.T @ state.fock @ transform
            + transform.T @ fock_derivative @ transform
            + transform.T @ state.fock @ transform_derivative
        )
        metric_hybrid_derivative = (
            transform_derivative.T @ state.overlap @ transform
            + transform.T @ metric_derivative @ transform
            + transform.T @ state.overlap @ transform_derivative
        )
        context["direction_cache"][direction_key] = (
            transform_derivative, fock_hybrid_derivative,
            metric_hybrid_derivative,
        )
    (transform_derivative, fock_hybrid_derivative,
     metric_hybrid_derivative) = context["direction_cache"][direction_key]
    fock_hybrid = context["fock_hybrid"]
    metric_hybrid = context["metric_hybrid"]
    indices = [
        int(hybrid.atom_orbitals[left][hybrid.bond_columns_by_atom[left][right]]),
        int(hybrid.atom_orbitals[right][hybrid.bond_columns_by_atom[right][left]]),
    ]
    local = np.ix_(indices, indices)
    values, vectors, energy_derivatives, vector_derivatives = _orbital_derivatives(
        fock_hybrid[local], metric_hybrid[local],
        fock_hybrid_derivative[local], metric_hybrid_derivative[local],
    )
    cart_transform = basis.cartesian_to_spherical
    pair = cart_transform @ transform[:, indices] @ vectors
    pair_derivative = cart_transform @ (
        transform_derivative[:, indices] @ vectors
        + transform[:, indices] @ vector_derivatives
    )
    if bond_atoms not in context["bond_integrals"]:
        molecule, ao = _pyscf_molecule(
            symbols, coordinates_bohr, basis, atoms=(left, right)
        )
        context["bond_integrals"][bond_atoms] = (
            ao, molecule.intor("int2e_cart"), molecule.intor("int2e_ip1_cart")
        )
    ao, eri, ip1 = context["bond_integrals"][bond_atoms]
    pair = pair[ao]
    pair_derivative = pair_derivative[ao]
    transition = np.outer(pair[:, 0], pair[:, 1])
    transition_derivative = (
        np.outer(pair_derivative[:, 0], pair[:, 1])
        + np.outer(pair[:, 0], pair_derivative[:, 1])
    )
    coupling = float(np.einsum(
        "pqrs,pq,rs->", eri, transition, transition, optimize=True
    ))
    coefficient_contribution = float(2 * np.einsum(
        "pqrs,pq,rs->", eri, transition_derivative, transition, optimize=True
    ))
    explicit_integral_contribution = 0.0
    for atom in (left, right):
        if not np.any(direction[atom]):
            continue
        ao_mask = np.array([basis.cartesian_orbitals[index].atom_index == atom
                            for index in ao])
        ip1_direction = np.einsum("c,cpqrs->pqrs", direction[atom], ip1)
        explicit_integral_contribution += float(
            -2 * np.einsum(
                "pqrs,p,q,r,s->", ip1_direction[ao_mask], pair[ao_mask, 0],
                pair[:, 1], pair[:, 0], pair[:, 1], optimize=True,
            )
            -2 * np.einsum(
                "pqrs,p,q,r,s->", ip1_direction[ao_mask], pair[ao_mask, 1],
                pair[:, 0], pair[:, 0], pair[:, 1], optimize=True,
            )
        )
    return {
        "coupling_hartree": coupling,
        "analytic_coupling_derivative_hartree_per_bohr": (
            coefficient_contribution + explicit_integral_contribution
        ),
        "coefficient_response_contribution_hartree_per_bohr": coefficient_contribution,
        "explicit_eri_contribution_hartree_per_bohr": explicit_integral_contribution,
        "gap_hartree": float(values[1] - values[0]),
        "analytic_gap_derivative_hartree_per_bohr": float(
            energy_derivatives[1] - energy_derivatives[0]
        ),
        "cpscf_max_residual": float(np.max(coupled.residual_norms)),
        "hybrid_derivative_max": float(np.max(np.abs(transform_derivative))),
        "axis": axis,
    }


def _numeric_case(raw, bond_atoms, axis):
    values = []
    for sign in (-1, 1):
        moved = copy.deepcopy(raw)
        coordinates = np.asarray(raw["coordinates_angstrom"], dtype=float)
        coordinates[bond_atoms[1]] += sign * STEP_BOHR / ANGSTROM_TO_BOHR * axis
        moved["coordinates_angstrom"] = coordinates.tolist()
        measurement = _audit_case(moved, calculator_kwargs=DIAGNOSTIC_SCF)
        bond = next(item for item in measurement["bonds"]
                    if item["atoms_zero_based"] == list(bond_atoms))
        values.append(bond)
    return {
        "numeric_coupling_derivative_hartree_per_bohr": (
            values[1]["eri_ia_ia_hartree"] - values[0]["eri_ia_ia_hartree"]
        ) / (2 * STEP_BOHR),
        "numeric_gap_derivative_hartree_per_bohr": (
            values[1]["local_gap_hartree"] - values[0]["local_gap_hartree"]
        ) / (2 * STEP_BOHR),
    }


def main():
    source = json.loads(DATA.read_text())
    selected = [case for case in source["cases"] if case["id"] in CASES]
    results = []
    for raw in selected:
        bond = CASES[raw["id"]]
        analytic = _analytic_case(raw, bond)
        axis = analytic.pop("axis")
        numeric = _numeric_case(raw, bond, axis)
        case = {
            "id": raw["id"], "bond_atoms_zero_based": list(bond),
            **analytic, **numeric,
        }
        case["coupling_derivative_absolute_error_hartree_per_bohr"] = abs(
            case["analytic_coupling_derivative_hartree_per_bohr"]
            - case["numeric_coupling_derivative_hartree_per_bohr"]
        )
        case["gap_derivative_absolute_error_hartree_per_bohr"] = abs(
            case["analytic_gap_derivative_hartree_per_bohr"]
            - case["numeric_gap_derivative_hartree_per_bohr"]
        )
        if (case["coupling_derivative_absolute_error_hartree_per_bohr"] > 1e-7
                or case["gap_derivative_absolute_error_hartree_per_bohr"] > 1e-7):
            raise RuntimeError(f"orbital response certificate failed: {raw['id']}")
        results.append(case)
        print(raw["id"], case["coupling_derivative_absolute_error_hartree_per_bohr"],
              case["gap_derivative_absolute_error_hartree_per_bohr"], flush=True)
    report = {
        "schema": "matrix.localized_gfn2_true_eri_orbital_response.v1",
        "step_bohr": STEP_BOHR,
        "diagnostic_scf_tolerances": DIAGNOSTIC_SCF,
        "scope": "analytic directional first derivatives of local ERI and gap at current geometry with fixed covalent connectivity; H,C,N,O sp hybrids only",
        "components": ["GFN2 CPSCF Fock response", "analytic directed-hybrid Gram-Schmidt response",
                       "generalized two-state orbital response", "PySCF/libcint ERI center derivative"],
        "cases": results,
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {REPORT}", flush=True)


if __name__ == "__main__":
    main()
