#!/usr/bin/env python3
"""Qualify the table-driven RAM36 operator registry and solver path."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "packages/matrix-rovib/src"))

from matrix_rovib import (  # noqa: E402
    RAM36_CS_AB,
    RAM36OperatorContribution,
    RAM36OperatorParameter,
    RAM36OperatorTerm,
    RAMOneTopParameters,
    ram36_factorized_terms,
    solve_ram_one_top_k_contracted,
)
from matrix_rovib.native_rotor import angular_momentum_operators  # noqa: E402


def _full_matrix(factors: tuple[tuple[float, np.ndarray, np.ndarray], ...]) -> np.ndarray:
    return sum(coefficient * np.kron(rot, torsion) for coefficient, torsion, rot in factors)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    J = 2
    momenta = np.diag(3.0 * np.arange(-3, 4, dtype=float)).astype(complex)
    angular = angular_momentum_operators(J, "Ir")
    terms = (
        RAM36OperatorTerm(1.0, k=1, label="J2"),
        RAM36OperatorTerm(1.0, r=2, label="p2"),
        RAM36OperatorTerm(1.0, n=1, r=1, label="pJa"),
        RAM36OperatorTerm(1.0, k=1, s=1, label="J2cos3a"),
        RAM36OperatorTerm(1.0, n=1, r=3, label="p3Ja"),
        RAM36OperatorTerm(1.0, p=1, r=1, t=1, label="pJbSin3a"),
    )
    hermiticity = {}
    reverse_order_parity = {}
    for term in terms:
        factors = ram36_factorized_terms(
            term,
            torsional_momentum=momenta,
            angular_momenta=angular,
        )
        matrix = _full_matrix(factors)
        hermiticity[term.label] = float(np.max(np.abs(matrix - matrix.conj().T)))
        first = factors[0][0] * np.kron(factors[0][2], factors[0][1])
        explicit = first + first.conj().T
        reverse_order_parity[term.label] = float(np.max(np.abs(matrix - explicit)))

    rejected_odd_momentum = False
    try:
        RAM36OperatorTerm(1.0, r=1)
    except ValueError:
        rejected_odd_momentum = True
    symmetry_allowed = RAM36OperatorTerm(1.0, p=1, q=1, t=1).allowed_by(RAM36_CS_AB)
    symmetry_rejected = not RAM36OperatorTerm(1.0, n=1, q=1).allowed_by(RAM36_CS_AB)

    parameters = RAMOneTopParameters(
        A=9000.0,
        B=5000.0,
        C=4000.0,
        F=150000.0,
        rho=0.08,
        V3=8_000_000.0,
    )
    reference = solve_ram_one_top_k_contracted(
        parameters,
        j_values=(0, 1, 2),
        k_truncation=4,
        torsional_states_per_symmetry=3,
        levels_per_symmetry=9,
    )
    coefficient = 0.125
    shifted = solve_ram_one_top_k_contracted(
        parameters,
        j_values=(0, 1, 2),
        k_truncation=4,
        torsional_states_per_symmetry=3,
        levels_per_symmetry=9,
        higher_order_terms=(RAM36OperatorTerm(coefficient, k=1, label="J2"),),
    )
    solver_errors = {
        str(J_value): float(
            np.max(
                np.abs(
                    shifted.blocks[J_value].energies_MHz
                    - reference.blocks[J_value].energies_MHz
                    - coefficient * J_value * (J_value + 1)
                )
            )
        )
        for J_value in reference.blocks
    }
    grouped = RAM36OperatorParameter(
        name="V3bc",
        value_MHz=0.037,
        source_operator="(Jb^2-Jc^2)(1-cos(3 alpha))",
        contributions=(
            RAM36OperatorContribution(p=2),
            RAM36OperatorContribution(-1.0, q=2),
            RAM36OperatorContribution(-1.0, p=2, s=1),
            RAM36OperatorContribution(1.0, q=2, s=1),
        ),
    )
    derivative_name = grouped.derivative_name
    analytic = solve_ram_one_top_k_contracted(
        parameters,
        j_values=(0, 1, 2),
        k_truncation=4,
        torsional_states_per_symmetry=3,
        levels_per_symmetry=9,
        higher_order_parameters=(grouped,),
        compute_parameter_derivatives=True,
        parameter_derivative_names=(derivative_name,),
    )
    step = 1.0e-4
    plus = solve_ram_one_top_k_contracted(
        parameters,
        j_values=(0, 1, 2),
        k_truncation=4,
        torsional_states_per_symmetry=3,
        levels_per_symmetry=9,
        higher_order_parameters=(grouped.with_value(grouped.value_MHz + step),),
    )
    minus = solve_ram_one_top_k_contracted(
        parameters,
        j_values=(0, 1, 2),
        k_truncation=4,
        torsional_states_per_symmetry=3,
        levels_per_symmetry=9,
        higher_order_parameters=(grouped.with_value(grouped.value_MHz - step),),
    )
    derivative_errors = {
        str(J_value): float(
            np.max(
                np.abs(
                    analytic.blocks[J_value].parameter_derivatives_MHz[derivative_name]
                    - (
                        plus.blocks[J_value].energies_MHz
                        - minus.blocks[J_value].energies_MHz
                    )
                    / (2.0 * step)
                )
            )
        )
        for J_value in analytic.blocks
    }
    acceptance = {
        "all_terms_hermitian": max(hermiticity.values()) < 1.0e-10,
        "reverse_order_definition_exact": max(reverse_order_parity.values()) < 1.0e-12,
        "odd_time_reversal_term_rejected": rejected_odd_momentum,
        "Cs_ab_symmetry_filter": symmetry_allowed and symmetry_rejected,
        "solver_J2_shift_exact": max(solver_errors.values()) < 1.0e-7,
        "grouped_parameter_derivative": max(derivative_errors.values()) < 1.0e-4,
    }
    payload = {
        "schema": "matrix.lock.ram36_operator_registry_validation.v1",
        "source_equation": "RAM36 k,n,p,q,r,s,t Hermitian half-sum expansion",
        "terms": [term.to_dict() for term in terms],
        "hermiticity_errors_MHz": hermiticity,
        "reverse_order_parity_errors_MHz": reverse_order_parity,
        "solver_J2_shift_errors_MHz": solver_errors,
        "grouped_parameter": grouped.to_dict(),
        "grouped_parameter_derivative_errors": derivative_errors,
        "acceptance": acceptance,
        "passed": all(acceptance.values()),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        "LOCK RAM36 operator registry: "
        f"{sum(acceptance.values())}/{len(acceptance)} passed"
    )
    return int(args.check and not payload["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
