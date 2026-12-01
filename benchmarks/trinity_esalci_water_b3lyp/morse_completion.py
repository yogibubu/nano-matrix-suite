"""Test local-OH Morse tails without changing the saved H2O quartic field."""

from __future__ import annotations

import json
from functools import reduce

import numpy as np
from scipy.linalg import expm
from scipy.sparse.linalg import LinearOperator, eigsh

from benchmarks.trinity_esalci_water_b3lyp.variational_control import (
    ARCHIVE, ROOT, exact, hamiltonian_parts, load_field, modal_tensors,
    sparse_operators,
)


REPORT = ROOT / "morse_completion.json"


def bond_parameters(field, displacement_per_q, coordinate_rows, bond_count):
    omega, f3, f4, _, _ = modal_tensors(field)
    coordinates_q = np.asarray(coordinate_rows) @ displacement_per_q
    if coordinates_q.shape != (len(omega), len(omega)):
        raise ValueError("local coordinates must span the reduced mode space")
    inverse = np.linalg.inv(coordinates_q)
    parameters = []
    for bond in range(bond_count):
        direction_q = inverse[:, bond]
        force2 = float(np.dot(omega, direction_q**2))
        force3 = float(np.einsum("ijk,i,j,k", f3, direction_q, direction_q, direction_q))
        force4 = float(np.einsum(
            "ijkl,i,j,k,l", f4, direction_q, direction_q, direction_q, direction_q,
        ))
        alpha = -force3 / (3 * force2)
        depth = force2 / (2 * alpha**2)
        quartic_adjustment = (force4 - 7 * force2 * alpha**2) / (24 * alpha**4)
        if alpha <= 0 or depth <= 0 or depth + quartic_adjustment <= 0:
            raise ValueError("local bond Morse continuation is not dissociative")
        recovered = np.array((
            2 * depth * alpha**2,
            -6 * depth * alpha**3,
            (14 * depth + 24 * quartic_adjustment) * alpha**4,
        ))
        if not np.allclose(recovered, (force2, force3, force4), rtol=1e-12, atol=1e-8):
            raise AssertionError("local Morse continuation changed a quartic-field derivative")
        coefficients_q = coordinates_q[bond]
        parameters.append((coefficients_q, force2, force3, force4,
                           alpha, depth, quartic_adjustment))
    return parameters


def one_bond_tail(levels, q1, operators, parameters, *, order):
    coeff, force2, force3, force4, alpha, depth, adjustment = parameters
    modes = len(coeff)
    r = sum((coeff[i] * operators[i] for i in range(modes)))
    r2 = r @ r
    if order == 6:
        force5 = (-30 * depth - 240 * adjustment) * alpha**5
        force6 = (62 * depth + 1560 * adjustment) * alpha**6
        r3 = r2 @ r
        tail = (force5 * (r3 @ r2) / 120
                + force6 * (r3 @ r3) / 720).toarray().real
        return (tail + tail.T) / 2
    if order != "full":
        raise ValueError("Morse continuation order must be 6 or full")
    size = levels**modes
    identity = np.eye(size)
    exponentials = {}
    for power in range(1, 5):
        factors = [expm(-power * alpha * coeff[i] * q1) for i in range(modes)]
        exponentials[power] = reduce(np.kron, factors)
    e1, e2, e3, e4 = (exponentials[i] for i in range(1, 5))
    morse = depth * (identity - 2 * e1 + e2)
    morse += adjustment * (identity - 4 * e1 + 6 * e2 - 4 * e3 + e4)
    taylor = (force2 * r2 / 2 + force3 * (r2 @ r) / 6
              + force4 * (r2 @ r2) / 24).toarray().real
    tail = morse - taylor
    return (tail + tail.T) / 2


def diagonalize(field, parameters, levels, *, order="full", dipole=None):
    omega, *_ = modal_tensors(field)
    modes = len(omega)
    h0, h1, h2 = hamiltonian_parts(field, levels)
    q1 = (np.diag(np.sqrt(np.arange(1, levels)), 1)
          + np.diag(np.sqrt(np.arange(1, levels)), -1)) / np.sqrt(2)
    _, q, _ = sparse_operators(omega, levels)
    tail = sum((one_bond_tail(levels, q1, q, p, order=order) for p in parameters),
               np.zeros((levels**modes, levels**modes)))
    base = (h0 + h1 + h2).real
    size = levels**modes
    operator = LinearOperator(
        (size, size), matvec=lambda x: base @ x + tail @ x,
        dtype=float,
    )
    values, vectors = eigsh(operator, k=min(14, size - 2), which="SA", tol=1e-10)
    order = np.argsort(values)
    values, vectors = values[order], vectors[:, order]

    def root(state):
        basis = np.ravel_multi_index(state, (levels,) * modes)
        weights = abs(vectors[basis]) ** 2
        index = int(np.argmax(weights))
        return index, float(values[index]), float(weights[index])

    ground_index, ground, _ = root((0,) * modes)
    dipole_matrices = None
    if dipole is not None:
        from itertools import product
        dipole_matrices = []
        for component in range(3):
            matrix = np.zeros((size, size))
            for i in range(modes):
                matrix += dipole.first[component, i] * q[i].toarray()
            if dipole.second is not None:
                for i, j in product(range(modes), repeat=2):
                    matrix += dipole.second[component, i, j] * (q[i] @ q[j]).toarray() / 2
            if dipole.third is not None:
                for i, j, k in product(range(modes), repeat=3):
                    matrix += (dipole.third[component, i, j, k]
                               * (q[i] @ q[j] @ q[k]).toarray() / 6)
            dipole_matrices.append(matrix)
    rows = []
    for mode in range(modes):
        index, energy, overlap = root(tuple(int(i == mode) for i in range(modes)))
        row = {"frequency_cm": energy - ground, "harmonic_basis_overlap": overlap}
        if dipole_matrices is not None:
            from matrix_trinity.gvpt2_spectroscopy import IR_TRANSITION_FACTOR
            transition = [float(vectors[:, index] @ matrix @ vectors[:, ground_index])
                          for matrix in dipole_matrices]
            row["transition_moment_au"] = transition
            row["ir_km_mol"] = float(IR_TRANSITION_FACTOR * (energy - ground)
                                      * np.dot(transition, transition))
        rows.append(row)
    return rows


def run():
    data, field = load_field()
    coordinate_rows = np.array((
        (1 / np.sqrt(2), 1 / np.sqrt(2), 0),
        (1 / np.sqrt(2), -1 / np.sqrt(2), 0),
        (0, 0, 1),
    ))
    parameters = bond_parameters(
        field, np.asarray(data["displacement_per_q"]), coordinate_rows, 2,
    )
    levels = (10, 11, 12, 13)
    results = {str(n): diagonalize(field, parameters, n) for n in levels}
    sixth = diagonalize(field, parameters, 13, order=6)
    bare = exact(field, 13)[0]
    from matrix_trinity import solve_sonic_gvpt2
    vpt2 = solve_sonic_gvpt2(field, max_quanta=3, resonance_policy="none")
    if max(abs(results["13"][i]["frequency_cm"]
               - results["12"][i]["frequency_cm"]) for i in range(3)) > 0.01:
        raise AssertionError("local-Morse water levels are not basis converged")
    for i in range(3):
        target = float(vpt2.fundamentals_cm[i])
        if not (abs(results["13"][i]["frequency_cm"] - target)
                < abs(sixth[i]["frequency_cm"] - target)
                < abs(bare[i]["frequency_cm"] - target)):
            raise AssertionError("local-Morse completion did not resolve quartic truncation")
    output = {
        "schema": "matrix.trinity.water_local_oh_morse_continuation.v1",
        "field_archive": str(ARCHIVE),
        "local_bonds": [
            {"alpha_inverse_bohr": float(p[4]), "depth_cm": float(p[5]),
             "quartic_adjustment_cm": float(p[6]),
             "local_force_constants_cm": [float(p[i]) for i in (1, 2, 3)]}
            for p in parameters
        ],
        "frequencies": [
            {"mode": i + 1, "vpt2_cm": float(vpt2.fundamentals_cm[i]),
             "quartic_variational_cm": bare[i]["frequency_cm"],
             "sextic_variational_cm": sixth[i]["frequency_cm"],
             "morse_tail_variational_cm": results["13"][i]["frequency_cm"],
             "morse_minus_vpt2_cm": results["13"][i]["frequency_cm"]
                                      - float(vpt2.fundamentals_cm[i]),
             "basis_12_to_13_change_cm": results["13"][i]["frequency_cm"]
                                         - results["12"][i]["frequency_cm"]}
            for i in range(3)
        ],
        "basis_results_cm": {
            key: [row["frequency_cm"] for row in value] for key, value in results.items()
        },
    }
    REPORT.write_text(json.dumps(output, indent=2) + "\n")
    return output


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
