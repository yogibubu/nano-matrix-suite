"""Select bath-channel configurations above a contracted 2D tunnel block.

The input is the *same finite sparse Hamiltonian* used by the multichannel
2D calculation. Its channel-zero outer eigenfunctions are contracted and
shared by all channels. PDVCI and full diagonalization then act on exactly
the same finite projected matrix. This isolates selected-space error from
PES, outer-grid, and outer-basis errors.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.sparse import coo_matrix, csr_matrix, load_npz
from scipy.sparse.linalg import eigsh

from matrix_pdvci.selection import (
    DressedSelectionSettings, dressed_transition_matrix, solve_dressed_selected_vci,
)


class FiniteHamiltonian:
    """Expose one finite contracted matrix to the general PDVCI selector."""

    def __init__(self, matrix: np.ndarray, states: tuple[tuple[int, int], ...]):
        self.matrix = csr_matrix(matrix)
        self.lookup = {state: i for i, state in enumerate(states)}
        self.modes = ()

    def sparse_matrix(self, states):
        indices = [self.lookup[state] for state in states]
        return self.matrix[np.ix_(indices, indices)]


def contract_outer_basis(hamiltonian, channels: int, outer_functions: int,
                         strategy: str = "common"):
    if hamiltonian.shape[0] % channels:
        raise ValueError("grid dimension is not divisible by channel count")
    sites = hamiltonian.shape[0] // channels
    if not 2 <= outer_functions <= sites:
        raise ValueError("outer basis must contain between two and all site functions")
    if strategy not in ("common", "per-channel"):
        raise ValueError("outer basis strategy must be common or per-channel")
    vectors_by_channel = []
    levels_by_channel = []
    for channel in range(channels if strategy == "per-channel" else 1):
        outer_hamiltonian = hamiltonian[channel::channels, channel::channels]
        if outer_functions > sites // 3:
            levels, vectors = eigh(
                outer_hamiltonian.toarray(), subset_by_index=(0, outer_functions - 1),
            )
        else:
            levels, vectors = eigsh(
                outer_hamiltonian, k=outer_functions, which="SA", tol=1e-10,
            )
        order = np.argsort(levels)
        levels_by_channel.append(levels[order])
        vectors_by_channel.append(vectors[:, order])
    if strategy == "common":
        vectors_by_channel *= channels
        levels_by_channel *= channels
    outer_vectors = np.stack(vectors_by_channel, axis=-1)
    outer_levels = np.stack(levels_by_channel, axis=-1)
    # A common outer function on every local channel defines a finite
    # orthonormal space even though the local channel functions vary by site.
    rows, columns, values = [], [], []
    states = tuple((outer, channel) for outer in range(outer_functions)
                   for channel in range(channels))
    for outer in range(outer_functions):
        for channel in range(channels):
            column = outer * channels + channel
            rows.extend((np.arange(sites) * channels + channel).tolist())
            columns.extend([column] * sites)
            values.extend(outer_vectors[:, outer, channel].tolist())
    transformation = coo_matrix(
        (values, (rows, columns)),
        shape=(sites * channels, len(states)),
    ).tocsr()
    overlap = (transformation.T @ transformation).toarray()
    if not np.allclose(overlap, np.eye(len(states)), atol=1e-9):
        raise ValueError("contracted outer basis is not orthonormal")
    matrix = (transformation.T @ hamiltonian @ transformation).toarray()
    if not np.allclose(matrix, matrix.T, atol=1e-8):
        raise ValueError("contracted Hamiltonian lost Hermiticity")
    matrix = .5 * (matrix + matrix.T)
    return matrix, states, outer_levels, outer_vectors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix-archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--outer-functions", type=int, default=12)
    parser.add_argument("--outer-basis", choices=("common", "per-channel"),
                        default="common")
    parser.add_argument("--initial-outer", type=int, default=4)
    parser.add_argument("--promotion-batch", type=int, default=8)
    parser.add_argument("--energy-threshold-cm", type=float, default=1e-4)
    parser.add_argument("--wavefunction-threshold", type=float, default=1e-7)
    parser.add_argument("--coordinate-probe", action="store_true",
                        help="Test second-order property transport with q, not a molecular dipole")
    parser.add_argument("--full-only", action="store_true",
                        help="Only converge the finite projected Hamiltonian")
    args = parser.parse_args()
    metadata = json.loads(args.matrix_archive.with_suffix(".json").read_text())
    channels = int(metadata["channels"])
    hamiltonian = load_npz(args.matrix_archive).tocsr()
    matrix, states, outer_levels, outer_vectors = contract_outer_basis(
        hamiltonian, channels, args.outer_functions, args.outer_basis,
    )
    if not 2 <= args.initial_outer <= args.outer_functions:
        raise ValueError("initial space must contain at least two outer functions")
    initial = tuple((outer, 0) for outer in range(args.initial_outer))
    if args.coordinate_probe and args.full_only:
        raise ValueError("coordinate probe requires PDVCI selection")
    if args.coordinate_probe:
        source = args.matrix_archive.parent / Path(metadata["source"]).name
        with np.load(source) as data:
            positive_q = data["q"]
        q_grid = np.r_[-positive_q[:0:-1], positive_q][1:-1]
        if len(q_grid) * metadata["grid_shape"][1] != outer_vectors.shape[0]:
            raise ValueError("coordinate grid does not match the Hamiltonian")
        q_site = np.repeat(q_grid, metadata["grid_shape"][1])
        q_operator = np.zeros_like(matrix)
        for channel in range(channels):
            vectors = outer_vectors[:, :, channel]
            q_operator[channel::channels, channel::channels] = (
                vectors.T @ (q_site[:, None] * vectors)
            )
        reference, full_vectors = np.linalg.eigh(matrix)
        reference_moment = float(full_vectors[:, 0] @ q_operator @ full_vectors[:, 1])
    elif args.full_only:
        reference = eigsh(csr_matrix(matrix), k=2, which="SA", tol=1e-10,
                          return_eigenvectors=False)
        reference.sort()
    else:
        reference = np.linalg.eigvalsh(matrix)
    reference = reference[:2]
    if args.full_only:
        output = {
            "method": "full diagonalization of contracted two-dimensional multichannel Hamiltonian",
            "matrix_archive": str(args.matrix_archive),
            "outer_functions": args.outer_functions,
            "outer_basis": args.outer_basis,
            "channels": channels,
            "finite_dimension": len(states),
            "full_finite_levels_cm": reference.tolist(),
            "full_finite_splitting_cm": float(reference[1] - reference[0]),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(output, indent=2) + "\n")
        print(json.dumps(output, indent=2))
        return
    settings = DressedSelectionSettings(
        roots=2,
        maximum_iterations=len(states) + 2,
        promotion_batch=args.promotion_batch,
        energy_score_threshold_cm=args.energy_threshold_cm,
        wavefunction_weight_threshold=args.wavefunction_threshold,
        property_strength_threshold=1e-8,
        energy_convergence_cm=1e-7,
        denominator_floor_cm=1e-4,
        maximum_external_amplitude=.25,
    )
    property_operator = FiniteHamiltonian(q_operator, states) if args.coordinate_probe else None
    result = solve_dressed_selected_vci(
        FiniteHamiltonian(matrix, states), states, initial, settings=settings,
        selection_properties=(property_operator,) if property_operator is not None else (),
    )
    selected = tuple(states[index] for index in result.variational_indices)
    output = {
        "method": "PDVCI energy selection on contracted two-dimensional multichannel Hamiltonian",
        "matrix_archive": str(args.matrix_archive),
        "outer_functions": args.outer_functions,
        "outer_basis": args.outer_basis,
        "channels": channels,
        "finite_dimension": len(states),
        "initial_states": initial,
        "selected_dimension": len(selected),
        "selected_states": selected,
        "converged": result.converged,
        "iterations": len(result.iterations),
        "outer_channel_levels_cm": outer_levels.tolist(),
        "full_finite_levels_cm": reference.tolist(),
        "pdvci_levels_cm": result.energies_cm.tolist(),
        "full_finite_splitting_cm": float(reference[1] - reference[0]),
        "pdvci_splitting_cm": float(result.energies_cm[1] - result.energies_cm[0]),
        "splitting_error_cm": float((result.energies_cm[1] - result.energies_cm[0])
                                    - (reference[1] - reference[0])),
        "maximum_level_error_cm": float(np.max(abs(result.energies_cm - reference))),
        "maximum_energy_score_cm": float(result.iterations[-1].maximum_external_energy_score_cm),
        "maximum_external_wavefunction_weight": float(
            result.iterations[-1].maximum_external_wavefunction_weight),
        "limitation": "same finite projected Hamiltonian only; outer modal count and local channel count need separate convergence",
    }
    if property_operator is not None:
        dressed_moment = float(dressed_transition_matrix(property_operator, result)[0, 1])
        selected_indices = np.asarray(result.variational_indices, dtype=int)
        selected_vectors = result.variational_eigenvectors
        bare_moment = float(selected_vectors[:, 0] @ q_operator[np.ix_(
            selected_indices, selected_indices,
        )] @ selected_vectors[:, 1])
        output["coordinate_probe"] = {
            "operator": "q in sqrt(amu) angstrom; illustrative coordinate, not electric dipole",
            "full_squared_moment": reference_moment**2,
            "undressed_selected_squared_moment": bare_moment**2,
            "pdvci_squared_moment": dressed_moment**2,
            "squared_moment_error": dressed_moment**2 - reference_moment**2,
            "relative_squared_moment_error": (
                (dressed_moment**2 - reference_moment**2) / reference_moment**2
            ),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({key: output[key] for key in (
        "finite_dimension", "selected_dimension", "converged", "iterations",
        "full_finite_splitting_cm", "pdvci_splitting_cm", "splitting_error_cm",
    )}, indent=2))


if __name__ == "__main__":
    main()
