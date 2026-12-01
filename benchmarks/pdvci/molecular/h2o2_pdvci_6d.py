"""PDVCI selection on the exact same fixed-field H2O2 six-coordinate matrix."""

import bootstrap  # noqa: F401

from dataclasses import dataclass
from itertools import product
import json
from time import perf_counter

import numpy as np
from scipy.linalg import eigh
from scipy.sparse import csr_matrix, eye, kron
from scipy.sparse.linalg import eigsh

from matrix_pdvci import (
    ContractedModeBasis, DressedSelectionSettings, ProductSymmetry,
    solve_dressed_selected_vci,
)

from h2o2_fixed_internal_6d import _bath_basis, build_hamiltonian


@dataclass(frozen=True)
class SixCoordinateFiniteOperator:
    """Read-only adapter for a verified sparse Galerkin Hamiltonian."""

    matrix: csr_matrix
    modes: tuple[ContractedModeBasis, ContractedModeBasis]

    def sparse_matrix(self, states):
        torsion_size = self.modes[0].dimension
        bath_size = self.modes[1].dimension
        indices = [torsion * bath_size + bath for torsion, bath in states]
        if any(t < 0 or t >= torsion_size or b < 0 or b >= bath_size
               for t, b in states):
            raise ValueError("state outside six-coordinate contracted space")
        return self.matrix[np.ix_(indices, indices)]


def _parity_torsion_basis(block):
    """Diagonalize the two exact reflection sectors separately."""
    count = block.shape[0]
    if count % 2:
        raise ValueError("an even torsional grid is required")
    columns = []
    labels = []
    for level in (0, count // 2):
        vector = np.zeros(count)
        vector[level] = 1
        columns.append(vector)
        labels.append(1)
    for level in range(1, count // 2):
        plus = np.zeros(count)
        minus = np.zeros(count)
        plus[level] = plus[count - level] = 1 / np.sqrt(2)
        minus[level], minus[count - level] = 1 / np.sqrt(2), -1 / np.sqrt(2)
        columns.extend((plus, minus))
        labels.extend((1, -1))
    parity_basis = np.column_stack(columns)
    eigensystem = []
    for parity in (1, -1):
        sector = np.flatnonzero(np.asarray(labels) == parity)
        values, vectors = eigh(parity_basis[:, sector].conj().T @ block
                               @ parity_basis[:, sector])
        eigensystem.extend((float(value), parity, parity_basis[:, sector] @ vectors[:, i])
                           for i, value in enumerate(values))
    eigensystem.sort(key=lambda item: item[0])
    return (np.array([item[0] for item in eigensystem]),
            np.array([item[1] for item in eigensystem], dtype=int),
            np.column_stack([item[2] for item in eigensystem]))


def build_selection_problem(*, bath_cap=3, torsion_points=24,
                            metric_order=2, correction_terms=6,
                            torsion_surface="scan_dvr"):
    hamiltonian, info = build_hamiltonian(
        bath_cap=bath_cap, torsion_points=torsion_points,
        metric_order=metric_order, correction_terms=correction_terms,
        torsion_surface=torsion_surface)
    bath_states, _ = _bath_basis(bath_cap)
    harmonic = np.asarray(info["frequencies_cm"])
    bath_energy = bath_states @ harmonic
    bath_order = np.lexsort((*bath_states.T[::-1], bath_energy))
    bath_energy = bath_energy[bath_order]
    bath_count = len(bath_states)
    torsion_block = hamiltonian[::bath_count, ::bath_count].toarray()
    torsion_energies, parities, torsion_vectors = _parity_torsion_basis(torsion_block)
    transform = kron(csr_matrix(torsion_vectors), eye(bath_count, format="csr"))
    modal = (transform.getH() @ hamiltonian @ transform).tocsr()
    permutation = np.array([t * bath_count + b for t in range(torsion_points)
                            for b in bath_order])
    modal = modal[permutation, :][:, permutation].tocsr()
    modes = (
        ContractedModeBasis("H2O2 internal torsion", "periodic-DVR",
                            torsion_energies, torsion_points, torsion_points,
                            torsion_points, {"identity": np.eye(torsion_points)}),
        ContractedModeBasis("five fixed ESALC-I bath coordinates", "product-HO",
                            bath_energy, bath_count, bath_count, bath_count,
                            {"identity": np.eye(bath_count)}),
    )
    states = tuple(product(range(torsion_points), range(bath_count)))
    symmetry = ProductSymmetry(
        (tuple((int(parity),) for parity in parities),
         tuple((1,) for _ in range(bath_count))),
        hamiltonian_tolerance_cm=1e-7)
    return SixCoordinateFiniteOperator(modal, modes), states, symmetry, info


def run(*, bath_cap=3, torsion_points=24, roots=4,
        energy_threshold_cm=0.003, maximum_iterations=60,
        promotion_batch=12, torsion_surface="scan_dvr"):
    started = perf_counter()
    operator, states, symmetry, info = build_selection_problem(
        bath_cap=bath_cap, torsion_points=torsion_points,
        torsion_surface=torsion_surface)
    full_energies = eigsh(operator.matrix, k=roots, which="SA",
                          return_eigenvectors=False, tol=1e-10)
    full_energies.sort()
    diagonal = np.real(operator.matrix.diagonal())
    initial = tuple(states[i] for i in np.argsort(diagonal)[:max(roots + 4, 12)])
    result = solve_dressed_selected_vci(
        operator, states, initial, symmetry=symmetry,
        settings=DressedSelectionSettings(
            roots=roots, maximum_iterations=maximum_iterations,
            promotion_batch=promotion_batch,
            energy_score_threshold_cm=energy_threshold_cm,
            wavefunction_weight_threshold=1e-7,
            property_strength_threshold=1e-8,
            energy_convergence_cm=1e-5,
            workers=1),
    )
    error = abs(result.energies_cm - full_energies)
    return dict(schema="matrix.pdvci.h2o2_fixed_internal_selection.v1",
                bath_cap=bath_cap, torsion_points=torsion_points,
                candidate_states=len(states), selected_states=len(result.variational_indices),
                converged=result.converged, iterations=len(result.iterations),
                reference_gaps_cm=(full_energies-full_energies[0]).tolist(),
                pdvci_gaps_cm=(result.energies_cm-result.energies_cm[0]).tolist(),
                max_absolute_level_error_cm=float(max(error)),
                splitting_error_cm=float(abs((result.energies_cm[1]-result.energies_cm[0])
                                           -(full_energies[1]-full_energies[0]))),
                elapsed_seconds=perf_counter()-started,
                root_symmetries=[list(label) for label in result.root_symmetries],
                **{key: info[key] for key in ("scan_max_residual_cm", "metric_order",
                                               "torsion_surface")})


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
