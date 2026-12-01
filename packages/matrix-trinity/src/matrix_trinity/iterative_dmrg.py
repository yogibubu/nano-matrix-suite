"""Matrix-free shift-invert updates for a two-site sparse MPO."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

from .block_mpo import SparseBlockMPO
from .contracted_matrix_dmrg import ContractedDMRGResult


@dataclass(frozen=True)
class IterativeMPOResult(ContractedDMRGResult):
    mpo_actions: int
    linear_solves: int


@dataclass(frozen=True)
class IterativeMPOSettings:
    maximum_bond: int
    relative_cutoff: float
    estimated_neighbors: float


def choose_iterative_mpo_settings(
    hamiltonian,
    initial,
    shift_cm,
    *,
    residual_tolerance=0.1,
    detuning_floor=50.0,
    minimum_neighbors=16,
    maximum_bond=None,
):
    """Choose bond and preconditioner sparsity without running a local solve.

    The Schmidt tail budget is the physical tolerance divided by a diagonal
    energy scale. Row samples size the incomplete-LU graph. These estimates
    guide setup, and the full MPO residual checks the subsequent solve.
    """
    if not isinstance(hamiltonian, SparseBlockMPO):
        raise TypeError("A sparse block MPO is required")
    if (not np.all(np.isfinite([shift_cm, residual_tolerance, detuning_floor, minimum_neighbors]))
            or min(residual_tolerance, detuning_floor, minimum_neighbors) <= 0):
        raise ValueError("Finite shift and positive selection parameters are required")
    cap = min(hamiltonian.dimensions) - 1
    if maximum_bond is not None:
        cap = min(cap, maximum_bond)
    if cap < 1 or np.iscomplexobj(initial):
        raise ValueError("A real starting state and positive bond cap are required")
    values = np.linalg.svd(np.asarray(initial).reshape(hamiltonian.dimensions), compute_uv=False)
    norm = np.linalg.norm(values)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("A finite nonzero starting state is required")
    values /= norm
    delta = hamiltonian.diagonal() - shift_cm
    scale = max(1.0, np.linalg.norm(delta) / np.sqrt(delta.size))
    tail = np.sqrt(np.cumsum(values[::-1] ** 2)[::-1])
    bond = min(cap, max(1, int(np.count_nonzero(tail > residual_tolerance / scale))))

    stride = min(32, hamiltonian.dimensions[1])
    samples = hamiltonian.sample_relative_couplings(
        shift_cm, stride=stride, detuning_floor=detuning_floor
    )
    cutoffs = np.array([0.005, 0.01, 0.02, 0.04, 0.08])
    counts = np.array([np.count_nonzero(samples >= x) for x in cutoffs])
    estimates = counts * stride / delta.size
    eligible = np.flatnonzero(estimates >= minimum_neighbors)
    chosen = int(eligible[-1]) if len(eligible) else 0
    return IterativeMPOSettings(bond, float(cutoffs[chosen]), float(estimates[chosen]))


def solve_iterative_mpo_dmrg(
    hamiltonian,
    initial,
    shift_cm,
    *,
    maximum_bond,
    preconditioner=None,
    max_sweeps=3,
    inverse_iterations=2,
    restart=35,
    linear_cycles=3,
    linear_tolerance=0.01,
    residual_tolerance=0.1,
):
    """Use preconditioned GMRES for local inverse iteration.

    The optional preconditioner acts in the primitive product space and is
    projected into each local basis. Hamiltonian actions and physical
    residuals always use the supplied MPO, without building a local matrix.
    """
    if not isinstance(hamiltonian, SparseBlockMPO):
        raise TypeError("A sparse block MPO is required")
    a, b = hamiltonian.dimensions
    if not 1 <= maximum_bond < min(a, b):
        raise ValueError("The bond cap must strictly compress both updates")
    if (min(max_sweeps, inverse_iterations, restart, linear_cycles) < 1
            or not np.all(np.isfinite([shift_cm, linear_tolerance, residual_tolerance]))
            or min(linear_tolerance, residual_tolerance) <= 0):
        raise ValueError("The shift and positive iteration budgets must be finite")
    if np.iscomplexobj(initial):
        raise ValueError("A real starting state is required")
    x = np.array(initial, dtype=float, copy=True).reshape(a, b)
    norm = np.linalg.norm(x)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("A finite nonzero starting state is required")
    x /= norm
    actions = 0
    solves = 0

    def apply(vector):
        nonlocal actions
        actions += 1
        return hamiltonian @ vector

    def measure(vector):
        image = apply(vector)
        energy = float(vector @ image)
        return energy, float(np.linalg.norm(image - energy * vector))

    rank = maximum_bond
    for sweep in range(1, max_sweeps + 1):
        for left in (False, True):
            u, _, vh = np.linalg.svd(x, full_matrices=False)
            isometry = vh[:rank].T if left else u[:, :rank]

            def embed(vector):
                if left:
                    return (vector.reshape(a, rank) @ isometry.T).ravel()
                return (isometry @ vector.reshape(rank, b)).ravel()

            def restrict(vector):
                tile = vector.reshape(a, b)
                return (tile @ isometry if left else isometry.T @ tile).ravel()

            current = restrict(x.ravel())
            current /= np.linalg.norm(current)
            shape = (len(current),) * 2

            def action(vector):
                return restrict(apply(embed(vector))) - shift_cm * vector

            operator = LinearOperator(shape, matvec=action, dtype=float)
            inverse = None
            if preconditioner is not None:
                inverse = LinearOperator(
                    shape, matvec=lambda v: restrict(preconditioner(embed(v))), dtype=float
                )
            for _ in range(inverse_iterations):
                update, info = gmres(
                    operator, current, M=inverse, rtol=linear_tolerance,
                    restart=min(restart, len(current)), maxiter=linear_cycles,
                    callback_type="pr_norm", callback=lambda _: None,
                )
                solves += 1
                norm = np.linalg.norm(update)
                if not np.isfinite(norm) or norm == 0:
                    break
                current = update / norm
                vector = embed(current)
                energy, residual = measure(vector)
                if info == 0 and residual <= residual_tolerance:
                    return IterativeMPOResult(vector, sweep, energy, residual, rank, actions, solves)
            x = embed(current).reshape(a, b)
    vector = x.ravel()
    energy, residual = measure(vector)
    return IterativeMPOResult(vector, sweep, energy, residual, rank, actions, solves)
