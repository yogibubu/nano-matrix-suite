"""Matrix-backed two-site DMRG for a three-factor contracted modal basis."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh


@dataclass(frozen=True)
class ContractedDMRGResult:
    coefficients: np.ndarray
    sweeps: int
    energy_cm: float
    residual_cm: float
    maximum_bond: int


def _lowest(action, diagonal, seed, budget, tolerance, accept=None):
    """Lowest local Ritz state with a diagonally preconditioned expansion."""
    seed = seed / np.linalg.norm(seed)
    size = len(seed)
    width = min(size, budget)
    v = np.empty((size, width), order="F")
    av = np.empty_like(v)
    projected = np.empty((width, width))
    v[:, 0] = seed
    for j in range(width):
        av[:, j] = action(v[:, j])
        projected[: j + 1, j] = v[:, : j + 1].T @ av[:, j]
        projected[j, : j + 1] = projected[: j + 1, j]
        energy, coefficients = eigh(projected[: j + 1, : j + 1], subset_by_index=(0, 0))
        state = v[:, : j + 1] @ coefficients[:, 0]
        residual = av[:, : j + 1] @ coefficients[:, 0] - energy[0] * state
        norm = np.linalg.norm(residual)
        if norm <= tolerance or j + 1 == width:
            return state
        if accept is not None and (j + 1) % 8 == 0 and accept(state):
            return state
        denominator = diagonal - energy[0]
        floor = max(1e-8, 0.01 * norm)
        signs = np.where(denominator >= 0, 1.0, -1.0)
        correction = -residual / (signs * np.maximum(abs(denominator), floor))
        basis = v[:, : j + 1]
        for _ in range(2):
            correction -= basis @ (basis.T @ correction)
        length = np.linalg.norm(correction)
        if length <= 1e-12:
            return state
        v[:, j + 1] = correction / length
    raise RuntimeError("Empty local search space")


def solve_contracted_matrix_dmrg(
    hamiltonian,
    initial,
    dimensions,
    *,
    objective=None,
    square_shifted=False,
    maximum_bond=16,
    max_sweeps=5,
    local_actions=48,
    local_tolerance=1e-6,
    residual_tolerance=0.1,
    check_during_sweep=False,
):
    """Optimize a three-site MPS using the supplied matrix for local actions.

    The optional objective may be a shifted or squared Hamiltonian. The
    returned residual always uses the original Hamiltonian. Both matrices and
    the starting vector use the same product order. With square_shifted,
    objective is the shifted matrix and the square is applied implicitly.
    With check_during_sweep the solver can stop during a local search when
    both outer ranks are unrestricted and the physical residual qualifies.
    """
    if len(dimensions) != 3 or min(dimensions) < 2:
        raise ValueError("Three nontrivial modal factors are required")
    if (
        min(maximum_bond, max_sweeps, local_actions) < 1
        or min(local_tolerance, residual_tolerance) <= 0
    ):
        raise ValueError("Positive DMRG budgets and tolerances are required")
    h = np.asarray(hamiltonian, dtype=float)
    matrix = h if objective is None else np.asarray(objective, dtype=float)
    d0, d1, d2 = dimensions
    size = d0 * d1 * d2
    x = np.asarray(initial, dtype=float).reshape(-1).copy()
    if h.shape != (size, size) or matrix.shape != h.shape or len(x) != size:
        raise ValueError("Matrix and coefficient dimensions differ from the modal basis")
    norm = np.linalg.norm(x)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("A finite nonzero starting state is required")
    x /= norm
    if square_shifted:
        if objective is None:
            raise ValueError("The shifted Hamiltonian is required")
        diagonal_sq = np.einsum("ij,ij->i", matrix, matrix)
        diagonal_left = diagonal_sq.reshape(d0 * d1, d2)
        diagonal_right = diagonal_sq.reshape(d0, d1 * d2)
    else:
        middle_left = matrix.reshape(d0 * d1, d2, d0 * d1, d2)
        first_blocks = middle_left[np.arange(d0 * d1), :, np.arange(d0 * d1), :]
        middle_right = matrix.reshape(d0, d1 * d2, d0, d1 * d2)
        second_blocks = middle_right[:, np.arange(d1 * d2), :, np.arange(d1 * d2)]

    def apply(vector):
        image = matrix @ vector
        return matrix @ image if square_shifted else image

    def measure(vector):
        image = h @ vector
        energy = float(vector @ image)
        return energy, float(np.linalg.norm(image - energy * vector))

    test_local = check_during_sweep and maximum_bond >= max(d0, d2)
    largest_bond = 0
    for sweep in range(1, max_sweeps + 1):
        _, _, right = np.linalg.svd(x.reshape(d0 * d1, d2), full_matrices=False)
        right = right[:maximum_bond]
        rb = len(right)
        largest_bond = max(largest_bond, rb)
        diagonal = (
            diagonal_left @ (right**2).T
            if square_shifted
            else np.einsum("uij,ri,rj->ur", first_blocks, right, right, optimize=True)
        )

        def left_action(state):
            vector = (state.reshape(d0 * d1, rb) @ right).ravel()
            return (apply(vector).reshape(d0 * d1, d2) @ right.T).ravel()

        current = x.reshape(d0 * d1, d2) @ right.T

        def embed_left(state):
            return (state.reshape(d0 * d1, rb) @ right).ravel()

        def accept_left(state):
            return measure(embed_left(state))[1] <= residual_tolerance

        local = _lowest(
            left_action,
            diagonal.ravel(),
            current.ravel(),
            local_actions,
            local_tolerance,
            accept_left if test_local else None,
        )
        x = embed_left(local)
        if test_local:
            x /= np.linalg.norm(x)
            energy, residual = measure(x)
            if residual <= residual_tolerance:
                largest_bond = max(largest_bond, min(maximum_bond, d0))
                break
        left, _, _ = np.linalg.svd(x.reshape(d0, d1 * d2), full_matrices=False)
        left = left[:, :maximum_bond]
        lb = left.shape[1]
        largest_bond = max(largest_bond, lb)
        diagonal = (
            (left**2).T @ diagonal_right
            if square_shifted
            else np.einsum("uij,ir,jr->ru", second_blocks, left, left, optimize=True)
        )

        def right_action(state):
            vector = (left @ state.reshape(lb, d1 * d2)).ravel()
            return (left.T @ apply(vector).reshape(d0, d1 * d2)).ravel()

        current = left.T @ x.reshape(d0, d1 * d2)

        def accept_right(state):
            return measure((left @ state.reshape(lb, d1 * d2)).ravel())[1] <= residual_tolerance

        local = _lowest(
            right_action,
            diagonal.ravel(),
            current.ravel(),
            local_actions,
            local_tolerance,
            accept_right if test_local else None,
        )
        x = (left @ local.reshape(lb, d1 * d2)).ravel()
        # Retain an MPS obeying the same cap at both cuts.
        u, s, vh = np.linalg.svd(x.reshape(d0 * d1, d2), full_matrices=False)
        cap = min(maximum_bond, len(s))
        x = ((u[:, :cap] * s[:cap]) @ vh[:cap]).ravel()
        x /= np.linalg.norm(x)
        energy, residual = measure(x)
        if residual <= residual_tolerance:
            break
    return ContractedDMRGResult(x, sweep, energy, residual, largest_bond)


def _symmetric_inverse(matrix, shift_cm, *, dtype=float, indices=None):
    """Factor a symmetric shifted matrix once and return its inverse action."""
    if indices is None:
        shifted = np.array(matrix, dtype=dtype, order="F", copy=True)
        diagonal = matrix.diagonal()
    else:
        shifted = np.empty((len(indices), len(indices)), dtype=dtype, order="F")
        for column, index in enumerate(indices):
            shifted[:, column] = matrix[index, indices]
        diagonal = matrix[indices, indices]
    shifted.flat[:: len(shifted) + 1] = diagonal - shift_cm
    return _factor_shifted(shifted)


def _factor_shifted(shifted):
    """Factor a Fortran-ordered shifted matrix in place."""
    from scipy.linalg.lapack import get_lapack_funcs

    try:
        factor, solve, workspace = get_lapack_funcs(("sytrf", "sytrs", "sytrf_lwork"), (shifted,))
    except ValueError:
        from scipy.linalg import lu_factor, lu_solve

        factors, pivots = lu_factor(shifted, overwrite_a=True)
        if np.any(factors.diagonal() == 0):
            raise np.linalg.LinAlgError("Singular shifted Hamiltonian")

        def inverse(vector):
            return lu_solve((factors, pivots), np.asarray(vector, dtype=shifted.dtype))

        return inverse
    size, info = workspace(len(shifted), lower=1)
    if info:
        raise np.linalg.LinAlgError(f"Shifted factorization workspace error {info}")
    factors, pivots, info = factor(shifted, lower=1, lwork=int(size), overwrite_a=1)
    if info:
        raise np.linalg.LinAlgError(f"Shifted Hamiltonian factorization error {info}")

    def inverse(vector):
        rhs = np.asarray(vector, dtype=shifted.dtype).reshape(-1, 1)
        answer, info = solve(factors, pivots, rhs, lower=1)
        if info:
            raise np.linalg.LinAlgError(f"Shifted Hamiltonian solve error {info}")
        return answer[:, 0]

    return inverse


def _factor_blocks(matrix, tolerance):
    """Find disconnected groups at a bounded Frobenius-norm threshold."""
    remaining = np.arange(len(matrix))
    groups = []
    # At most n² entries are discarded, each of magnitude at most tolerance/n.
    cutoff = tolerance / len(matrix)
    while remaining.size:
        frontier = [remaining[0]]
        remaining = remaining[1:]
        group = []
        while frontier and remaining.size:
            row = frontier.pop()
            group.append(row)
            neighbors = np.abs(matrix[row, remaining]) > cutoff
            frontier.extend(remaining[neighbors])
            remaining = remaining[~neighbors]
        groups.append(np.sort(group + frontier))
    return groups


def _approximate_symmetric_inverse(matrix, shift, precision, block_tolerance):
    dtype = np.float32 if precision == "mixed" else np.float64
    groups = _factor_blocks(matrix, block_tolerance) if block_tolerance else ()
    if len(groups) <= 1:
        return _symmetric_inverse(matrix, shift, dtype=dtype)

    factors = [
        (indices, _symmetric_inverse(matrix, shift, dtype=dtype, indices=indices))
        for indices in groups
    ]

    def inverse(vector):
        result = np.empty(len(vector))
        for indices, solve in factors:
            result[indices] = solve(vector[indices])
        return result

    return inverse


def solve_shift_invert_contracted_dmrg(
    hamiltonian,
    initial,
    dimensions,
    shift_cm,
    *,
    maximum_bond=16,
    max_sweeps=5,
    residual_tolerance=0.1,
    local_tolerance=1e-8,
    factor_precision="double",
    block_tolerance=0.0,
):
    """Target the nearest interior root in two-site MPS subspaces.

    Factor the shifted effective Hamiltonian for each local subspace.
    A square exterior isometry allows an exact reuse of the primitive
    factorization. At an unrestricted bond the local space is the whole
    contracted product space, so this case gives no compression benefit.

    Mixed precision factors in float32 and checks the Ritz vector in float64.
    A positive block tolerance allows primitive factorization by connected
    blocks with a bounded Frobenius norm for the interblock coupling. Both
    options use the original Hamiltonian for residuals and fall back to the
    full double-precision factor if the accelerated update fails its check.
    """
    from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigsh

    if len(dimensions) != 3 or min(dimensions) < 2:
        raise ValueError("Three nontrivial modal factors are required")
    if min(maximum_bond, max_sweeps) < 1 or min(local_tolerance, residual_tolerance) <= 0:
        raise ValueError("Positive DMRG budgets and tolerances are required")
    if not np.isfinite(shift_cm) or np.iscomplexobj(hamiltonian) or np.iscomplexobj(initial):
        raise ValueError("A finite shift and a real Hamiltonian and starting state are required")
    if factor_precision not in ("double", "mixed"):
        raise ValueError("Factor precision must be double or mixed")
    if not np.isfinite(block_tolerance) or block_tolerance < 0:
        raise ValueError("Block tolerance must be finite and nonnegative")
    h = np.asarray(hamiltonian, dtype=float)
    d0, d1, d2 = dimensions
    size = d0 * d1 * d2
    x = np.asarray(initial, dtype=float).reshape(-1).copy()
    if h.shape != (size, size) or len(x) != size:
        raise ValueError("Matrix and coefficient dimensions differ from the modal basis")
    norm = np.linalg.norm(x)
    if not np.isfinite(norm) or norm == 0.0:
        raise ValueError("A finite nonzero starting state is required")
    x /= norm
    primitive = None
    approximate_primitive = None

    def local_update(seed, embed, restrict, projected):
        nonlocal primitive, approximate_primitive
        unrestricted = len(seed) == size
        matrix = h if unrestricted else projected()

        def ritz(inverse, start, count=1):
            def action(vector):
                if unrestricted:
                    return restrict(inverse(embed(vector)))
                return inverse(vector)

            op = LinearOperator((len(seed), len(seed)), matvec=action, dtype=float)
            values, vectors = eigsh(
                op, k=count, which="LM", v0=start, ncv=min(12, len(seed)),
                tol=local_tolerance, maxiter=200,
            )
            order = np.argsort(abs(values))[::-1]
            return vectors[:, order[0]], values[order]

        split_tolerance = block_tolerance if unrestricted else 0.0
        if factor_precision == "mixed" or split_tolerance:
            # Give disconnected sectors a starting component even when the
            # supplied state has support in only one sector.
            noise = np.random.default_rng(0).standard_normal(len(seed))
            seed = seed + (1e-3 * np.linalg.norm(seed) / np.linalg.norm(noise)) * noise
            try:
                inverse = approximate_primitive if unrestricted else None
                if inverse is None:
                    inverse = _approximate_symmetric_inverse(
                        matrix, shift_cm, factor_precision, split_tolerance
                    )
                    if unrestricted:
                        approximate_primitive = inverse
                vector, values = ritz(inverse, seed, count=2)
                separation = np.diff(np.abs(1.0 / values))[0]
                physical = embed(vector) if unrestricted else vector
                image = matrix @ physical
                correction = (physical @ image) * physical - image
                physical += inverse(correction)
                physical /= np.linalg.norm(physical)
                image = matrix @ physical
                residual = np.linalg.norm(image - (physical @ image) * physical)
                if residual <= residual_tolerance and separation > 2 * (residual + split_tolerance):
                    return physical if unrestricted else embed(physical)
            except (np.linalg.LinAlgError, ArpackNoConvergence):
                pass
            if unrestricted:
                approximate_primitive = None
                inverse = None

        if unrestricted:
            if primitive is None:
                primitive = _symmetric_inverse(matrix, shift_cm)
            inverse = primitive
        else:
            inverse = _symmetric_inverse(matrix, shift_cm)
        vector, _ = ritz(inverse, seed)
        return embed(vector)

    def measure(vector):
        vector /= np.linalg.norm(vector)
        image = h @ vector
        energy = float(vector @ image)
        return energy, float(np.linalg.norm(image - energy * vector))

    largest_bond = 0
    for sweep in range(1, max_sweeps + 1):
        _, _, right = np.linalg.svd(x.reshape(d0 * d1, d2), full_matrices=False)
        right = right[:maximum_bond]
        rb = len(right)
        largest_bond = max(largest_bond, rb)

        def embed_left(vector):
            return (vector.reshape(d0 * d1, rb) @ right).ravel()

        def restrict_left(vector):
            return (vector.reshape(d0 * d1, d2) @ right.T).ravel()

        def project_left():
            blocks = h.reshape(d0 * d1, d2, d0 * d1, d2)
            return np.einsum("aibj,ri,sj->arbs", blocks, right, right, optimize=True).reshape(
                d0 * d1 * rb, -1
            )

        x = local_update(restrict_left(x), embed_left, restrict_left, project_left)
        if maximum_bond >= d0:
            energy, residual = measure(x)
            if residual <= residual_tolerance:
                largest_bond = max(largest_bond, d0)
                break

        left, _, _ = np.linalg.svd(x.reshape(d0, d1 * d2), full_matrices=False)
        left = left[:, :maximum_bond]
        lb = left.shape[1]
        largest_bond = max(largest_bond, lb)

        def embed_right(vector):
            return (left @ vector.reshape(lb, d1 * d2)).ravel()

        def restrict_right(vector):
            return (left.T @ vector.reshape(d0, d1 * d2)).ravel()

        def project_right():
            blocks = h.reshape(d0, d1 * d2, d0, d1 * d2)
            return np.einsum("aibj,ar,bs->risj", blocks, left, left, optimize=True).reshape(
                lb * d1 * d2, -1
            )

        x = local_update(restrict_right(x), embed_right, restrict_right, project_right)
        u, s, vh = np.linalg.svd(x.reshape(d0 * d1, d2), full_matrices=False)
        cap = min(maximum_bond, len(s))
        x = ((u[:, :cap] * s[:cap]) @ vh[:cap]).ravel()
        energy, residual = measure(x)
        if residual <= residual_tolerance:
            break
    return ContractedDMRGResult(x, sweep, energy, residual, largest_bond)


def _one_site_projection(hamiltonian, dimensions, isometry, left, shift, dtype):
    """Project one site in slabs without forming a full transformed matrix."""
    a, b = dimensions
    rank = isometry.shape[1]
    size = (a if left else b) * rank
    projected = np.empty((size, size), dtype=dtype, order="F")
    if left:
        blocks = hamiltonian.reshape(a, b, a, b)
        for i in range(a):
            start = i * rank
            work = blocks[i].reshape(b * a, b) @ isometry
            slab = (isometry.T @ work.reshape(b, size)).T
            slab[start:start + rank].flat[::rank + 1] -= shift
            projected[:, start:start + rank] = slab
    else:
        blocks = hamiltonian.reshape(a, b, a, b)
        # Tile the physical rows as well as the bond to bound scratch memory.
        for reduced in range(rank):
            for start in range(0, b, 128):
                stop = min(start + 128, b)
                width = stop - start
                first = reduced * b + start
                work = np.einsum(
                    "i,ijkl->jkl", isometry[:, reduced], blocks[:, start:stop]
                )
                slab = np.einsum(
                    "ilj,lk->ikj", work, isometry, optimize=True
                ).reshape(width, size)
                slab[:, first:first + width].flat[::width + 1] -= shift
                projected[:, first:first + width] = slab.T
    return projected


def solve_one_site_contracted_dmrg(
    hamiltonian,
    initial,
    dimensions,
    shift_cm,
    *,
    maximum_bond,
    max_sweeps=4,
    residual_tolerance=0.1,
    factor_precision="mixed",
):
    """Optimize a strictly compressed two-site MPS with one-site updates.

    Each physical site can group several primitive factors. The bond cap
    must be smaller than both grouped dimensions. Only projected one-site
    matrices are factored, and convergence uses the original Hamiltonian.
    """
    from scipy.sparse.linalg import LinearOperator, eigsh

    from .block_mpo import SparseBlockMPO

    if len(dimensions) != 2 or not 1 <= maximum_bond < min(dimensions):
        raise ValueError("The bond cap must strictly compress both one-site updates")
    if max_sweeps < 1 or not np.isfinite(residual_tolerance) or residual_tolerance <= 0:
        raise ValueError("Positive sweep and residual budgets are required")
    if factor_precision not in ("double", "mixed"):
        raise ValueError("Factor precision must be double or mixed")
    if not np.isfinite(shift_cm) or np.iscomplexobj(hamiltonian) or np.iscomplexobj(initial):
        raise ValueError("A finite shift and a real Hamiltonian and starting state are required")
    mpo = isinstance(hamiltonian, SparseBlockMPO)
    if mpo and tuple(dimensions) != hamiltonian.dimensions:
        raise ValueError("MPO site dimensions differ from the requested basis")
    h = hamiltonian if mpo else np.asarray(hamiltonian, dtype=float)
    a, b = dimensions
    x = np.asarray(initial, dtype=float).reshape(a, b).copy()
    if h.shape != (a * b, a * b):
        raise ValueError("Matrix and coefficient dimensions differ from the modal basis")
    norm = np.linalg.norm(x)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("A finite nonzero starting state is required")
    x /= norm
    dtype = np.float32 if factor_precision == "mixed" else np.float64
    rng = np.random.default_rng(0)
    for sweep in range(1, max_sweeps + 1):
        for left in (False, True):
            u, _, vh = np.linalg.svd(x, full_matrices=False)
            isometry = vh[:maximum_bond].T if left else u[:, :maximum_bond]
            current = (x @ isometry if left else isometry.T @ x).ravel()
            matrix = (
                h.project_one_site(isometry, left, shift_cm, dtype)
                if mpo else _one_site_projection(h, dimensions, isometry, left, shift_cm, dtype)
            )
            inverse = _factor_shifted(matrix)
            operator = LinearOperator(matrix.shape, matvec=inverse, dtype=float)
            _, vectors = eigsh(
                operator, k=1, which="LM", ncv=min(12, len(current)),
                v0=current + 1e-5 * rng.standard_normal(len(current)), tol=1e-8,
            )
            del operator, inverse, matrix
            local = vectors[:, 0]
            if left:
                x = local.reshape(a, maximum_bond) @ isometry.T
            else:
                x = isometry @ local.reshape(maximum_bond, b)
            coeff = x.ravel()
            coeff /= np.linalg.norm(coeff)
            image = h @ coeff
            energy = float(coeff @ image)
            residual = float(np.linalg.norm(image - energy * coeff))
            if residual <= residual_tolerance:
                return ContractedDMRGResult(coeff, sweep, energy, residual, maximum_bond)
    return ContractedDMRGResult(coeff, sweep, energy, residual, maximum_bond)
