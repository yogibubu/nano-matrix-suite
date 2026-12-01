"""State-averaged multiconfigurational contraction of a few modal factors.

The variational objective is the weighted sum of selected CI eigenvalues in
an optimized tensor-product subspace. Its gradients differentiate the actual
projected many-mode Hamiltonian, including LAM--SAM coupling; this is not a
mean-field VSCF substitution. The primitive Hamiltonian and property matrices
are shared with the downstream selected solver.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from functools import reduce

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize, root
from scipy.sparse import issparse
from scipy.sparse import eye as sparse_eye
from scipy.sparse.linalg import eigsh

from .basis import ContractedModeBasis
from .operators import ProductOperator
from .symmetry import ProductSymmetry, block_eigh


@dataclass(frozen=True)
class ModalMCSCFSettings:
    maximum_iterations: int = 500
    gradient_tolerance_cm: float = 1e-6
    optimizer: str = "bfgs"  # bfgs, lbfgs
    memory: int = 20
    require_convergence: bool = True

    def validate(self):
        if self.maximum_iterations < 1:
            raise ValueError("positive iteration count required")
        if self.gradient_tolerance_cm < 0:
            raise ValueError("gradient tolerance must be nonnegative")
        if self.optimizer not in ("bfgs", "lbfgs") or self.memory < 1:
            raise ValueError("invalid modal optimizer or memory size")


@dataclass(frozen=True)
class ModalMCSCFIteration:
    iteration: int
    weighted_energy_cm: float
    gradient_norm_cm: float
    step: float


@dataclass(frozen=True)
class ModalMCSCFResult:
    modes: tuple[ContractedModeBasis, ...]
    hamiltonian: ProductOperator
    properties: tuple[ProductOperator, ...]
    symmetry: ProductSymmetry | None
    modal_transforms: tuple[np.ndarray, ...]
    target_energies_cm: np.ndarray
    history: tuple[ModalMCSCFIteration, ...]
    converged: bool
    objective_evaluations: int


def _orthonormal(matrix):
    q, r = np.linalg.qr(matrix)
    phase = np.diag(r)
    phase = np.where(abs(phase) == 0, 1, phase / np.maximum(abs(phase), 1e-300))
    return q * phase


def _kron(matrices):
    return reduce(np.kron, matrices)


def _projected(h, transforms, roots):
    transform = _kron(transforms)
    reduced = transform.conj().T @ (h @ transform)
    reduced = 0.5 * (reduced + reduced.conj().T)
    values, vectors = eigh(reduced, subset_by_index=(0, max(roots)), check_finite=False)
    return values[list(roots)], vectors[:, roots]


def _symmetry_mask(symmetry, mode, initial_columns):
    if symmetry is None:
        return None
    table = np.asarray(symmetry.modal_characters[mode])
    return np.all(
        table[:, None, :] == table[np.asarray(initial_columns, dtype=int)][None, :, :], axis=-1
    )


def _gradient(h, transforms, vectors, roots, weights, masks):
    dimensions = tuple(u.shape[0] for u in transforms)
    active = tuple(u.shape[1] for u in transforms)
    full_transform = _kron(transforms)
    gradients = [np.zeros_like(u, dtype=complex) for u in transforms]
    for k in range(len(roots)):
        c = vectors[:, k]
        hp = (h @ (full_transform @ c)).reshape(dimensions)
        c = c.reshape(active)
        for mode, u in enumerate(transforms):
            others = [v for i, v in enumerate(transforms) if i != mode]
            w = _kron(others)
            hmode = np.moveaxis(hp, mode, 0).reshape(u.shape[0], -1)
            cmode = np.moveaxis(c, mode, 0).reshape(u.shape[1], -1)
            gradients[mode] += 2 * weights[k] * hmode @ w.conj() @ cmode.conj().T
    for i, (u, g, mask) in enumerate(zip(transforms, gradients, masks)):
        g -= u @ (u.conj().T @ g)
        if mask is not None:
            g *= mask
        gradients[i] = g
    return gradients


def _lowest_roots(h, count):
    dimension = h.shape[0]
    if not issparse(h) or count >= dimension - 1:
        matrix = h.toarray() if issparse(h) else h
        return eigh(matrix, subset_by_index=(0, count - 1), check_finite=False)
    start = np.ones(dimension, dtype=h.dtype) / np.sqrt(dimension)
    values, vectors = eigsh(h, k=count, which="SA", tol=1e-11, v0=start)
    order = np.argsort(values)
    return values[order], vectors[:, order]


def _fix_phases(vectors):
    for j in range(vectors.shape[1]):
        column = vectors[:, j]
        pivot = column[np.argmax(abs(column))]
        if abs(pivot):
            vectors[:, j] *= pivot.conjugate() / abs(pivot)
    return vectors


def _natural_chart(h, dims, sizes, roots, weights, symmetry):
    """Start from state-averaged natural modals of the exact small block."""
    full_values, vectors = _lowest_roots(h, max(roots) + 1)
    chart = natural_modal_chart_from_states(vectors[:, roots], dims, sizes,
                                            weights=weights, symmetry=symmetry)
    reference_energy = float(np.dot(weights, full_values[list(roots)]))
    return (*chart, reference_energy)


def natural_modal_chart_from_states(vectors, dims, sizes, *, weights, symmetry=None,
                                    occupations=None):
    """Existing MCSCF density contraction on saved full or pruned CI roots.

    Pruned spectator groups give the identical partial trace as zero-padding
    the full tensor. Only the representation of the supplied roots changes;
    no Hamiltonian or new electronic field is fitted here.
    """
    vectors = np.asarray(vectors)
    dims, sizes = tuple(dims), tuple(sizes)
    weights = np.asarray(weights, dtype=float)
    if (vectors.ndim != 2 or not np.all(np.isfinite(vectors))
            or len(dims) != len(sizes) or not dims
            or any(not 1 <= s <= d for d,s in zip(dims,sizes))
            or weights.shape != (vectors.shape[1],) or np.any(weights < 0)
            or not np.all(np.isfinite(weights)) or weights.sum() <= 0):
        raise ValueError("finite saved roots, compatible dimensions and weights required")
    weights = weights/weights.sum()
    rows = None if occupations is None else np.asarray(occupations)
    if rows is None:
        if len(vectors) != np.prod(dims):
            raise ValueError("full product coefficient dimensions differ")
    elif (rows.shape != (len(vectors),len(dims)) or rows.dtype.kind not in 'iu'
          or np.any(rows < 0) or np.any(rows >= np.array(dims))
          or len(np.unique(rows,axis=0)) != len(rows)):
        raise ValueError("unique bounded saved product occupations required")
    transforms = []
    complements = []
    allowed = []
    for mode, (dimension, size) in enumerate(zip(dims, sizes)):
        density = np.zeros((dimension, dimension), dtype=complex)
        spectators = None
        if rows is not None:
            _, spectators = np.unique(np.delete(rows,mode,axis=1),axis=0,return_inverse=True)
        for state_index, weight in enumerate(weights):
            if rows is None:
                tensor = np.moveaxis(vectors[:, state_index].reshape(dims), mode, 0)
                flat = tensor.reshape(dimension, -1)
            else:
                flat = np.zeros((dimension,int(spectators.max())+1),dtype=vectors.dtype)
                flat[rows[:,mode],spectators] = vectors[:,state_index]
            density += weight * (flat @ flat.conj().T)
        density = 0.5 * (density + density.conj().T)
        if symmetry is None:
            _, columns = eigh(density, check_finite=False)
            columns = _fix_phases(columns[:, ::-1].copy())
            transforms.append(columns[:, :size])
            complements.append(columns[:, size:])
            allowed.append(np.ones((dimension - size, size), dtype=bool))
            continue
        table = np.asarray(symmetry.modal_characters[mode])
        groups = {
            tuple(label): np.flatnonzero(np.all(table == label, axis=1))
            for label in {tuple(row) for row in table}
        }
        reservoirs = {}
        for label, sector_rows in groups.items():
            _, sector = eigh(density[np.ix_(sector_rows, sector_rows)], check_finite=False)
            block = np.zeros((dimension, len(sector_rows)), dtype=complex)
            block[sector_rows] = _fix_phases(sector[:, ::-1].copy())
            reservoirs[label] = list(block.T)
        chosen = []
        for label in map(tuple, table[:size]):
            chosen.append(reservoirs[label].pop(0))
        remaining = []
        other_labels = []
        for label in sorted(reservoirs):
            remaining.extend(reservoirs[label])
            other_labels.extend([label] * len(reservoirs[label]))
        transforms.append(np.column_stack(chosen))
        complements.append(
            np.column_stack(remaining) if remaining else np.zeros((dimension, 0), dtype=complex)
        )
        allowed.append(
            np.asarray(
                [[a == b for b in map(tuple, table[:size])] for a in other_labels], dtype=bool
            ).reshape(dimension - size, size)
        )
    return tuple(transforms), tuple(complements), tuple(allowed)


def _modal_gradient_norm(h, transforms, roots, weights, masks):
    values, vectors = _projected(h, transforms, roots)
    gradients = _gradient(h, transforms, vectors, roots, weights, masks)
    return (
        float(np.dot(weights, values)),
        float(np.sqrt(sum(np.vdot(g, g).real for g in gradients))),
        gradients,
    )


def _chart_optimize(
    h, starts, complements, allowed, roots, weights, masks, settings, reference_energy
):
    shapes = tuple((v.shape[1], u.shape[1]) for u, v in zip(starts, complements))
    positions = tuple(np.flatnonzero(mask.ravel()) for mask in allowed)
    counts = tuple(len(p) for p in positions)
    total = sum(counts)
    if not total:
        energy, norm, _ = _modal_gradient_norm(h, starts, roots, weights, masks)
        return (
            starts,
            (ModalMCSCFIteration(0, energy + reference_energy, norm, 0.0),),
            norm <= settings.gradient_tolerance_cm,
            1,
        )

    cache = {}
    evaluations = 0

    def evaluate(x):
        nonlocal evaluations
        if "x" in cache and np.array_equal(x, cache["x"]):
            return cache["energy"], cache["jac"]
        evaluations += 1
        transforms = []
        factors = []
        offset = 0
        for u, v, shape, position, count in zip(starts, complements, shapes, positions, counts):
            if not count:
                transforms.append(u)
                factors.append(np.eye(u.shape[1]))
                continue
            z = np.zeros(shape, dtype=complex)
            z.ravel()[position] = (
                x[offset : offset + count] + 1j * x[total + offset : total + offset + count]
            )
            offset += count
            frame = u + v @ z
            metric = np.eye(u.shape[1]) + z.conj().T @ z
            eigenvalues, eigenvectors = eigh(metric, check_finite=False)
            factor = (eigenvectors / np.sqrt(eigenvalues)) @ eigenvectors.conj().T
            transforms.append(frame @ factor)
            factors.append(factor)
        energy, norm, gradients = _modal_gradient_norm(h, tuple(transforms), roots, weights, masks)
        coordinates = []
        for v, g, factor, position, count in zip(
            complements, gradients, factors, positions, counts
        ):
            if count:
                coordinates.append((v.conj().T @ g @ factor).ravel()[position])
        gradient = np.concatenate(coordinates)
        jac = np.r_[gradient.real, gradient.imag]
        cache.update(x=x.copy(), energy=energy, jac=jac, norm=norm, transforms=tuple(transforms))
        return energy, jac

    x = np.zeros(2 * total)
    evaluate(x)
    history = [ModalMCSCFIteration(0, cache["energy"] + reference_energy, cache["norm"], 0.0)]
    if cache["norm"] <= settings.gradient_tolerance_cm:
        return cache["transforms"], tuple(history), True, evaluations
    if cache["norm"] < 0.01:
        first_energy = cache["energy"]
        correction = root(
            lambda point: evaluate(point)[1],
            x,
            method="krylov",
            options=dict(
                maxiter=min(10, settings.maximum_iterations),
                fatol=max(settings.gradient_tolerance_cm / np.sqrt(2 * total), 1e-12),
            ),
        )
        evaluate(correction.x)
        if (
            cache["energy"] <= first_energy + 1e-7
            and cache["norm"] <= settings.gradient_tolerance_cm
        ):
            history.append(
                ModalMCSCFIteration(
                    1,
                    cache["energy"] + reference_energy,
                    cache["norm"],
                    float(np.linalg.norm(correction.x)),
                )
            )
            return cache["transforms"], tuple(history), True, evaluations
        x = correction.x if cache["energy"] < first_energy else np.zeros(2 * total)
        evaluate(x)
    previous = x.copy()

    def record(current):
        nonlocal previous
        evaluate(current)
        history.append(
            ModalMCSCFIteration(
                len(history),
                cache["energy"] + reference_energy,
                cache["norm"],
                float(np.linalg.norm(current - previous)),
            )
        )
        previous = current.copy()

    method = "BFGS" if settings.optimizer == "bfgs" else "L-BFGS-B"
    bfgs_limit = max(1, int(0.8 * settings.maximum_iterations))
    options = dict(maxiter=bfgs_limit, gtol=max(settings.gradient_tolerance_cm * 0.5, 1e-12))
    if method == "BFGS":
        options["norm"] = 2
    else:
        options.update(maxcor=settings.memory, ftol=0.0, maxls=30)
    result = minimize(evaluate, x, jac=True, method=method, callback=record, options=options)
    evaluate(result.x)
    if not np.array_equal(result.x, previous):
        record(result.x)
    if (
        cache["norm"] > settings.gradient_tolerance_cm
        and len(history) - 1 < settings.maximum_iterations
    ):
        best_x = result.x.copy()
        best_energy = cache["energy"]
        remaining = min(100, settings.maximum_iterations - (len(history) - 1))
        correction = root(
            lambda point: evaluate(point)[1],
            best_x,
            method="krylov",
            options=dict(
                maxiter=remaining,
                fatol=max(settings.gradient_tolerance_cm / np.sqrt(2 * total), 1e-12),
            ),
        )
        evaluate(correction.x)
        if cache["energy"] <= best_energy + 1e-9 and cache["norm"] < history[-1].gradient_norm_cm:
            record(correction.x)
        else:
            evaluate(best_x)
    if cache["norm"] > settings.gradient_tolerance_cm and 2 * total <= 600:
        best_x = cache["x"].copy()
        best_energy = cache["energy"]
        correction = root(
            lambda point: evaluate(point)[1],
            best_x,
            method="hybr",
            options=dict(xtol=1e-10, eps=1e-8, maxfev=12 * (2 * total + 1)),
        )
        evaluate(correction.x)
        if cache["energy"] <= best_energy + 1e-7 and cache["norm"] < history[-1].gradient_norm_cm:
            record(correction.x)
        else:
            evaluate(best_x)
    return (
        cache["transforms"],
        tuple(history),
        cache["norm"] <= settings.gradient_tolerance_cm,
        evaluations,
    )


def _canonical_mode(mode, u, symmetry, axis):
    h1 = u.conj().T @ mode.operators["h1d_cm"] @ u
    h1 = 0.5 * (h1 + h1.conj().T)
    if symmetry is None:
        values, rotate = np.linalg.eigh(h1)
        labels = None
    else:
        table = symmetry.modal_characters[axis]
        labels = tuple(table[i] for i in range(u.shape[1]))
        values, rotate, labels = block_eigh(h1, labels)
    u = u @ rotate
    operators = {name: (u.conj().T @ matrix @ u) for name, matrix in mode.operators.items()}
    operators["identity"] = np.eye(u.shape[1])
    operators["h1d_cm"] = np.diag(values)
    contracted = ContractedModeBasis(
        mode.label,
        "mcscf-" + mode.basis_kind,
        np.real(values),
        u.shape[1],
        u.shape[1],
        mode.primitive_dimension,
        operators,
        dict(mode.metadata, mcscf_contracted=True),
    )
    return contracted, u, labels


def state_averaged_mcscf(
    hamiltonian: ProductOperator,
    active_dimensions: tuple[int, ...],
    *,
    target_root_indices: tuple[int, ...] | None = None,
    target_energy_interval_cm: tuple[float, float] | None = None,
    root_weights: tuple[float, ...] | None = None,
    properties: tuple[ProductOperator, ...] = (),
    symmetry: ProductSymmetry | None = None,
    settings: ModalMCSCFSettings = ModalMCSCFSettings(),
) -> ModalMCSCFResult:
    """Optimize common modals against CI roots in a selected energy window.

    The objective is the weighted sum of the selected variational root
    energies. All original Hamiltonian terms enter its exact modal gradient.
    Symmetry constraints reuse saved modal characters; no point group or
    molecular coordinates are reanalysed. The contracted factors can be used
    unchanged by the grouped PDVCI driver.
    """
    settings.validate()
    modes = hamiltonian.modes
    if len(modes) < 2 or len(active_dimensions) != len(modes):
        raise ValueError("two or more modal factors and one active dimension per mode required")
    dims = tuple(mode.dimension for mode in modes)
    if any(
        isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1 or n > d
        for n, d in zip(active_dimensions, dims)
    ):
        raise ValueError("invalid active modal dimensions")
    sizes = tuple(int(n) for n in active_dimensions)
    if target_root_indices is not None and target_energy_interval_cm is not None:
        raise ValueError("choose root indices or an energy interval")
    if target_root_indices is None and target_energy_interval_cm is None:
        raise ValueError("target roots or target energy interval required")
    if target_root_indices is not None:
        roots = tuple(target_root_indices)
        if (
            not roots
            or any(
                isinstance(i, bool) or not isinstance(i, (int, np.integer)) or i < 0 for i in roots
            )
            or tuple(sorted(set(roots))) != roots
        ):
            raise ValueError("target root indices must be unique nonnegative and ordered")
    else:
        low, high = target_energy_interval_cm
        if not np.isfinite(low) or np.isnan(high) or high <= low:
            raise ValueError("invalid target energy interval")
        roots = ()
    if any("h1d_cm" not in mode.operators for mode in modes):
        raise ValueError("each mode needs a saved one-dimensional Hamiltonian")
    if any(
        len(op.modes) != len(modes) or any(a is not b for a, b in zip(op.modes, modes))
        for op in properties
    ):
        raise ValueError("Hamiltonian and properties must share the same modal bases")
    states = tuple(product(*(range(d) for d in dims)))
    h = hamiltonian.sparse_matrix(states)
    from .operators import _validate_hamiltonian
    _validate_hamiltonian(h)
    if symmetry is not None:
        labels = symmetry.labels(states)
        h, _ = symmetry.project(h, labels)
    # Small, strongly coupled LAM/SAM blocks are often effectively dense.
    # Dense BLAS is faster than repeated CSR times a block of modal vectors.
    if h.shape[0] <= 1500 and h.nnz > 0.35 * h.shape[0] ** 2:
        h = h.toarray()
    if target_root_indices is None:
        initial = tuple(np.eye(d, s, dtype=complex) for d, s in zip(dims, sizes))
        values, _ = _projected(h, initial, tuple(range(np.prod(sizes))))
        relative = values - values[0]
        roots = tuple(int(i) for i in np.flatnonzero((relative >= low) & (relative < high)))
        if not roots:
            raise ValueError("no initial CI roots in the target energy interval")
    if max(roots) >= np.prod(sizes):
        raise ValueError("contracted space has fewer states than requested root")
    weights = (
        np.ones(len(roots)) / len(roots)
        if root_weights is None
        else np.asarray(root_weights, dtype=float)
    )
    if (
        weights.shape != (len(roots),)
        or not np.all(np.isfinite(weights))
        or np.any(weights < 0)
        or sum(weights) <= 0
    ):
        raise ValueError("root weights must be finite, nonnegative and nonzero in total")
    weights = weights / sum(weights)
    masks = tuple(_symmetry_mask(symmetry, i, tuple(range(s))) for i, s in enumerate(sizes))
    if all(d == s for d, s in zip(dims, sizes)):
        transforms = tuple(np.eye(d, dtype=complex) for d in dims)
        energy, norm, _ = _modal_gradient_norm(h, transforms, roots, weights, masks)
        history = (ModalMCSCFIteration(0, energy, norm, 0.0),)
        converged = norm <= settings.gradient_tolerance_cm
        evaluations = 1
    else:
        starts, complements, allowed, reference_energy = _natural_chart(
            h, dims, sizes, roots, weights, symmetry
        )
        identity = sparse_eye(h.shape[0], format="csr") if issparse(h) else np.eye(h.shape[0])
        centered_h = h - reference_energy * identity
        transforms, history, converged, evaluations = _chart_optimize(
            centered_h,
            starts,
            complements,
            allowed,
            roots,
            weights,
            masks,
            settings,
            reference_energy,
        )
    canonical = [
        _canonical_mode(m, u, symmetry, i) for i, (m, u) in enumerate(zip(modes, transforms))
    ]
    new_modes = tuple(row[0] for row in canonical)
    transforms = tuple(row[1] for row in canonical)
    new_symmetry = None
    if symmetry is not None:
        new_symmetry = ProductSymmetry(
            tuple(tuple(row[2]) for row in canonical),
            symmetry.property_characters,
            symmetry.hamiltonian_tolerance_cm,
            symmetry.property_tolerance,
        )

    def rebuild(operator):
        return ProductOperator(new_modes, operator.terms)

    energies = _projected(h, transforms, roots)[0]
    if settings.require_convergence and not converged:
        raise RuntimeError(
            f"modal MC-SCF gradient {history[-1].gradient_norm_cm:.6g} cm-1 "
            f"exceeds tolerance {settings.gradient_tolerance_cm:.6g} cm-1"
        )
    return ModalMCSCFResult(
        new_modes,
        rebuild(hamiltonian),
        tuple(rebuild(op) for op in properties),
        new_symmetry,
        transforms,
        energies,
        tuple(history),
        converged,
        evaluations,
    )
