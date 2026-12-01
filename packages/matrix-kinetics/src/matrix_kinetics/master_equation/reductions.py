"""Matrix-free elimination of intrawell relaxation on thermal well populations.

The zero-frequency Schur complement gives the low-eigenvalue/reservoir
approximation. An optional first resolvent moment retains its frequency
response. No full energy-by-energy matrix or complete relaxation basis is built.
"""

from dataclasses import dataclass
import numpy as np
from scipy.linalg import eig
from scipy.sparse.linalg import LinearOperator, gmres
from scipy.special import logsumexp


@dataclass(frozen=True)
class ProjectedReduction:
    rates_s1: np.ndarray | None
    product_rates_s1: dict[str, np.ndarray] | None
    zero_frequency_rates_s1: np.ndarray
    mass_matrix: np.ndarray
    state_embedding: np.ndarray
    eigenvalues_s1: np.ndarray
    eigen_residual: float
    fast_solve_residual: float
    conservation_relative: float
    valid: bool
    reason: str
    order: int


def low_eigenvalue_reduction(
    equation,
    *,
    order=0,
    rtol=1e-11,
    maximum_iterations=1000,
    approximation_tolerance=0.01,
    maximum_wells=64,
):
    """Eliminate Q=I-ER, with R summing wells and E conditional Boltzmann weights.

    S=R M(E-D^-1 QME), D=QMQ on ker(R), gives the order-zero Schur complement.
    Order one solves (I+RM D^-2 QME) p'=S p. Product fluxes use the same
    resolvent expansion. Residuals test the reconstructed full-state modes;
    qualification does not assert a separately uncomputed spectral gap.
    """
    if (
        order not in (0, 1)
        or isinstance(order, bool)
        or not np.isfinite(rtol)
        or rtol <= 0
        or not np.isfinite(approximation_tolerance)
        or not 0 < approximation_tolerance < 1
        or isinstance(maximum_iterations, bool)
        or not isinstance(maximum_iterations, int)
        or maximum_iterations < 1
    ):
        raise ValueError(
            "order 0/1, positive solve controls and approximation tolerance in (0,1) required"
        )
    blocks = equation.blocks
    w = len(blocks)
    n = equation.size
    if not 0 < w <= maximum_wells:
        raise ValueError("well count exceeds the declared reduced-space budget")
    offsets = np.r_[0, np.cumsum([b.size for b in blocks])]
    embedding = np.zeros((n, w))
    for i, block in enumerate(blocks):
        logs = block.thermal_log_weights(equation.temperature_K)
        embedding[offsets[i] : offsets[i + 1], i] = np.exp(logs - logsumexp(logs))

    def project(x):
        x = np.asarray(x)
        return np.stack([x[offsets[i] : offsets[i + 1]].sum(axis=0) for i in range(w)])

    def contrast(x):
        return x - embedding @ project(x)

    matrix = equation.generator
    diagonal = matrix.diagonal() if hasattr(matrix, "diagonal") else equation.diagonal_rates
    departure = np.maximum(-diagonal, np.finfo(float).tiny)
    gauge = np.array([max(departure[offsets[i] : offsets[i + 1]]) for i in range(w)])

    def fast_action(x):
        x = np.asarray(x).reshape(-1)
        return -contrast(matrix @ contrast(x)) + embedding @ (gauge * project(x))

    fast = LinearOperator((n, n), dtype=float, matvec=fast_action)
    preconditioner = LinearOperator(
        (n, n), dtype=float, matvec=lambda x: np.asarray(x).reshape(-1) / departure
    )
    residuals = []

    def solve(rhs):
        rhs = contrast(rhs)
        if not np.any(rhs):
            residuals.append(0.0)
            return np.zeros(n)
        value, info = gmres(
            fast,
            rhs,
            M=preconditioner,
            rtol=rtol,
            atol=0,
            restart=min(n, 80),
            maxiter=maximum_iterations,
        )
        value = contrast(value)
        residual = np.linalg.norm(fast @ value - rhs) / max(
            np.linalg.norm(rhs), np.finfo(float).tiny
        )
        if info or not np.all(np.isfinite(value)) or residual > max(1e-9, 20 * rtol):
            raise FloatingPointError(
                f"intrawell elimination failed: info={info}, residual={residual:g}"
            )
        residuals.append(float(residual))
        return value

    # Intrawell baths conserve each well population and annihilate its
    # conditional thermal distribution. Use those identities before numerical
    # multiplication: fast collision rates must not contaminate small chemical
    # couplings through cancellation in R M or M E.
    chemical = getattr(equation, "chemical", None)
    projected_matrix = chemical.generator if chemical is not None else matrix
    coupling = contrast(np.column_stack([projected_matrix @ embedding[:, i] for i in range(w)]))
    # fast is -D on the contrast space, so these solves are -D^-1 C and D^-2 C.
    correction = np.column_stack([solve(coupling[:, i]) for i in range(w)])
    static_embedding = embedding + correction
    schur = project(np.column_stack([projected_matrix @ static_embedding[:, i] for i in range(w)]))
    moment = (
        np.column_stack([solve(correction[:, i]) for i in range(w)]) if order else np.zeros((n, w))
    )
    mass = np.eye(w) + project(np.column_stack([projected_matrix @ moment[:, i] for i in range(w)]))
    if not np.isfinite(np.linalg.cond(mass)) or np.linalg.cond(mass) > 1e8:
        raise FloatingPointError("low-eigenvalue mass matrix is ill conditioned")
    rates = np.linalg.solve(mass, schur)
    dynamic_embedding = static_embedding - moment @ rates
    products = {name: row @ dynamic_embedding for name, row in equation.sink_rates.items()}
    values, vectors = eig(rates)
    if np.max(abs(values.imag), initial=0) > 1e-10 * max(1.0, np.max(abs(values), initial=0)):
        raise FloatingPointError("projected chemical eigenvalues are not real")
    values = values.real
    full = dynamic_embedding @ vectors
    errors = []
    scale = max(float(np.max(abs(rates), initial=0)), np.finfo(float).tiny)
    for i in range(w):
        numerator = np.linalg.norm(matrix @ full[:, i] - values[i] * full[:, i])
        denominator = max(abs(values[i]), 1e-12 * scale) * np.linalg.norm(full[:, i])
        errors.append(float(numerator / max(denominator, np.finfo(float).tiny)))
    off = rates.copy()
    np.fill_diagonal(off, 0)
    closure = float(max(abs(rates.sum(axis=0) + sum(products.values(), np.zeros(w)))) / scale)
    residual = max(errors, default=0.0)
    valid = bool(
        residual <= approximation_tolerance
        and closure < 1e-7
        and np.min(off, initial=0) >= -1e-10 * scale
        and all(np.min(row, initial=0) >= -1e-10 * scale for row in products.values())
        and np.max(values, initial=0) <= 1e-10 * max(1.0, scale)
    )
    return ProjectedReduction(
        rates if valid else None,
        products if valid else None,
        schur,
        mass,
        dynamic_embedding,
        np.sort(values)[::-1],
        residual,
        max(residuals, default=0.0),
        closure,
        valid,
        "qualified projected low-frequency approximation"
        if valid
        else "projected approximation fails residual, positivity or conservation; use full population dynamics",
        order,
    )
