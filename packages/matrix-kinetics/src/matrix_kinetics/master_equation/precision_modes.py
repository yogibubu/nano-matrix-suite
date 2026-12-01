"""Selected reversible decay modes from original arbitrary-precision rates.

Block inverse iteration uses sparse positive coefficient lists, diagonally
preconditioned conjugate gradients and a small Rayleigh--Ritz matrix. No dense
state-by-state matrix or promotion of a rounded binary64 generator is used.
"""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class PrecisionModes:
    decay_rates_s1: tuple[str, ...]
    right_vectors: tuple[tuple[str, ...], ...]
    relative_residuals: tuple[str, ...]
    absolute_residuals_s1: tuple[str, ...]
    requested_bits: int
    working_bits: int
    outer_iterations: int
    linear_iterations: int
    states: int
    stored_rate_pairs: int
    subspace_size: int


def reversible_precision_modes(
    graph,
    equilibrium_weights,
    *,
    count=1,
    precision_bits=113,
    shift_s1="1",
    maximum_states=100000,
    subspace_size=None,
    maximum_outer_iterations=100,
    maximum_linear_iterations=None,
    maximum_working_bits=4096,
):
    """Resolve selected slow decay modes with original-rate residual checks.

    ``equilibrium_weights`` are positive unnormalized reversible weights,
    preferably decimal strings like the rate coefficients. Named sinks break
    conservation but preserve the symmetric similarity transform. Returned
    vectors are physical right vectors, one per returned rate. Their overall
    scale/sign is arbitrary. Absolute residuals also bound symmetric spectral
    errors; a near-zero eigenvalue must be interpreted with that bound.
    """
    import mpmath

    n = graph.size

    def integer(value, minimum):
        return isinstance(value, int) and not isinstance(value, bool) and value >= minimum

    if (
        not integer(n, 1)
        or not integer(count, 1)
        or count > n
        or not integer(precision_bits, 32)
        or not integer(maximum_states, 1)
        or n > maximum_states
        or not integer(maximum_outer_iterations, 1)
        or len(equilibrium_weights) != n
        or not integer(maximum_working_bits, precision_bits)
    ):
        raise ValueError("valid state/mode/precision counts and explicit resource budgets required")
    width = min(n, count + 4) if subspace_size is None else subspace_size
    if not integer(width, count) or width > n or width > 256:
        raise ValueError("subspace must cover requested modes and fit the 256-vector bound")
    limit = (
        max(100, min(4 * n, 10000))
        if maximum_linear_iterations is None
        else maximum_linear_iterations
    )
    if not integer(limit, 1):
        raise ValueError("positive linear iteration budget required")
    ctx = mpmath.mp.clone()
    ctx.prec = max(128, precision_bits)

    def positive(value, allow_zero=True):
        x = ctx.mpf(value)
        if not ctx.isfinite(x) or (x < 0 if allow_zero else x <= 0):
            raise ValueError(
                "finite positive reversible weights/shift and nonnegative rates required"
            )
        return x

    raw = {}
    for source, target, value in graph.edges:
        if (
            not integer(source, 0)
            or not integer(target, 0)
            or source >= n
            or target >= n
            or source == target
        ):
            raise ValueError("distinct valid directed rate endpoints required")
        rate = positive(value)
        raw.setdefault((source, target), []).append(value)
    for name, row in graph.sinks.items():
        if not isinstance(name, str) or not name or len(row) != n:
            raise ValueError("named sink rows matching state dimension required")
        for value in row:
            positive(value)
    for weight in equilibrium_weights:
        positive(weight, False)
    positive(shift_s1, False)
    magnitudes = [positive(v) for values in raw.values() for v in values if positive(v) > 0]
    magnitudes += [positive(v) for row in graph.sinks.values() for v in row if positive(v) > 0]
    if not magnitudes:
        raise ValueError("a mode graph requires at least one nonzero rate")
    guard = max(24, int(ctx.ceil(ctx.log(max(magnitudes) / min(magnitudes), 2))) + 24)
    working = precision_bits + guard
    if working > maximum_working_bits:
        raise ValueError("original coefficient range exceeds the working precision budget")
    ctx.prec = working
    shift = positive(shift_s1, False)
    rates = {key: ctx.fsum(positive(v) for v in values) for key, values in raw.items()}
    weights = [positive(w, False) for w in equilibrium_weights]
    weight_scale = max(weights)
    roots = [ctx.sqrt(w / weight_scale) for w in weights]
    diagonal = [ctx.fsum(positive(row[i]) for row in graph.sinks.values()) for i in range(n)]
    pairs = []
    balance_tolerance = ctx.power(2, -precision_bits + 4)
    for (i, j), rate in rates.items():
        diagonal[i] += rate
        if not rate:
            continue
        reverse = rates.get((j, i), ctx.mpf(0))
        if not reverse or abs(rate * weights[i] - reverse * weights[j]) > balance_tolerance * max(
            rate * weights[i], reverse * weights[j]
        ):
            raise ValueError(
                "original rates do not satisfy detailed balance at requested precision"
            )
        if i < j:
            pairs.append((i, j, ctx.sqrt(rate * reverse)))

    def dot(a, b):
        return ctx.fsum(x * y for x, y in zip(a, b))

    def norm(a):
        return ctx.sqrt(dot(a, a))

    def action(vector):
        out = [d * v for d, v in zip(diagonal, vector)]
        for i, j, rate in pairs:
            out[i] -= rate * vector[j]
            out[j] -= rate * vector[i]
        return out

    linear_count = 0
    linear_tolerance = ctx.power(2, -precision_bits - 8)

    def inverse(rhs):
        nonlocal linear_count
        solution = [ctx.mpf(0)] * n
        residual = list(rhs)
        pre = [v / (d + shift) for v, d in zip(residual, diagonal)]
        direction = list(pre)
        previous = dot(residual, pre)
        scale = norm(rhs)
        if not scale:
            return solution
        for _ in range(limit):
            linear_count += 1
            applied = [v + shift * p for v, p in zip(action(direction), direction)]
            denominator = dot(direction, applied)
            if denominator <= 0:
                raise FloatingPointError("shifted reversible operator lost positive definiteness")
            alpha = previous / denominator
            solution = [v + alpha * p for v, p in zip(solution, direction)]
            residual = [v - alpha * a for v, a in zip(residual, applied)]
            if norm(residual) <= linear_tolerance * scale:
                # An independent residual avoids accepting a drifting CG recurrence.
                true = [b - a - shift * x for b, a, x in zip(rhs, action(solution), solution)]
                if norm(true) <= 4 * linear_tolerance * scale:
                    return solution
                residual = true
                pre = [v / (d + shift) for v, d in zip(residual, diagonal)]
                direction = list(pre)
                previous = dot(residual, pre)
                continue
            pre = [v / (d + shift) for v, d in zip(residual, diagonal)]
            current = dot(residual, pre)
            direction = [z + (current / previous) * p for z, p in zip(pre, direction)]
            previous = current
        raise FloatingPointError("extended-precision shifted solve exceeded its iteration budget")

    def orthonormalize(vectors):
        output = []
        for column in vectors:
            v = list(column)
            for _ in range(2):
                for q in output:
                    overlap = dot(q, v)
                    v = [x - overlap * y for x, y in zip(v, q)]
            length = norm(v)
            if length < ctx.power(2, -working + 12):
                raise FloatingPointError("extended-precision iteration lost subspace rank")
            output.append([x / length for x in v])
        return output

    # Binary64 Ritz vectors only initialize the subspace. Every inverse action,
    # eigenvalue and acceptance residual still uses original high-precision
    # coefficients; no lost chemical exit is reconstructed from this seed.
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import eigsh, ArpackNoConvergence

    scale = max(diagonal)
    rr = list(range(n))
    cc = list(range(n))
    data = [float(d / scale) for d in diagonal]
    for i, j, rate in pairs:
        rr.extend((i, j))
        cc.extend((j, i))
        data.extend((-float(rate / scale), -float(rate / scale)))
    seed_matrix = coo_matrix((data, (rr, cc)), shape=(n, n)).tocsc()
    try:
        if width == n:
            _, seed_vectors = np.linalg.eigh(seed_matrix.toarray())
        else:
            _, seed_vectors = eigsh(
                seed_matrix,
                k=width,
                which="SA",
                tol=1e-10,
                v0=np.cos(np.arange(n) + 0.5),
                maxiter=max(1000, 10 * n),
            )
        basis = orthonormalize(
            [[ctx.mpf(float(v)) for v in seed_vectors[:, k]] for k in range(width)]
        )
    except ArpackNoConvergence:
        basis = orthonormalize(
            [roots]
            + [
                [ctx.sin(ctx.sqrt(2) * (i + 1) * (j + 1)) for i in range(n)]
                for j in range(1, width)
            ]
        )
    tolerance = ctx.power(2, -precision_bits + 8)
    for iteration in range(1, maximum_outer_iterations + 1):
        basis = orthonormalize([inverse(column) for column in basis])
        applied = [action(q) for q in basis]
        projected = ctx.matrix(width)
        for i in range(width):
            for j in range(i + 1):
                projected[i, j] = projected[j, i] = (
                    dot(basis[i], applied[j]) + dot(basis[j], applied[i])
                ) / 2
        values, rotation = ctx.eigsy(projected)
        basis = [
            [ctx.fsum(basis[j][i] * rotation[j, k] for j in range(width)) for i in range(n)]
            for k in range(width)
        ]
        residuals = [
            norm([a - values[k] * v for a, v in zip(action(basis[k]), basis[k])])
            for k in range(count)
        ]
        relative = [r / max(abs(values[k]), shift) for k, r in enumerate(residuals)]
        if max(relative) <= tolerance:
            digits = int(math.ceil(working * math.log10(2))) + 3
            fmt = lambda value: ctx.nstr(value, digits)
            return PrecisionModes(
                tuple(fmt(values[k]) for k in range(count)),
                tuple(
                    tuple(fmt(root * v) for root, v in zip(roots, basis[k])) for k in range(count)
                ),
                tuple(fmt(v) for v in relative),
                tuple(fmt(v) for v in residuals),
                precision_bits,
                working,
                iteration,
                linear_count,
                n,
                len(pairs),
                width,
            )
    raise FloatingPointError(
        "extended-precision modes failed original-rate residual qualification within the budget"
    )
