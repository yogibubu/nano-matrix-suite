"""Stiff reversible population evolution by rational exponential actions.

Order-16 incomplete partial fractions use Pusa, Nucl. Sci. Eng. 182 (2016),
297--318, DOI 10.13182/NSE15-26. Published numerical constants are cross-checked
against https://docs.openmc.org/en/stable/_modules/openmc/deplete/cram.html.
Shifted systems keep equilibrium populations and deviations separate.
"""

import numpy as np
from scipy.sparse import coo_matrix, diags, eye, issparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import LinearOperator, gmres, splu

_POLES = np.array(
    [
        3.509103608414918 + 8.436198985884374j,
        5.948152268951177 + 3.587457362018322j,
        -5.264971343442647 + 16.22022147316793j,
        1.419375897185666 + 10.92536348449672j,
        6.416177699099435 + 1.194122393370139j,
        4.993174737717997 + 5.996881713603942j,
        -1.413928462488886 + 13.49772569889275j,
        -10.84391707869699 + 19.27744616718165j,
    ]
)
_RESIDUES = np.array(
    [
        5.464930576870210e3 - 3.797983575308356e4j,
        9.045112476907548e1 - 1.115537522430261e3j,
        2.344818070467641e2 - 4.228020157070496e2j,
        9.453304067358312e1 - 2.951294291446048e2j,
        7.283792954673409e2 - 1.205646080220011e5j,
        3.648229059594851e1 - 1.155509621409682e2j,
        2.547321630156819e1 - 2.639500283021502e1j,
        2.394538338734709e1 - 5.650522971778156j,
    ]
)
_INFINITY = 2.124853710495224e-16
# Shifted-system errors accumulate through the partial-fraction recurrence.
# Reserve accuracy for that accumulation instead of spending the full public
# linear tolerance in every pole solve, particularly for weak populations.
_SHIFTED_RELATIVE_ACCURACY_BUDGET = 1e-14


def _complex_action(operator, value):
    """Real microscopic operators extend complex-linearly without dtype casts."""
    return operator @ value.real + 1j * (operator @ value.imag)


class ShiftedThermalSolver:
    """Solve (shift-M)x=b with exact thermal null subspaces represented explicitly."""

    def __init__(self, equation, *, relative_tolerance=2e-12, maximum_iterations=1000):
        if not np.isfinite(relative_tolerance) or not 0 < relative_tolerance < 1:
            raise ValueError("relative tolerance must be finite and between zero and one")
        if (
            isinstance(maximum_iterations, (bool, np.bool_))
            or not isinstance(maximum_iterations, (int, np.integer))
            or maximum_iterations < 1
        ):
            raise ValueError("maximum iterations must be a positive integer")
        self.equation = equation
        # Moderate shifted explicit systems can be factored accurately without
        # a Krylov stopping norm hiding small population components. Large or
        # highly stiff systems retain the equilibrium-preserving split below.
        self.explicit_generator = (
            equation.generator if issparse(equation.generator) and equation.size <= 2048 else None
        )
        self.direct_solves = 0
        self.n = equation.size
        chemical = getattr(equation, "chemical", equation)
        if chemical.diagnostics()["detailed_balance_relative"] > 1e-10:
            raise ValueError(
                "negative-real-axis rational propagation requires reversible internal transfer"
            )
        matrix = chemical.generator
        off = matrix - diags(matrix.diagonal())
        edges = off.tocoo()
        offsets = np.r_[0, np.cumsum([b.size for b in equation.blocks])]
        labels = np.repeat(np.arange(len(equation.blocks)), np.diff(offsets))
        within = labels[edges.row] == labels[edges.col]
        internal = coo_matrix(
            (edges.data[within], (edges.row[within], edges.col[within])), shape=matrix.shape
        ).tocsc()
        crossing = off - internal
        sinks = sum(equation.sink_rates.values(), np.zeros(self.n))
        # Keep losses independently from positive internal transfers; they
        # must not disappear in a previously rounded large diagonal.
        self.slow_loss = diags(np.asarray(crossing.sum(axis=0)).ravel() + sinks) - crossing
        self.internal = internal - diags(np.asarray(internal.sum(axis=0)).ravel())
        self.baths = getattr(equation, "baths", ())
        graph = abs(internal)
        if hasattr(equation, "collision_connectivity"):
            graph = graph + equation.collision_connectivity
        graph.eliminate_zeros()
        self.groups, component = connected_components(graph, directed=False)
        logpi = np.concatenate(
            [b.thermal_log_weights(equation.temperature_K) for b in equation.blocks]
        )
        # Segment reductions cost O(states + components), including networks
        # with many disconnected grains; repeated full masks would be O(N^2).
        maxima = np.full(self.groups, -np.inf)
        np.maximum.at(maxima, component, logpi)
        weights = np.exp(logpi - maxima[component])
        normalizers = np.bincount(component, weights=weights, minlength=self.groups)
        weights /= normalizers[component]
        if np.any(weights == 0):
            raise FloatingPointError(
                "thermal component weights underflow; precision/domain qualification required"
            )
        self.embedding = coo_matrix(
            (weights, (np.arange(self.n), component)), shape=(self.n, self.groups)
        ).tocsc()
        self.projection = coo_matrix(
            (np.ones(self.n), (component, np.arange(self.n))), shape=(self.groups, self.n)
        ).tocsc()
        self.coarse = (self.projection @ self.slow_loss @ self.embedding).tocsc()
        diagonal = (
            equation.generator.diagonal()
            if issparse(equation.generator)
            else equation.diagonal_rates
        )
        self.departure = np.maximum(-diagonal, np.finfo(float).tiny)
        self.gauge = np.zeros(self.groups)
        np.maximum.at(self.gauge, component, self.departure)
        self.rtol = relative_tolerance
        self.krylov_rtol = min(relative_tolerance, _SHIFTED_RELATIVE_ACCURACY_BUDGET)
        self.maximum_iterations = maximum_iterations
        self.maximum_residual = 0.0
        self.iterations = 0

    def collision(self, value):
        result = self.internal @ value
        for index, operator in self.baths:
            result[index] += _complex_action(operator, value[index])
        return result

    def solve(self, shift, rhs):
        if not np.isscalar(shift) or not np.isfinite(shift) or shift == 0:
            raise ValueError("a finite nonzero scalar shift is required")
        rhs = np.asarray(rhs, complex)
        if rhs.shape != (self.n,) or not np.all(np.isfinite(rhs)):
            raise ValueError("finite complex source matching state dimension required")
        if not np.any(rhs):
            return np.zeros(self.n, complex)
        if self.explicit_generator is not None and np.max(self.departure) <= 1e4 * abs(shift):
            shifted = shift * eye(self.n, format="csc") - self.explicit_generator
            factor = splu(shifted)
            solution = factor.solve(rhs)
            defect = rhs - shifted @ solution
            # Refine with the same factorization and check the supplied operator.
            solution += factor.solve(defect)
            residual = np.linalg.norm(shifted @ solution - rhs) / np.linalg.norm(rhs)
            if np.all(np.isfinite(solution)) and residual <= max(50 * np.finfo(float).eps, 10 * self.krylov_rtol):
                self.maximum_residual = max(self.maximum_residual, float(residual))
                self.direct_solves += 1
                return solution
        e = self.embedding
        r = self.projection
        g = self.groups
        coarse = splu(self.coarse + shift * eye(g, format="csc"))
        diagonal = self.departure + abs(shift)
        gauge = self.gauge + abs(shift)

        def project(value):
            return value - e @ (r @ value)

        aggregate = r @ rhs
        thermal = coarse.solve(aggregate)

        # Eliminate coarse populations before Krylov iteration. Their scale is
        # chemical, whereas deviations can be smaller by eighteen orders of
        # magnitude; putting both unknowns in one Krylov norm loses accuracy.
        def action(deviation):
            chemistry = self.slow_loss @ deviation
            correction = coarse.solve(r @ chemistry)
            total = (
                shift * deviation
                + chemistry
                - self.collision(deviation)
                - self.slow_loss @ (e @ correction)
            )
            return project(total) + e @ (gauge * (r @ deviation))

        target = project(rhs - self.slow_loss @ (e @ thermal))
        operator = LinearOperator((self.n, self.n), dtype=complex, matvec=action)
        inverse = LinearOperator(
            operator.shape, dtype=complex, matvec=lambda value: value / diagonal
        )
        count = [0]

        def monitor(value):
            count[0] += 1

        deviation, info = gmres(
            operator,
            target,
            M=inverse,
            rtol=self.krylov_rtol,
            atol=0,
            restart=min(self.n, 100),
            maxiter=self.maximum_iterations,
            callback=monitor,
            callback_type="pr_norm",
        )
        macro = coarse.solve(aggregate - r @ (self.slow_loss @ deviation))
        chemistry = self.slow_loss @ (e @ macro) + self.slow_loss @ deviation
        total = chemistry + shift * deviation - self.collision(deviation)
        macro_error = shift * macro + r @ chemistry - aggregate
        micro_error = project(total - rhs) + e @ (gauge * (r @ deviation))
        residual = np.linalg.norm(np.r_[macro_error, micro_error]) / max(
            np.linalg.norm(np.r_[aggregate, project(rhs)]), np.finfo(float).tiny
        )
        self.maximum_residual = max(self.maximum_residual, float(residual))
        self.iterations += count[0]
        if info or residual > max(1e-9, 30 * self.rtol) or not np.all(np.isfinite(deviation)):
            raise FloatingPointError(
                f"shifted thermal solve unqualified: info={info}, residual={residual:g}"
            )
        return e @ macro + deviation


def rational_evolution(equation, initial, times, source, counters, *, relative_tolerance=2e-12):
    """Return augmented populations/counters using eight shifted solves per step.

    Constant injection and counters are eliminated algebraically in each
    resolvent, avoiding a dense population-by-counter matrix. Negative-real
    spectrum support is required; nonthermal driven generators are rejected.
    """
    solver = ShiftedThermalSolver(equation, relative_tolerance=relative_tolerance)
    n = equation.size
    m = counters.shape[0]
    affine = bool(np.any(source))
    state = np.r_[initial, np.zeros(m), 1.0] if affine else np.r_[initial, np.zeros(m)]
    previous = 0.0
    saved = []
    for time in times:
        interval = float(time - previous)
        if interval:
            for pole, residue in zip(_POLES, _RESIDUES):
                shift = pole / interval
                constant = state[-1] / shift if affine else 0.0
                population = solver.solve(shift, state[:n] + source * constant)
                counted = (state[n : n + m] + counters @ population) / shift
                resolved = (
                    np.r_[population, counted, constant] if affine else np.r_[population, counted]
                )
                state = state - 2 * np.real(residue * resolved) / interval
            state *= _INFINITY
            if affine:
                if abs(state[-1] - 1) > 1e-10:
                    raise FloatingPointError(
                        "rational exponential lost the constant-source coordinate"
                    )
                state[-1] = 1.0  # exact analytic constant, no population renormalization
        saved.append(state.copy())
        previous = time
    return np.stack(saved), dict(
        method=("rational-16 direct shifted solves" if solver.direct_solves else "rational-16 thermal split"),
        direct_shifted_solves=solver.direct_solves,
        maximum_linear_residual=solver.maximum_residual,
        shifted_solve_iterations=solver.iterations,
    )
