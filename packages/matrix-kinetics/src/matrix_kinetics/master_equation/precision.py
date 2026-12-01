"""Bounded arbitrary-precision solves from original positive rate coefficients.

Rebuilding diagonals in the working precision preserves small chemical exits
beside fast internal transfer. Promoting a previously rounded generator does
not recover this information. Decimal strings preserve the input precision.
"""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class PrecisionStationary:
    populations: tuple[str, ...]
    sink_fluxes: dict[str, str]
    relative_residual: str
    relative_flux_closure: str
    requested_bits: int
    working_bits: int
    active_states: tuple[int, ...]


@dataclass(frozen=True)
class PrecisionRateGraph:
    size: int
    edges: tuple
    sinks: dict

    def stationary(
        self, source, *, precision_bits=113, maximum_states=256, maximum_working_bits=4096
    ):
        """Solve open finite populations with residual and flux closure checks.

        Edges are (source,target,positive rate); sinks map names to rate rows.
        Precision is binary mantissa bits: 53,113,237 are common requested
        levels. Guard bits are chosen from the positive coefficient range and
        increased only if the original-rate residual requires them. The dense
        arbitrary-precision path has an explicit state and precision budget.
        """
        import mpmath

        if (
            isinstance(self.size, bool)
            or not isinstance(self.size, int)
            or self.size < 1
            or isinstance(precision_bits, bool)
            or not isinstance(precision_bits, int)
            or precision_bits < 32
            or len(source) != self.size
        ):
            raise ValueError(
                "positive graph size, precision >=32 bits and matching source required"
            )
        if self.size > maximum_states:
            raise ValueError("arbitrary-precision dense solve exceeds the declared state budget")
        context = mpmath.mp.clone()
        context.prec = max(precision_bits, 128)

        def positive(value):
            result = context.mpf(value)
            if not context.isfinite(result) or result < 0:
                raise ValueError("finite nonnegative original rate coefficients required")
            return result

        edges = []
        adjacency = [[] for _ in range(self.size)]
        magnitudes = []
        for i, j, value in self.edges:
            if (
                isinstance(i, bool)
                or isinstance(j, bool)
                or not isinstance(i, int)
                or not isinstance(j, int)
                or i < 0
                or j < 0
                or i >= self.size
                or j >= self.size
                or i == j
            ):
                raise ValueError("valid distinct integer edge endpoints required")
            rate = positive(value)
            if rate:
                edges.append((i, j, value))
                adjacency[i].append(j)
                magnitudes.append(rate)
        if any(
            not isinstance(name, str) or not name or len(row) != self.size
            for name, row in self.sinks.items()
        ):
            raise ValueError("named sink rows matching the graph required")
        for row in self.sinks.values():
            magnitudes.extend(value for value in map(positive, row) if value)
        source_values = [positive(x) for x in source]
        active = {i for i, value in enumerate(source_values) if value}
        queue = list(active)
        if not queue:
            raise ValueError("nonzero injected source required")
        for i in queue:
            for j in adjacency[i]:
                if j not in active:
                    active.add(j)
                    queue.append(j)
        active = tuple(sorted(active))
        index = {state: i for i, state in enumerate(active)}
        if not magnitudes:
            raise ValueError("an injected network needs an exit")
        guard = max(16, int(context.ceil(context.log(max(magnitudes) / min(magnitudes), 2))) + 16)
        working = precision_bits + guard
        while working <= maximum_working_bits:
            context.prec = working
            n = len(active)
            matrix = context.matrix(n)
            rhs = context.matrix(n, 1)
            for state, i in index.items():
                rhs[i] = positive(source[state])
            for i, j, value in edges:
                if i in index:
                    rate = positive(value)
                    a = index[i]
                    b = index[j]
                    matrix[a, a] += rate
                    matrix[b, a] -= rate
            sink_rows = {
                name: [positive(row[state]) for state in active] for name, row in self.sinks.items()
            }
            for row in sink_rows.values():
                for i, rate in enumerate(row):
                    matrix[i, i] += rate
            try:
                population = context.lu_solve(matrix, rhs)
            except (ZeroDivisionError, ValueError) as exc:
                # Closed reachable components have no finite stationary solution.
                if working == precision_bits + guard:
                    from scipy.sparse import coo_matrix
                    from scipy.sparse.csgraph import connected_components

                    rows = [index[j] for i, j, _ in edges if i in index]
                    cols = [index[i] for i, j, _ in edges if i in index]
                    graph = coo_matrix(([1] * len(rows), (rows, cols)), shape=(n, n)).tocsc()
                    count, labels = connected_components(graph, directed=True, connection="strong")
                    nonterminal = {labels[i] for j, i in zip(rows, cols) if labels[j] != labels[i]}
                    if any(
                        c not in nonterminal
                        and not any(
                            rate and labels[i] == c
                            for row in sink_rows.values()
                            for i, rate in enumerate(row)
                        )
                        for c in range(count)
                    ):
                        raise ValueError(
                            "injected network contains a closed terminal component"
                        ) from exc
                working *= 2
                continue
            total = context.fsum(rhs)
            residual = matrix * population - rhs
            error = context.fsum(abs(x) for x in residual) / total
            flux = {
                name: context.fsum(rate * population[i] for i, rate in enumerate(row))
                for name, row in sink_rows.items()
            }
            closure = abs(context.fsum(flux.values()) - total) / total
            if all(x >= 0 for x in population) and max(error, closure) < context.power(
                2, -precision_bits + 8
            ):
                digits = int(math.ceil(working * math.log10(2))) + 3
                output = ["0"] * self.size
                for state, i in index.items():
                    output[state] = context.nstr(population[i], digits)
                return PrecisionStationary(
                    tuple(output),
                    {name: context.nstr(value, digits) for name, value in flux.items()},
                    context.nstr(error, 12),
                    context.nstr(closure, 12),
                    precision_bits,
                    working,
                    active,
                )
            working *= 2
        raise FloatingPointError(
            "stationary precision budget exhausted without qualified residual/flux closure"
        )
