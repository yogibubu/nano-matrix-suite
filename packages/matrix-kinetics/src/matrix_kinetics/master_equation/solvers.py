"""Matrix-free bath coupling and checked chemical eigenmode reduction."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh
from scipy.sparse import diags, coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import LinearOperator, eigsh, gmres, ArpackNoConvergence
from scipy.sparse.linalg import splu, spsolve
from scipy.special import logsumexp

from .network import ChemicalMasterEquation, StationaryFlux, _nonnegative, _reachable_states
from .states import equilibrium_population


@dataclass(frozen=True)
class ChemicalModeReduction:
    rates_s1: np.ndarray | None
    eigenvalues_s1: np.ndarray
    separation_ratio: float
    eigen_residual: float
    population_condition_number: float
    valid: bool
    reason: str
    product_rates_s1: dict[str, np.ndarray] | None = None


@dataclass(frozen=True)
class CanonicalRateCoefficients:
    rates_s1: np.ndarray
    product_rates_s1: dict[str, np.ndarray]
    grain_to_canonical_factors: np.ndarray
    energy_reference: str


def canonicalize_mode_rates(
    reduction, blocks, temperature_K, canonical_log_partitions, *, energy_reference
):
    """Convert finite-grain flux coefficients to supplied canonical well measures.

    Each source-well column is multiplied by Q_grains/Q_canonical, computed
    from independently supplied thermochemistry at the identical absolute
    energy zero and with the identical statistical sectors. This is not a
    correction of the kinetic eigenvalues or an empirical rate adjustment.
    The original finite-grain dynamical reduction remains available unchanged.
    """
    blocks = tuple(blocks)
    if not reduction.valid or reduction.rates_s1 is None or reduction.product_rates_s1 is None:
        raise ValueError("qualified chemical modes and product fluxes required")
    if any(block.reference != energy_reference for block in blocks):
        raise ValueError("canonical and finite-grain energy references must agree")
    canonical = np.asarray(canonical_log_partitions, float)
    if canonical.shape != (len(blocks),) or not np.all(np.isfinite(canonical)):
        raise ValueError("one finite canonical log partition per well required")
    grain = np.array([logsumexp(block.thermal_log_weights(temperature_K)) for block in blocks])
    with np.errstate(over="raise", under="raise", invalid="raise"):
        factors = np.exp(grain - canonical)
    if reduction.rates_s1.shape != (len(blocks), len(blocks)):
        raise ValueError("well ordering and chemical reduction dimensions must agree")
    return CanonicalRateCoefficients(
        reduction.rates_s1 * factors[None, :],
        {name: rates * factors for name, rates in reduction.product_rates_s1.items()},
        factors,
        energy_reference,
    )


class BathCoupledEquation:
    """Combine a sparse chemical network with reusable matrix-free bath blocks.

    Each (well, bath) pair includes its density-dependent frequency. Multiple
    bath gases contribute operators, rather than mixing final rate constants.
    """

    def __init__(self, chemical: ChemicalMasterEquation, baths):
        self.chemical = chemical
        self.blocks = chemical.blocks
        self.size = chemical.size
        self.sink_rates = chemical.sink_rates
        self.temperature_K = chemical.temperature_K
        offsets = np.r_[0, np.cumsum([block.size for block in self.blocks])]
        lookup = {
            block.well: (block, slice(offsets[i], offsets[i + 1]))
            for i, block in enumerate(self.blocks)
        }
        self.baths = []
        self._bath_graphs = []
        self._connectivity = None
        self._collision_connectivity = None
        self.diagonal_rates = chemical.generator.diagonal().copy()
        for well, bath in baths:
            block, index = lookup[well]
            if bath.states is not block:
                raise ValueError("bath must be built from the identical state measure")
            if bath.temperature_K != self.temperature_K:
                raise ValueError("bath and chemical temperatures must agree")
            operator = getattr(bath, "operator", bath)
            self.baths.append((index, operator))
            self._bath_graphs.append((index, bath))
            self.diagonal_rates[index] += bath.diagonal_rates

        def action(vector, transpose=False):
            vector = np.asarray(vector).reshape(-1)
            result = (chemical.generator.T if transpose else chemical.generator) @ vector
            for index, operator in self.baths:
                result[index] += (operator.rmatvec if transpose else operator.matvec)(vector[index])
            return result

        self.generator = LinearOperator(
            (self.size, self.size),
            dtype=float,
            matvec=action,
            rmatvec=lambda x: action(x, True),
            matmat=lambda x: np.column_stack([action(v) for v in x.T]),
        )

    def _ensure_connectivity(self):
        if self._connectivity is not None:
            return
        graph = abs(self.chemical.generator - diags(self.chemical.generator.diagonal()))
        collisions = graph * 0
        for index, bath in self._bath_graphs:
            edge = bath.connectivity.tocoo()
            collisions += coo_matrix(
                (edge.data, (edge.row + index.start, edge.col + index.start)),
                shape=(self.size, self.size),
            ).tocsc()
        self._collision_connectivity = collisions
        self._connectivity = graph + collisions

    @property
    def connectivity(self):
        self._ensure_connectivity()
        return self._connectivity

    @property
    def collision_connectivity(self):
        self._ensure_connectivity()
        return self._collision_connectivity

    def diagnostics(self):
        sinks = sum(self.sink_rates.values(), np.zeros(self.size))
        scale = max(float(np.max(-self.diagonal_rates)), np.finfo(float).tiny)
        population = equilibrium_population(self.blocks, self.temperature_K)
        # Each bath enforces pairwise balance by construction. Check thermal
        # stationarity too; this alone is not a general test of reversibility.
        return dict(
            states=self.size,
            matrix_free=True,
            conservation_relative=float(
                np.max(np.abs(self.generator.rmatvec(np.ones(self.size)) + sinks)) / scale
            ),
            thermal_stationarity_relative=float(
                np.max(np.abs(self.generator @ population + sinks * population)) / scale
            ),
            chemical_detailed_balance_relative=self.chemical.diagnostics()[
                "detailed_balance_relative"
            ],
        )

    def _check_transience(self, active):
        sinks = sum(self.sink_rates.values(), np.zeros(self.size))[active]
        graph = self.connectivity[active][:, active]
        graph.eliminate_zeros()
        count, labels = connected_components(graph, directed=True, connection="strong")
        edges = graph.tocoo()
        outgoing = labels[edges.row] != labels[edges.col]
        nonterminal = set(labels[edges.col[outgoing]])
        for group in range(count):
            if group not in nonterminal and not np.any(sinks[labels == group]):
                raise ValueError("stationary problem contains a non-decaying closed component")

    def stationary(self, source, *, rtol=1e-10, maxiter=2000):
        source = _nonnegative(source, self.size, "source")
        if not np.any(source):
            raise ValueError("nonzero source required")
        active = _reachable_states(self.connectivity, source)
        self._check_transience(active)
        if np.any(self.diagonal_rates[active] >= 0):
            raise ValueError("transient states require a positive departure rate")
        chemical_scale = max(
            float(np.max(abs(self.chemical.generator.diagonal()))), np.finfo(float).tiny
        )
        collision_scale = float(np.max(-self.diagonal_rates + self.chemical.generator.diagonal()))
        if collision_scale > 1e4 * chemical_scale:
            return self._thermal_split_stationary(source, active, rtol, maxiter)

        def restricted(x):
            full = np.zeros(self.size)
            full[active] = np.asarray(x).reshape(-1)
            return -(self.generator @ full)[active]

        operator = LinearOperator((len(active), len(active)), dtype=float, matvec=restricted)
        preconditioner = LinearOperator(
            operator.shape, dtype=float, matvec=lambda x: x / -self.diagonal_rates[active]
        )
        answer, info = gmres(
            operator,
            source[active],
            M=preconditioner,
            rtol=rtol,
            atol=0,
            maxiter=maxiter,
            restart=min(len(active), 100),
        )
        population = np.zeros(self.size)
        population[active] = answer
        residual = float(np.linalg.norm(self.generator @ population + source, 1) / source.sum())
        if np.any(population < 0) and np.all(np.isfinite(population)):
            # Project roundoff onto the physical cone only when the ORIGINAL
            # full operator independently certifies the projected solution.
            # No tolerance is relaxed and no negative rate is modified.
            projected = np.maximum(population, 0.)
            projected_residual = float(np.linalg.norm(self.generator @ projected + source, 1) / source.sum())
            if projected_residual <= max(1e-8, 10 * rtol):
                population, residual = projected, projected_residual
        # The independently evaluated population/flux residual is the
        # qualification criterion, even if the tighter internal Krylov target
        # is unattainable at machine precision in a stiff problem.
        if (
            info < 0
            or residual > max(1e-8, 10 * rtol)
            or not np.all(np.isfinite(population))
            or np.any(population < 0)
        ):
            raise FloatingPointError(
                f"stationary Krylov solve not qualified: info={info}, residual={residual:g}"
            )
        return StationaryFlux(
            population,
            {name: float(rates @ population) for name, rates in self.sink_rates.items()},
            float(source.sum()),
            residual,
            len(active),
        )

    def stationary_flux_influence(self, source, channel, *, rtol=1e-10, maxiter=2000):
        """Return residence and backward sink probabilities for rate sensitivity.

        A directed rate perturbation from i to j changes the integrated
        channel flux by population[i] * (probability[j] - probability[i]).
        """
        if channel not in self.sink_rates:
            raise ValueError("unknown sink channel")
        forward = self.stationary(source, rtol=rtol, maxiter=maxiter)
        rates = self.sink_rates[channel]
        active = _reachable_states(self.connectivity.T.tocsc(), rates)
        probability = np.zeros(self.size)
        if not len(active):
            return forward.population, probability

        def transpose_action(values):
            full = np.zeros(self.size)
            full[active] = values
            return -self.generator.rmatvec(full)[active]

        if self.baths:
            operator = LinearOperator((len(active), len(active)), matvec=transpose_action, dtype=float)
            preconditioner = LinearOperator(
                operator.shape, matvec=lambda x: x / -self.diagonal_rates[active], dtype=float
            )
            answer, info = gmres(operator, rates[active], M=preconditioner, rtol=rtol, atol=0.,
                                 maxiter=maxiter, restart=min(len(active), 100))
        else:
            answer = spsolve(-self.chemical.generator[active][:, active].T.tocsc(), rates[active])
            info = 0
        probability[active] = np.clip(answer, 0., 1.)
        error = np.linalg.norm(self.generator.rmatvec(probability) + rates, np.inf)
        tolerance = max(1e-8, 10 * rtol)
        if (info < 0 or not np.all(np.isfinite(answer))
                or np.any(answer < -tolerance) or np.any(answer > 1 + tolerance)
                or error > tolerance * np.max(rates)
                or abs(probability @ source - forward.sink_flux[channel]) >
                    tolerance * forward.source_total):
            raise FloatingPointError(
                f"backward sink probability solve did not qualify: info={info}, residual={error:g}"
            )
        return forward.population, probability

    def _thermal_split_stationary(self, source, active, rtol, maxiter):
        """Store thermal population and small deviation separately in stiff baths.

        C U=0 and W C=0 for each collision-connected thermal component.
        Solving for p=U a+z with W z=0 prevents rounding the small departure
        from equilibrium before applying a very large collision frequency.
        Both components are returned so the balanced residual is reproducible.
        """
        from scipy.sparse import coo_matrix

        graph = self.collision_connectivity[active][:, active].copy()
        graph.eliminate_zeros()
        groups, labels = connected_components(graph, directed=False)
        logpi = np.concatenate([b.thermal_log_weights(self.temperature_K) for b in self.blocks])[
            active
        ]
        weight = np.zeros(len(active))
        for group in range(groups):
            selected = labels == group
            weight[selected] = np.exp(logpi[selected] - logsumexp(logpi[selected]))
        embedding = coo_matrix(
            (weight, (np.arange(len(active)), labels)), shape=(len(active), groups)
        ).tocsc()
        projection = coo_matrix(
            (np.ones(len(active)), (labels, np.arange(len(active)))), shape=(groups, len(active))
        ).tocsc()
        chemical = -self.chemical.generator[active][:, active]
        coarse = (projection @ chemical @ embedding).tocsc()
        try:
            coarse_factor = splu(coarse)
        except RuntimeError as error:
            raise FloatingPointError(
                "thermal chemical projection is singular; higher precision or explicit population dynamics required"
            ) from error
        departure = -self.diagonal_rates[active]
        gauge = np.array([max(departure[labels == group]) for group in range(groups)])

        def collision(vector):
            full = np.zeros(self.size)
            full[active] = vector
            result = np.zeros(self.size)
            for index, operator in self.baths:
                result[index] -= operator @ full[index]
            return result[active]

        def action(vector):
            macro = vector[:groups]
            deviation = vector[groups:]
            physical = embedding @ macro + deviation
            chemical_loss = chemical @ physical
            total = chemical_loss + collision(deviation)
            macro_loss = projection @ chemical_loss
            micro_loss = (
                total
                - embedding @ (projection @ total)
                + embedding @ (gauge * (projection @ deviation))
            )
            return np.r_[macro_loss, micro_loss]

        def precondition(vector):
            return np.r_[coarse_factor.solve(vector[:groups]), vector[groups:] / departure]

        dimension = groups + len(active)
        operator = LinearOperator((dimension, dimension), dtype=float, matvec=action)
        preconditioner = LinearOperator(operator.shape, dtype=float, matvec=precondition)
        local_source = source[active]
        aggregate = projection @ local_source
        rhs = np.r_[aggregate, local_source - embedding @ aggregate]
        solution, info = gmres(
            operator,
            rhs,
            M=preconditioner,
            rtol=rtol,
            atol=0,
            restart=min(dimension, 100),
            maxiter=maxiter,
        )
        thermal = embedding @ solution[:groups]
        deviation = solution[groups:]
        # Gauge deviations within numerical precision are removed explicitly
        # from the redundant representation, without changing physical p.
        offset = projection @ deviation
        thermal = thermal + embedding @ offset
        deviation = deviation - embedding @ offset
        population = np.zeros(self.size)
        population[active] = thermal + deviation
        balanced = -(chemical @ (thermal + deviation) + collision(deviation)) + local_source
        residual = float(np.linalg.norm(balanced, 1) / source.sum())
        if (
            info < 0
            or residual > max(1e-8, 10 * rtol)
            or np.any(population < 0)
            or not np.all(np.isfinite(population))
        ):
            raise FloatingPointError(
                f"thermal-split stationary solve not qualified: info={info}, residual={residual:g}"
            )
        full_thermal = np.zeros(self.size)
        full_thermal[active] = thermal
        full_deviation = np.zeros(self.size)
        full_deviation[active] = deviation
        flux = {
            name: float(rates @ full_thermal + rates @ full_deviation)
            for name, rates in self.sink_rates.items()
        }
        return StationaryFlux(
            population,
            flux,
            float(source.sum()),
            residual,
            len(active),
            "thermal population plus nonequilibrium deviation",
            full_thermal,
            full_deviation,
        )

    def propagate(self, initial, times_s, *, source=None, method="auto"):
        """Common population propagation and integrated named product yields.

        Optional constant injection is explicit. Resolved energy/photon
        counters are available through the same core's evolve interface.
        """
        from .dynamics import evolve

        trajectory = evolve(self, initial, times_s, source=source, method=method)
        return trajectory.populations, {
            name: trajectory.integrated_observables[name][:, 0] for name in self.sink_rates
        }

    def chemical_modes(
        self, *, minimum_separation=10.0, residual_tolerance=1e-7, maximum_iterations=2000
    ):
        """CSE projection onto well populations, with validity diagnostics.

        A rate matrix is qualified only if chemical and internal-relaxation
        modes separate, the projection is well conditioned and its off-diagonal
        rates are nonnegative to numerical precision. Invalid rates are not
        clipped or advertised as phenomenological constants.
        """
        if (
            not np.isfinite(minimum_separation)
            or minimum_separation <= 0
            or not np.isfinite(residual_tolerance)
            or residual_tolerance <= 0
        ):
            raise ValueError("positive finite separation and residual controls required")
        if (
            isinstance(maximum_iterations, bool)
            or not isinstance(maximum_iterations, int)
            or maximum_iterations < 1
        ):
            raise ValueError("positive integer eigenmode iteration budget required")
        if self.chemical.diagnostics()["detailed_balance_relative"] > 1e-10:
            raise ValueError("symmetric eigenmode solution requires reversible internal transfer")
        population = equilibrium_population(self.blocks, self.temperature_K)
        if np.any(population == 0):
            raise FloatingPointError(
                "symmetric eigenmode metric underflows; higher precision or a qualified smaller domain required"
            )
        root = np.sqrt(population)
        symmetric = LinearOperator(
            (self.size, self.size),
            dtype=float,
            matvec=lambda x: (self.generator @ (root * x)) / root,
        )
        wells = len(self.blocks)
        if self.size <= wells:
            raise ValueError(
                "additional relaxation states required to qualify a chemical timescale gap"
            )
        k = wells + 1
        if k >= self.size and self.size > 32:
            raise ValueError(
                "too few relaxation modes for a bounded sparse chemical-mode reduction"
            )
        direct_small = self.size <= 128 and all(hasattr(op, "dense_matrix") for _, op in self.baths)
        if self.size <= 32 or direct_small:
            if direct_small:
                matrix = self.chemical.generator.toarray()
                for index, operator in self.baths:
                    matrix[index, index] += operator.dense_matrix()
                matrix = matrix * root[None, :] / root[:, None]
            else:
                matrix = np.column_stack([symmetric @ vector for vector in np.eye(self.size)])
            values, vectors = eigh(matrix, subset_by_index=(self.size - k, self.size - 1))
            values, vectors = values[::-1], vectors[:, ::-1]
        else:
            try:
                # Dense correlated E,J kernels already have an explicit finite
                # matrix. A shared reversible factor targets its slow modes
                # without changing collision tails or the physical generator.
                from .reversible import reversible_dense_factor
                shift = max(float(np.max(-self.diagonal_rates))*1e-12, np.finfo(float).tiny)
                factor = (reversible_dense_factor(self.chemical.generator, population,
                                                 shift_s1=shift) if not self.baths else None)
                if factor is None:
                    values, vectors = eigsh(
                        symmetric, k=k, which="LA", v0=root, tol=1e-10, maxiter=maximum_iterations
                    )
                else:
                    inverse = LinearOperator(symmetric.shape,dtype=float,
                        matvec=lambda x: -factor.solve_symmetric(x))
                    values, vectors = eigsh(symmetric,k=k,sigma=shift,which="LM",
                        OPinv=inverse,v0=root,tol=1e-10,maxiter=maximum_iterations)
            except ArpackNoConvergence as failure:
                partial = np.sort(
                    np.asarray(
                        failure.eigenvalues if failure.eigenvalues is not None else [], float
                    )
                )[::-1]
                return ChemicalModeReduction(
                    None,
                    partial,
                    0.0,
                    float("inf"),
                    float("inf"),
                    False,
                    "chemical eigensolver exhausted its iteration budget; no complete timescale gap or rates certified; use population dynamics",
                )
            order = np.argsort(values)[::-1]
            values, vectors = values[order], vectors[:, order]
        errors = [
            np.linalg.norm(symmetric @ vectors[:, i] - values[i] * vectors[:, i]) for i in range(k)
        ]
        closed = not any(np.any(rates) for rates in self.sink_rates.values())
        start = 1 if closed else 0
        residual = max(
            errors[i] / max(abs(values[i]), np.finfo(float).tiny) for i in range(start, k)
        )
        if closed:
            residual = max(residual, errors[0] / max(1.0, float(np.max(-self.diagonal_rates))))
        offsets = np.r_[0, np.cumsum([block.size for block in self.blocks])]
        mapping = np.stack(
            [
                np.sum(
                    root[offsets[i] : offsets[i + 1], None]
                    * vectors[offsets[i] : offsets[i + 1], :wells],
                    axis=0,
                )
                for i in range(wells)
            ]
        )
        condition = float(np.linalg.cond(mapping))
        if not np.isfinite(condition) or condition >= 1e8:
            return ChemicalModeReduction(
                None,
                values,
                0.0,
                float(residual),
                condition,
                False,
                "well-population projection is ill conditioned; use population dynamics",
            )
        inverse_mapping = np.linalg.inv(mapping)
        rates = mapping @ np.diag(values[:wells]) @ inverse_mapping
        state_to_well = (root[:, None] * vectors[:, :wells]) @ inverse_mapping
        product_rates = {name: sink @ state_to_well for name, sink in self.sink_rates.items()}
        separation = float(abs(values[wells]) / max(abs(values[wells - 1]), np.finfo(float).tiny))
        offdiag = rates.copy()
        np.fill_diagonal(offdiag, 0)
        scale = max(float(np.max(np.abs(rates))), np.finfo(float).tiny)
        valid = bool(
            separation >= minimum_separation
            and residual <= residual_tolerance
            and condition < 1e8
            and np.min(offdiag) >= -1e-10 * scale
            and all(np.min(rate) >= -1e-10 * scale for rate in product_rates.values())
            and np.max(values[:wells]) <= residual_tolerance * max(1.0, scale)
        )
        return ChemicalModeReduction(
            rates if valid else None,
            values,
            separation,
            float(residual),
            condition,
            valid,
            "qualified separated chemical modes"
            if valid
            else "chemical rate reduction not qualified; use population dynamics",
            product_rates if valid else None,
        )
