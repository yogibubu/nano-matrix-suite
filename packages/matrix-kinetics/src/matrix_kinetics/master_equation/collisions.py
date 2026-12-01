"""Reversible bath operators with exact exponential-down energy tails.

The 1D kernel uses bin-integrated exponential proposals. One common
normalization bounds every departure probability by one; the remaining
probability is a null collision. Upward jumps follow detailed balance.
No energy-transfer tail is dropped. The matrix-free recurrences are O(N).
"""

from dataclasses import dataclass
import math

import numpy as np
from scipy.linalg import solve_banded
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import LinearOperator, aslinearoperator

from .states import StateMeasure


def bath_collision_frequency(
    temperature_K,
    pressure_Pa,
    mole_fraction,
    *,
    well_mass_amu,
    bath_mass_amu,
    collision_diameter_angstrom,
):
    """Hard-sphere n_b <v_rel> pi sigma^2, in s-1; no LJ enhancement assumed."""
    inputs = [temperature_K, well_mass_amu, bath_mass_amu, collision_diameter_angstrom]
    if (
        not all(np.isfinite(v) and v > 0 for v in inputs)
        or not np.isfinite(pressure_Pa)
        or pressure_Pa < 0
        or not np.isfinite(mole_fraction)
        or not 0 <= mole_fraction <= 1
    ):
        raise ValueError(
            "positive bath parameters, nonnegative pressure and mole fraction in [0,1] required"
        )
    from ..rates import hard_sphere_collision_rate
    from matrix_chem import Phy, get_physical_constants

    coefficient = hard_sphere_collision_rate(
        well_mass_amu,
        bath_mass_amu,
        collision_diameter_angstrom / 2,
        collision_diameter_angstrom / 2,
        temperature_K,
        convention="standard",
    )
    density_cm3 = (
        pressure_Pa
        * mole_fraction
        / (get_physical_constants()[Phy.BOLTZMANN] * temperature_K)
        * 1e-6
    )
    return coefficient.rate_cm3_molecule_s * density_cm3


def _add_signed(a, sa, b, sb):
    """Stable signed log addition used by Krylov vectors of either sign."""
    if sa == 0:
        return b, sb
    if sb == 0:
        return a, sa
    if a < b:
        a, b, sa, sb = b, a, sb, sa
    if sa == sb:
        return float(np.logaddexp(a, b)), sa
    if a == b:
        return -np.inf, 0.0
    return a + math.log(-math.expm1(b - a)), sa


class ExponentialDownOperator(LinearOperator):
    """Finite-domain exponential-down kernel for one well and one J block.

    ``collision_frequency_s1`` includes bath density. ``alpha_cm`` describes
    the unnormalized downward proposal; its finite-domain conditional mean
    need not equal alpha. A constant normalization of the whole reversible
    kernel supplies nonnegative null-collision probabilities at every energy.
    """

    def __init__(self, states: StateMeasure, temperature_K, alpha_cm, collision_frequency_s1):
        if states.kind != "grains":
            raise ValueError("bin-integrated collision proposals require energy grains")
        if (
            not np.isfinite(alpha_cm)
            or alpha_cm <= 0
            or not np.isfinite(collision_frequency_s1)
            or collision_frequency_s1 < 0
        ):
            raise ValueError("positive alpha and nonnegative collision frequency required")
        if states.j is not None and len(np.unique(states.j)) != 1:
            raise ValueError(
                "energy operator needs one fixed-J block; use resolved_bath_operator for E,J"
            )
        self.states = states
        self.order = np.argsort(states.energy_cm)
        self.inverse = np.argsort(self.order)
        self.energy = states.energy_cm[self.order]
        self.log_pi = states.thermal_log_weights(temperature_K)[self.order]
        t = states.width_cm[self.order] / (2 * alpha_cm)
        self.log_bin_factor = t + np.log(-np.expm1(-2 * t))
        self.decay = np.diff(self.energy) / alpha_cm
        self.temperature_K = temperature_K
        self.alpha_cm = alpha_cm
        self.collision_frequency_s1 = collision_frequency_s1
        n = states.size
        down, up = np.full(n, -np.inf), np.full(n, -np.inf)
        for i in range(1, n):
            down[i] = np.logaddexp(down[i - 1], self.log_bin_factor[i - 1]) - self.decay[i - 1]
        accumulator = -np.inf
        for i in range(n - 2, -1, -1):
            accumulator = np.logaddexp(accumulator, self.log_pi[i + 1]) - self.decay[i]
            up[i] = self.log_bin_factor[i] + accumulator - self.log_pi[i]
        exits = np.logaddexp(down, up)
        self._log_q = np.diff(self.log_pi) - self.decay
        # Native bidiagonal solves evaluate the same two exact recurrences.
        # The signed-log implementation below covers extreme dynamic ranges.
        self._fast = (
            np.max(exits, initial=-np.inf) < 450
            and np.max(abs(self._log_q), initial=0) < 450
            and np.max(abs(self.log_bin_factor), initial=0) < 200
        )
        self.log_normalization = max(0.0, float(np.max(exits)))
        self.log_scale = (
            -np.inf
            if collision_frequency_s1 == 0
            else math.log(collision_frequency_s1) - self.log_normalization
        )
        self._diagonal_ordered = -np.exp(exits + self.log_scale)
        self.diagonal_rates = self._diagonal_ordered[self.inverse]
        self._anchor = int(np.argmax(self.log_pi))
        self._thermal = np.exp(self.log_pi - self.log_pi[self._anchor])
        if self._fast:
            self._r = np.exp(-self.decay)
            self._q = np.exp(self._log_q)
            self._w = np.exp(self.log_bin_factor)
            self._upper_band = np.zeros((2, n))
            self._upper_band[1] = 1
            self._upper_band[0, 1:] = -self._r
            self._lower_band = np.zeros((2, n))
            self._lower_band[0] = 1
            self._lower_band[1, :-1] = -self._q
            self._transpose_upper_band = self._upper_band.copy()
            self._transpose_upper_band[0, 1:] = -self._q
            self._transpose_lower_band = self._lower_band.copy()
            self._transpose_lower_band[1, :-1] = -self._r
        super().__init__(dtype=np.dtype(float), shape=(n, n))

    def dense_matrix(self, *, maximum_states=128):
        """Exact bounded small-system assembly; large systems stay matrix-free."""
        if self.states.size > maximum_states:
            raise ValueError("dense collision assembly exceeds explicit small-system bound")
        delta = self.energy[:, None] - self.energy[None, :]
        logarithm = np.where(
            delta < 0,
            self.log_bin_factor[:, None] + delta / self.alpha_cm,
            self.log_bin_factor[None, :]
            - delta / self.alpha_cm
            + self.log_pi[:, None]
            - self.log_pi[None, :],
        )
        np.fill_diagonal(logarithm, -np.inf)
        matrix = np.exp(logarithm + self.log_scale)
        np.fill_diagonal(matrix, self._diagonal_ordered)
        return matrix[np.ix_(self.inverse, self.inverse)]

    def _action(self, vector, transpose=False):
        vector = np.asarray(vector, float).reshape(-1)[self.order]
        if not np.all(np.isfinite(vector)):
            raise ValueError("finite Krylov vector required")
        # Remove an exact null-vector component before subtracting large
        # incoming/outgoing collision fluxes. This preserves the operator
        # and improves accuracy when chemistry is much slower than collisions.
        if transpose:
            vector = vector - vector[0]
        else:
            vector = vector - vector[self._anchor] * self._thermal
        if (
            self._fast
            and (self.collision_frequency_s1 == 0 or self.log_scale > -500)
            and np.max(abs(vector), initial=0) < 1e80
        ):
            return self._banded_action(vector, transpose)[self.inverse]
        result = self._diagonal_ordered * vector
        logx = np.full(len(vector), -np.inf)
        active = vector != 0
        logx[active] = np.log(np.abs(vector[active]))
        signs = np.sign(vector)
        accumulator, sign = -np.inf, 0.0
        for i in range(len(vector) - 2, -1, -1):
            extra = self.log_pi[i + 1] if transpose else 0.0
            accumulator, sign = _add_signed(accumulator, sign, logx[i + 1] + extra, signs[i + 1])
            accumulator -= self.decay[i]
            prefactor = self.log_scale + self.log_bin_factor[i]
            if transpose:
                prefactor -= self.log_pi[i]
            if sign:
                result[i] += sign * math.exp(prefactor + accumulator)
        accumulator, sign = -np.inf, 0.0
        for i in range(1, len(vector)):
            extra = self.log_bin_factor[i - 1] - (0.0 if transpose else self.log_pi[i - 1])
            accumulator, sign = _add_signed(accumulator, sign, logx[i - 1] + extra, signs[i - 1])
            accumulator -= self.decay[i - 1]
            prefactor = self.log_scale + (0.0 if transpose else self.log_pi[i])
            if sign:
                result[i] += sign * math.exp(prefactor + accumulator)
        return result[self.inverse]

    def _banded_action(self, vector, transpose):
        n = len(vector)
        if n == 1 or self.collision_frequency_s1 == 0:
            return np.zeros(n)
        r = self._r
        q = self._q
        w = self._w
        upper = q if transpose else r
        lower = r if transpose else q
        upper_band = self._transpose_upper_band if transpose else self._upper_band
        lower_band = self._transpose_lower_band if transpose else self._lower_band
        rhs_upper = np.r_[upper * vector[1:], 0.0]
        rhs_lower = np.r_[0.0, lower * w[:-1] * vector[:-1]]
        incoming_upper = solve_banded((0, 1), upper_band, rhs_upper, check_finite=False)
        incoming_lower = solve_banded((1, 0), lower_band, rhs_lower, check_finite=False)
        return self._diagonal_ordered * vector + math.exp(self.log_scale) * (
            w * incoming_upper + incoming_lower
        )

    def _matvec(self, vector):
        return self._action(vector)

    def _rmatvec(self, vector):
        return self._action(vector, transpose=True)

    def _matmat(self, values):
        return np.column_stack([self._matvec(v) for v in values.T])

    @property
    def connectivity(self):
        if self.collision_frequency_s1 == 0:
            return coo_matrix(self.shape).tocsc()
        a, b = self.order[:-1], self.order[1:]
        return coo_matrix(
            (np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), shape=self.shape
        ).tocsc()


@dataclass(frozen=True)
class ResolvedBath:
    """Collision operator on a finite E or E,J state space.

    The default uses separate jumps. A tabulated kernel can describe
    simultaneous changes in E and J.
    """

    operator: LinearOperator
    diagonal_rates: np.ndarray
    connectivity: object
    temperature_K: float
    states: StateMeasure
    model: str = "separate energy and angular-momentum jumps"


def tabulated_joint_bath_operator(
    states, temperature_K, *, frequency_s1, lower_indices, upper_indices,
    downward_probabilities,
):
    """Construct a sparse E,J collision operator from probabilities per encounter.

    Supply one orientation of each pair, from the upper grain to the lower
    grain. For equal energies either orientation is admissible. The reverse
    probability is derived from the finite-grain thermal weights. The unused
    departure probability represents collisions that leave the grain unchanged.
    """
    from .network import MasterEquationBuilder

    if states.j is None:
        raise ValueError("joint collision probabilities require J-resolved states")
    if not np.isfinite(frequency_s1) or frequency_s1 < 0:
        raise ValueError("nonnegative finite collision frequency required")
    probabilities = np.asarray(downward_probabilities)
    if np.iscomplexobj(probabilities) or np.any(probabilities > 1):
        raise ValueError("individual collision probabilities must not exceed one")
    builder = MasterEquationBuilder([states], temperature_K)
    if not all(np.asarray(values).shape == (0,) for values in (lower_indices, upper_indices, probabilities)):
        builder.add_thermal_pairs(states.well, lower_indices, upper_indices, probabilities)
        pairs = np.sort(np.column_stack((lower_indices, upper_indices)), axis=1)
        if len(np.unique(pairs, axis=0)) != len(pairs):
            raise ValueError("each unordered collision pair must occur once")
    generator = builder.build().generator
    diagonal = generator.diagonal()
    if np.any(-diagonal > 1 + 1e-12):
        raise ValueError("total departure probability exceeds one after detailed balance")
    generator *= frequency_s1
    generator.eliminate_zeros()
    diagonal *= frequency_s1
    connectivity = generator - diags(diagonal, format="csc")
    connectivity.eliminate_zeros()
    return ResolvedBath(
        aslinearoperator(generator), diagonal, connectivity, temperature_K,
        states, "tabulated joint E,J transfer",
    )


def resolved_bath_operator(
    states,
    temperature_K,
    *,
    alpha_cm,
    energy_frequency_s1,
    angular_frequency_s1=0.0,
    angular_width=1.0,
    energy_model="bin_integrated",
    exponential_fractions=None,
):
    """Keep all angular jumps between occupied equal-energy grains; no J cutoff."""
    if (
        not np.isfinite(angular_frequency_s1)
        or angular_frequency_s1 < 0
        or not np.isfinite(angular_width)
        or angular_width <= 0
    ):
        raise ValueError("nonnegative angular frequency and positive angular width required")
    labels = np.zeros(states.size) if states.j is None else states.j
    if energy_model == "bin_integrated":
        energy_class = ExponentialDownOperator
    elif energy_model == "pair_normalized":
        from .collision_models import PairNormalizedExponentialOperator

        energy_class = PairNormalizedExponentialOperator
    elif energy_model in {"energy_dependent", "energy_dependent_renormalized"}:
        from .energy_dependent_collisions import EnergyDependentExponentialOperator

        policy = "renormalize" if energy_model.endswith("renormalized") else "reject"
        energy_class = lambda block, t, a, nu: EnergyDependentExponentialOperator(
            block, t, a, nu, infeasible_policy=policy
        )
    elif energy_model in {
        "density_recursive_down",
        "density_recursive_down_renormalized",
        "density_recursive_up",
    }:
        from .density_collisions import DensityWeightedExponentialOperator

        direction = "up" if energy_model.endswith("up") else "down"
        policy = "renormalize" if energy_model.endswith("renormalized") else "reject"
        energy_class = lambda block, t, a, nu: DensityWeightedExponentialOperator(
            block, t, a, nu, direction=direction, infeasible_policy=policy
        )
    elif energy_model == "recursive_up":
        from .collision_models import RecursiveUpExponentialOperator

        energy_class = RecursiveUpExponentialOperator
    elif energy_model == "recursive_down":
        from .collision_models import RecursiveDownExponentialOperator

        energy_class = RecursiveDownExponentialOperator
    elif energy_model == "recursive_down_renormalized":
        from .collision_models import RecursiveDownExponentialOperator

        energy_class = lambda block, t, a, nu: RecursiveDownExponentialOperator(
            block, t, a, nu, infeasible_policy="renormalize"
        )
    elif energy_model == "pair_normalized_mixture":
        from .collision_models import PairNormalizedMixtureOperator

        energy_class = lambda block, t, a, nu: PairNormalizedMixtureOperator(
            block, t, a, exponential_fractions, nu
        )
    else:
        raise ValueError("unknown energy-transfer normalization model")
    pieces = []
    diagonal = np.zeros(states.size)
    rows, cols, values = [], [], []
    connectivity = coo_matrix((states.size, states.size)).tocsc()
    for label in np.unique(labels):
        index = np.flatnonzero(labels == label)
        block = StateMeasure(
            states.well,
            states.energy_cm[index],
            states.width_cm[index],
            states.log_counts[index],
            states.reference,
            states.sectors,
            kind=states.kind,
        )
        alpha = np.asarray(alpha_cm)
        if energy_model.startswith("energy_dependent") and alpha.ndim:
            if alpha.shape != (states.size,):
                raise ValueError("one energy-dependent alpha per E,J state required")
            alpha = alpha[index]
        kernel = energy_class(block, temperature_K, alpha, energy_frequency_s1)
        pieces.append((index, kernel))
        diagonal[index] += kernel.diagonal_rates
        edge = kernel.connectivity.tocoo()
        connectivity += coo_matrix(
            (edge.data, (index[edge.row], index[edge.col])), shape=(states.size, states.size)
        ).tocsc()
    log_pi = states.thermal_log_weights(temperature_K)
    if states.j is None and angular_frequency_s1:
        raise ValueError("angular transfer requires J-resolved states")
    if angular_frequency_s1:
        for energy in np.unique(states.energy_cm):
            index = np.flatnonzero(states.energy_cm == energy)
            if not np.allclose(states.width_cm[index], states.width_cm[index[0]], atol=1e-10, rtol=0):
                raise ValueError("equal-energy angular jumps require equal grain widths")
            # All pairs are retained, including the Gaussian tails. Vectorize
            # one equal-energy block; never allocate a global state square.
            left,right=np.triu_indices(len(index),k=1)
            i,j=index[left],index[right]
            gaussian=-.5*((labels[i]-labels[j])/angular_width)**2
            forward=np.exp(gaussian+np.minimum(0.,log_pi[j]-log_pi[i]))
            backward=np.exp(gaussian+np.minimum(0.,log_pi[i]-log_pi[j]))
            rows.append(np.column_stack((j,i)).ravel())
            cols.append(np.column_stack((i,j)).ravel())
            values.append(np.column_stack((forward,backward)).ravel())
    if rows:
        rows,cols,values=map(np.concatenate,(rows,cols,values))
    angular = coo_matrix((values, (rows, cols)), shape=(states.size, states.size)).tocsc()
    exits = np.asarray(angular.sum(axis=0)).ravel()
    scale = angular_frequency_s1 / max(1.0, float(np.max(exits)))
    angular *= scale
    angular -= diags(exits * scale)
    diagonal -= exits * scale
    connectivity += abs(angular - diags(angular.diagonal()))

    def action(vector, transpose=False):
        vector = np.asarray(vector).reshape(-1)
        result = (angular.T if transpose else angular) @ vector
        for index, kernel in pieces:
            result[index] += (kernel.rmatvec if transpose else kernel.matvec)(vector[index])
        return result

    operator = LinearOperator(
        (states.size, states.size),
        dtype=float,
        matvec=action,
        rmatvec=lambda x: action(x, True),
        matmat=lambda x: np.column_stack([action(v) for v in x.T]),
    )
    return ResolvedBath(
        operator,
        diagonal,
        connectivity,
        temperature_K,
        states,
        energy_model + "; separate energy and angular-momentum jumps",
    )
