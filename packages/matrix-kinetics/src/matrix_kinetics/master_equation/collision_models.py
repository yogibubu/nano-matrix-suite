"""Explicit alternative collision conventions for shared master equations.

The pair-normalized model follows the default finite-grid convention of MESS
(Georgievskii et al., JPCA 117, 12146, DOI 10.1021/jp4060704), with the complete
exponential tail on the supplied domain. It is a distinct physical convention
from the globally normalized bin-integrated operator; callers choose explicitly.
"""

import math
import numpy as np
from scipy.linalg import solve_banded
from scipy.sparse.linalg import LinearOperator
from .collisions import ExponentialDownOperator, _add_signed, bath_collision_frequency


def lennard_jones_collision_frequency(
    temperature_K,
    pressure_Pa,
    mole_fraction,
    *,
    well_mass_amu,
    bath_mass_amu,
    well_sigma_angstrom,
    bath_sigma_angstrom,
    well_epsilon_K,
    bath_epsilon_K,
    transport_model="neufeld",
    allow_extrapolation=False,
):
    """Lorentz--Berthelot mixing and the three-term Neufeld Omega(2,2) fit.

    Neufeld, Janzen and Aziz, JCP 57, 1100 (1972), DOI 10.1063/1.1678363.
    This transport-integral collision-frequency convention is used explicitly,
    rather than silently adding an enhancement to the hard-sphere provider.
    """
    if not all(
        np.isfinite(v) and v > 0
        for v in (well_sigma_angstrom, bath_sigma_angstrom, well_epsilon_K, bath_epsilon_K)
    ):
        raise ValueError("positive finite Lennard-Jones parameters required")
    hard = bath_collision_frequency(
        temperature_K,
        pressure_Pa,
        mole_fraction,
        well_mass_amu=well_mass_amu,
        bath_mass_amu=bath_mass_amu,
        collision_diameter_angstrom=(well_sigma_angstrom + bath_sigma_angstrom) / 2,
    )
    reduced = temperature_K / math.sqrt(well_epsilon_K * bath_epsilon_K)
    if transport_model == "neufeld":
        omega = (
            1.16145 / reduced**0.14874
            + 0.52487 * math.exp(-0.7732 * reduced)
            + 2.16178 * math.exp(-2.43787 * reduced)
        )
    elif transport_model == "tumme_2023":
        if not allow_extrapolation and not 0.3 <= reduced <= 300:
            raise ValueError(
                "legacy collision integral outside its declared reduced-temperature range"
            )
        denominator = (
            (0.697 + 0.5185 * math.log10(reduced))
            if reduced <= 3
            else (0.636 + 0.567 * math.log10(reduced))
        )
        if denominator <= 0:
            raise ValueError("legacy collision integral is not positive")
        omega = 1 / denominator
    else:
        raise ValueError("unknown collision integral convention")
    return hard * omega


class PairNormalizedExponentialOperator(ExponentialDownOperator):
    """Reversible pair normalization used by the default MESS collision model.

    For E_h>E_l, q(l<-h)=nu*a_h*exp[-(E_h-E_l)/alpha], and q(h<-l)
    follows detailed balance. a_h is the reciprocal of one plus the summed
    downward proposals and their reverse partners, at fixed h. Neither a bin
    integral nor a global normalization is inserted. Finite-domain tails are
    retained exactly. One J sector per operator, arbitrary unequal grain widths.
    Equal widths are required when comparing to a regular-grid reference.
    """

    def __init__(self, states, temperature_K, alpha_cm, collision_frequency_s1):
        if (
            not np.isfinite(alpha_cm)
            or alpha_cm <= 0
            or not np.isfinite(collision_frequency_s1)
            or collision_frequency_s1 < 0
        ):
            raise ValueError("positive alpha and nonnegative collision frequency required")
        if states.j is not None and len(np.unique(states.j)) != 1:
            raise ValueError("energy operator needs one fixed-J block")
        self.states = states
        self.temperature_K = temperature_K
        self.alpha_cm = alpha_cm
        self.collision_frequency_s1 = collision_frequency_s1
        self.order = np.argsort(states.energy_cm)
        self.inverse = np.argsort(self.order)
        self.energy = states.energy_cm[self.order]
        self.log_pi = states.thermal_log_weights(temperature_K)[self.order]
        self.decay = np.diff(self.energy) / alpha_cm
        self._log_q = np.diff(self.log_pi) - self.decay
        self._anchor = int(np.argmax(self.log_pi))
        self._thermal = np.exp(self.log_pi - self.log_pi[self._anchor])
        self.log_scale = (
            -np.inf if collision_frequency_s1 == 0 else math.log(collision_frequency_s1)
        )
        n = states.size
        self._fast = np.max(abs(self._log_q), initial=0) < 450
        if self._fast:
            self._r = np.exp(-self.decay)
            self._q = np.exp(self._log_q)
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
            with np.errstate(over="ignore", invalid="ignore"):
                down = solve_banded(
                    (1, 0), self._transpose_lower_band, np.r_[0, self._r], check_finite=False
                )
                reverse = solve_banded(
                    (1, 0), self._lower_band, np.r_[0, self._q], check_finite=False
                )
                self._pair = 1 / (1 + down + reverse)
            self._fast = bool(np.all(np.isfinite(self._pair)) and np.all(self._pair > 0))
            if self._fast:
                self._log_pair = np.log(self._pair)
                exits_up = solve_banded(
                    (0, 1),
                    self._transpose_upper_band,
                    np.r_[self._q * self._pair[1:], 0],
                    check_finite=False,
                )
                self._diagonal_ordered = -collision_frequency_s1 * (self._pair * down + exits_up)
        if not self._fast:
            down = np.full(n, -np.inf)
            reverse = np.full(n, -np.inf)
            for i in range(1, n):
                down[i] = np.logaddexp(down[i - 1], 0) - self.decay[i - 1]
                reverse[i] = np.logaddexp(reverse[i - 1], 0) + self._log_q[i - 1]
            self._log_pair = -np.logaddexp(0, np.logaddexp(down, reverse))
            exits_up = np.full(n, -np.inf)
            for i in range(n - 2, -1, -1):
                exits_up[i] = np.logaddexp(exits_up[i + 1], self._log_pair[i + 1]) + self._log_q[i]
            exits = np.logaddexp(self._log_pair + down, exits_up)
            self._diagonal_ordered = -np.exp(exits + self.log_scale)
            self._pair = np.exp(self._log_pair)
        self.diagonal_rates = self._diagonal_ordered[self.inverse]
        LinearOperator.__init__(self, dtype=np.dtype(float), shape=(n, n))

    def _banded_action(self, vector, transpose):
        n = len(vector)
        if n == 1 or self.collision_frequency_s1 == 0:
            return np.zeros(n)
        upper = self._q if transpose else self._r
        lower = self._r if transpose else self._q
        upper_band = self._transpose_upper_band if transpose else self._upper_band
        lower_band = self._transpose_lower_band if transpose else self._lower_band
        a = solve_banded(
            (0, 1), upper_band, np.r_[upper * self._pair[1:] * vector[1:], 0], check_finite=False
        )
        b = solve_banded((1, 0), lower_band, np.r_[0, lower * vector[:-1]], check_finite=False)
        return self._diagonal_ordered * vector + self.collision_frequency_s1 * (a + self._pair * b)

    def _action(self, vector, transpose=False):
        if (
            self._fast
            and (self.collision_frequency_s1 == 0 or self.log_scale > -500)
            and np.max(abs(np.asarray(vector)), initial=0) < 1e80
        ):
            return super()._action(vector, transpose)
        vector = np.asarray(vector, float).reshape(-1)[self.order]
        if not np.all(np.isfinite(vector)):
            raise ValueError("finite Krylov vector required")
        vector = vector - vector[0] if transpose else vector - vector[self._anchor] * self._thermal
        result = self._diagonal_ordered * vector
        logx = np.full(len(vector), -np.inf)
        active = vector != 0
        logx[active] = np.log(abs(vector[active]))
        signs = np.sign(vector)
        acc, sign = -np.inf, 0.0
        for i in range(len(vector) - 2, -1, -1):
            extra = self._log_pair[i + 1] + (self.log_pi[i + 1] if transpose else 0)
            acc, sign = _add_signed(acc, sign, logx[i + 1] + extra, signs[i + 1])
            acc -= self.decay[i]
            pref = self.log_scale - (self.log_pi[i] if transpose else 0)
            if sign:
                result[i] += sign * math.exp(pref + acc)
        acc, sign = -np.inf, 0.0
        for i in range(1, len(vector)):
            extra = 0 if transpose else -self.log_pi[i - 1]
            acc, sign = _add_signed(acc, sign, logx[i - 1] + extra, signs[i - 1])
            acc -= self.decay[i - 1]
            pref = self.log_scale + self._log_pair[i] + (0 if transpose else self.log_pi[i])
            if sign:
                result[i] += sign * math.exp(pref + acc)
        return result[self.inverse]

    def dense_matrix(self, *, maximum_states=128):
        if self.states.size > maximum_states:
            raise ValueError("dense collision assembly exceeds explicit small-system bound")
        delta = self.energy[:, None] - self.energy[None, :]
        logmatrix = np.where(
            delta < 0,
            self._log_pair[None, :] + delta / self.alpha_cm,
            self._log_pair[:, None]
            - delta / self.alpha_cm
            + self.log_pi[:, None]
            - self.log_pi[None, :],
        )
        np.fill_diagonal(logmatrix, -np.inf)
        matrix = np.exp(logmatrix + self.log_scale)
        np.fill_diagonal(matrix, self._diagonal_ordered)
        return matrix[np.ix_(self.inverse, self.inverse)]


class PairNormalizedMixtureOperator(LinearOperator):
    """Joint pair normalization of sum_f w_f exp(-DeltaE/alpha_f).

    Components are combined before normalization, matching MESS Fraction and
    Factor arrays. A mixture of independently normalized generators describes
    a different collision convention and is not substituted. Complete tails
    are evaluated with O(number_of_components * states) recurrences.
    """

    def __init__(self, states, temperature_K, alpha_cm, fractions, collision_frequency_s1):
        alpha = np.asarray(alpha_cm, float)
        weights = np.asarray(fractions, float)
        if (
            alpha.ndim != 1
            or not len(alpha)
            or weights.shape != alpha.shape
            or not np.all(np.isfinite(alpha))
            or not np.all(np.isfinite(weights))
            or np.any(alpha <= 0)
            or np.any(weights <= 0)
        ):
            raise ValueError("positive finite matched exponential scales and fractions required")
        weights = weights / weights.sum()
        self.states = states
        self.temperature_K = temperature_K
        self.parts = [
            PairNormalizedExponentialOperator(states, temperature_K, a, collision_frequency_s1 * w)
            for a, w in zip(alpha, weights)
        ]
        n = states.size
        down_terms = []
        normalization = np.full(n, -np.inf)
        for part, weight in zip(self.parts, weights):
            down = np.full(n, -np.inf)
            reverse = np.full(n, -np.inf)
            for i in range(1, n):
                down[i] = np.logaddexp(down[i - 1], 0) - part.decay[i - 1]
                reverse[i] = np.logaddexp(reverse[i - 1], 0) + part._log_q[i - 1]
            down_terms.append(down)
            normalization = np.logaddexp(
                normalization, np.log(weight) + np.logaddexp(down, reverse)
            )
        common = -np.logaddexp(0, normalization)
        self.diagonal_rates = np.zeros(n)
        for part, down in zip(self.parts, down_terms):
            part._log_pair = common.copy()
            part._pair = np.exp(common)
            exits_up = np.full(n, -np.inf)
            for i in range(n - 2, -1, -1):
                exits_up[i] = np.logaddexp(exits_up[i + 1], common[i + 1]) + part._log_q[i]
            exits = np.logaddexp(common + down, exits_up)
            part._diagonal_ordered = -np.exp(exits + part.log_scale)
            part.diagonal_rates = part._diagonal_ordered[part.inverse]
            self.diagonal_rates += part.diagonal_rates
        super().__init__(dtype=np.dtype(float), shape=(n, n))

    def _matvec(self, vector):
        return sum((part @ vector for part in self.parts), np.zeros(self.states.size))

    def _rmatvec(self, vector):
        return sum((part.rmatvec(vector) for part in self.parts), np.zeros(self.states.size))

    def _matmat(self, values):
        return np.column_stack([self._matvec(value) for value in values.T])

    @property
    def connectivity(self):
        return self.parts[0].connectivity

    def dense_matrix(self, *, maximum_states=128):
        return (
            sum(
                (part.dense_matrix(maximum_states=maximum_states) for part in self.parts),
                np.zeros((self.states.size, self.states.size)),
            )
            if self.states.size <= maximum_states
            else self._reject_dense()
        )

    def _reject_dense(self):
        raise ValueError("dense collision assembly exceeds explicit small-system bound")


class RecursiveDownExponentialOperator(PairNormalizedExponentialOperator):
    """Constant collision-frequency downward recursion with explicit rejection.

    Starting at the highest energy, the already determined upward departures
    are subtracted from unity. The remaining probability normalizes downward
    and elastic proposals. An infeasible recursion raises; no well truncation
    or local change of collision frequency is applied implicitly.
    Explicit renormalize policy reproduces the nontruncating reference option:
    upward departures may exceed the nominal collision frequency, and new
    downward proposals at those grains vanish. Such grains are recorded.
    """

    def __init__(
        self, states, temperature_K, alpha_cm, collision_frequency_s1, *, infeasible_policy="reject"
    ):
        super().__init__(states, temperature_K, alpha_cm, collision_frequency_s1)
        if infeasible_policy not in {"reject", "renormalize"}:
            raise ValueError("explicit reject or renormalize recursion policy required")
        self.infeasible_policy = infeasible_policy
        renormalized = []
        n = states.size
        down = np.full(n, -np.inf)
        for i in range(1, n):
            down[i] = np.logaddexp(down[i - 1], 0) - self.decay[i - 1]
        common = np.full(n, -np.inf)
        accumulator = -np.inf
        for i in range(n - 1, -1, -1):
            log_up = accumulator - self.log_pi[i]
            if log_up >= 0:
                if infeasible_policy == "reject":
                    raise ValueError(
                        f"recursive constant collision frequency infeasible at energy {self.energy[i]:g} cm-1"
                    )
                renormalized.append(float(self.energy[i]))
                if i:
                    accumulator -= self.decay[i - 1]
                continue
            numerator = 0.0 if np.isneginf(log_up) else np.log(-np.expm1(log_up))
            common[i] = numerator - np.logaddexp(0.0, down[i])
            if i:
                accumulator = (
                    np.logaddexp(accumulator, common[i] + self.log_pi[i]) - self.decay[i - 1]
                )
        self.renormalized_energy_cm = tuple(renormalized)
        self._log_pair = common
        self._pair = np.exp(common)
        up = np.full(n, -np.inf)
        for i in range(n - 2, -1, -1):
            up[i] = np.logaddexp(up[i + 1], common[i + 1]) + self._log_q[i]
        exits = np.logaddexp(common + down, up)
        self._diagonal_ordered = -np.exp(exits + self.log_scale)
        self.diagonal_rates = self._diagonal_ordered[self.inverse]


class RecursiveUpExponentialOperator(RecursiveDownExponentialOperator):
    """Upward-functional recursion, with the MESS alpha_up transformation.

    alpha_up^-1=alpha_down^-1+hc/kT. Reflection of the energy ordering and
    its statistical measure preserves the original Boltzmann weights exactly.
    The same positive recursion then determines upward proposals first.
    """

    def __init__(self, states, temperature_K, alpha_cm, collision_frequency_s1):
        from .states import StateMeasure, HC_OVER_KB_CM_K

        effective = 1 / (1 / alpha_cm + HC_OVER_KB_CM_K / temperature_K)
        mirrored = StateMeasure(
            states.well,
            -states.energy_cm,
            states.width_cm,
            states.log_counts - 2 * HC_OVER_KB_CM_K * states.energy_cm / temperature_K,
            states.reference,
            states.sectors,
            states.j,
            states.kind,
        )
        super().__init__(mirrored, temperature_K, effective, collision_frequency_s1)
        self.states = states
        self.input_alpha_cm = alpha_cm
