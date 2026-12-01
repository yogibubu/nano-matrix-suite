"""Density-weighted exponential recursions matching native MESS conventions.

Downward proposals contain the target DOS. Upward probabilities follow exact
thermal detailed balance. Native semiseparable solves retain complete tails
in O(N) storage and work; signed logarithmic recurrences handle wider ranges.
"""

import math
import numpy as np
from scipy.linalg import solve_banded
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import LinearOperator
from .collisions import _add_signed
from .states import HC_OVER_KB_CM_K


class DensityWeightedExponentialOperator(LinearOperator):
    def __init__(
        self,
        states,
        temperature_K,
        alpha_cm,
        collision_frequency_s1,
        *,
        direction="down",
        infeasible_policy="reject",
    ):
        if (
            not np.isfinite(temperature_K)
            or temperature_K <= 0
            or not np.isfinite(alpha_cm)
            or alpha_cm <= 0
            or not np.isfinite(collision_frequency_s1)
            or collision_frequency_s1 < 0
            or direction not in {"down", "up"}
            or infeasible_policy not in {"reject", "renormalize"}
        ):
            raise ValueError(
                "positive T/alpha, nonnegative frequency and explicit recursion policies required"
            )
        if states.j is not None and len(np.unique(states.j)) != 1:
            raise ValueError("density recursion acts at fixed J; use the resolved bath adapter")
        self.states = states
        self.temperature_K = temperature_K
        self.collision_frequency_s1 = collision_frequency_s1
        self.direction = direction
        self.infeasible_policy = infeasible_policy
        energy = states.energy_cm if direction == "down" else -states.energy_cm
        effective = (
            alpha_cm
            if direction == "down"
            else 1 / (1 / alpha_cm + HC_OVER_KB_CM_K / temperature_K)
        )
        self.order = np.argsort(energy)
        self.inverse = np.argsort(self.order)
        self.energy = energy[self.order]
        if np.any(np.diff(self.energy) <= 0):
            raise ValueError("distinct ordered energies at a fixed J required")
        self.decay = np.diff(self.energy) / effective
        self.log_pi = states.thermal_log_weights(temperature_K)[self.order]
        self.log_pi -= np.max(self.log_pi)
        self.log_weights = (states.log_counts - np.log(states.width_cm))[self.order]
        self.log_weights -= np.max(self.log_weights)
        n = states.size
        down = np.full(n, -np.inf)
        for i in range(1, n):
            down[i] = np.logaddexp(down[i - 1], self.log_weights[i - 1]) - self.decay[i - 1]
        self.log_amplitudes = np.full(n, -np.inf)
        exits = np.zeros(n)
        accumulator = -np.inf
        affected = []
        for i in range(n - 1, -1, -1):
            log_up = self.log_weights[i] - self.log_pi[i] + accumulator
            if log_up >= 0:
                if infeasible_policy == "reject":
                    raise ValueError(
                        f"density-weighted constant-frequency recursion infeasible at {states.energy_cm[self.order[i]]:g} cm-1"
                    )
                affected.append(float(states.energy_cm[self.order[i]]))
                exits[i] = math.exp(log_up)
            else:
                numerator = 0.0 if np.isneginf(log_up) else np.log(-np.expm1(log_up))
                self.log_amplitudes[i] = numerator - np.logaddexp(self.log_weights[i], down[i])
                exits[i] = math.exp(np.logaddexp(self.log_amplitudes[i] + down[i], log_up))
            if i:
                accumulator = (
                    np.logaddexp(accumulator, self.log_amplitudes[i] + self.log_pi[i])
                    - self.decay[i - 1]
                )
        self.renormalized_energy_cm = tuple(affected)
        self._diagonal = -collision_frequency_s1 * exits
        self.diagonal_rates = self._diagonal[self.inverse]
        self._anchor = int(np.argmax(self.log_pi))
        self._thermal = np.exp(self.log_pi - self.log_pi[self._anchor])
        self._q = -self.decay + np.diff(self.log_pi)
        finite = self.log_amplitudes[np.isfinite(self.log_amplitudes)]
        self._fast = (
            np.max(abs(finite), initial=0) < 500
            and np.max(abs(self.log_weights), initial=0) < 500
            and np.max(abs(self._q), initial=0) < 500
        )
        if self._fast:
            self._amplitudes = np.exp(self.log_amplitudes)
            self._weights = np.exp(self.log_weights)
        super().__init__(dtype=np.dtype(float), shape=(n, n))

    def _action(self, value, transpose=False):
        vector = np.asarray(value, float).reshape(-1)[self.order]
        if not np.all(np.isfinite(vector)):
            raise ValueError("finite collision vector required")
        vector = vector - vector[0] if transpose else vector - vector[self._anchor] * self._thermal
        result = self._diagonal * vector
        n = len(vector)
        if self.collision_frequency_s1 == 0:
            return result[self.inverse]
        if self._fast and np.max(abs(vector), initial=0) < 1e80:
            upper = np.exp(self._q if transpose else -self.decay)
            lower = np.exp(-self.decay if transpose else self._q)
            band = np.zeros((2, n))
            band[1] = 1
            band[0, 1:] = -upper
            down = solve_banded(
                (0, 1),
                band,
                np.r_[upper * self._amplitudes[1:] * vector[1:], 0.0],
                check_finite=False,
            )
            band[:] = 0
            band[0] = 1
            band[1, :-1] = -lower
            up = solve_banded(
                (1, 0),
                band,
                np.r_[0.0, lower * self._weights[:-1] * vector[:-1]],
                check_finite=False,
            )
            result += self.collision_frequency_s1 * (self._weights * down + self._amplitudes * up)
        else:
            logs = np.full(n, -np.inf)
            active = vector != 0
            logs[active] = np.log(abs(vector[active]))
            signs = np.sign(vector)
            log_frequency = math.log(self.collision_frequency_s1)
            acc, sign = -np.inf, 0.0
            for i in range(n - 2, -1, -1):
                extra = self.log_amplitudes[i + 1] + (self.log_pi[i + 1] if transpose else 0.0)
                acc, sign = _add_signed(acc, sign, logs[i + 1] + extra, signs[i + 1])
                acc -= self.decay[i]
                pref = self.log_weights[i] - (self.log_pi[i] if transpose else 0.0)
                if sign:
                    result[i] += sign * math.exp(log_frequency + pref + acc)
            acc, sign = -np.inf, 0.0
            for i in range(1, n):
                extra = self.log_weights[i - 1] - (0.0 if transpose else self.log_pi[i - 1])
                acc, sign = _add_signed(acc, sign, logs[i - 1] + extra, signs[i - 1])
                acc -= self.decay[i - 1]
                pref = self.log_amplitudes[i] + (0.0 if transpose else self.log_pi[i])
                if sign:
                    result[i] += sign * math.exp(log_frequency + pref + acc)
        if not np.all(np.isfinite(result)):
            raise FloatingPointError(
                "density-weighted collision action exceeds floating-point range"
            )
        return result[self.inverse]

    def _matvec(self, value):
        return self._action(value)

    def _rmatvec(self, value):
        return self._action(value, True)

    def _matmat(self, values):
        return np.column_stack([self._matvec(v) for v in values.T])

    @property
    def connectivity(self):
        a, b = self.order[:-1], self.order[1:]
        if self.collision_frequency_s1 == 0:
            return coo_matrix(self.shape).tocsc()
        return coo_matrix(
            (np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), shape=self.shape
        ).tocsc()

    def dense_matrix(self, *, maximum_states=128):
        if self.states.size > maximum_states:
            raise ValueError("dense assembly exceeds explicit small-state budget")
        n = self.states.size
        result = np.zeros((n, n))
        for h in range(n):
            for l in range(h):
                log = self.log_weights[l] + self.log_amplitudes[h] - np.sum(self.decay[l:h])
                result[l, h] = math.exp(log) * self.collision_frequency_s1
                result[h, l] = (
                    math.exp(log + self.log_pi[h] - self.log_pi[l]) * self.collision_frequency_s1
                )
        np.fill_diagonal(result, self._diagonal)
        return result[np.ix_(self.inverse, self.inverse)]
