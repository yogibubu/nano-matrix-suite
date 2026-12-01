"""Exact energy-dependent exponential proposals without a dense stored kernel."""

import math
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import LinearOperator
from scipy.special import logsumexp


class EnergyDependentExponentialOperator(LinearOperator):
    """Higher-energy dependent alpha, recursive constant-frequency normalization.

    alpha[h] belongs to the higher-energy endpoint of a reversible pair.
    Upward rates follow detailed balance. General alpha requires O(N^2)
    arithmetic, evaluated in bounded row blocks with O(N*block_size) storage.
    No tail cutoff is imposed. Constant-alpha inputs use the existing O(N)
    implementation. Infeasible recursion is rejected by default.
    """

    def __init__(
        self,
        states,
        temperature_K,
        alpha_cm,
        collision_frequency_s1,
        *,
        block_size=128,
        infeasible_policy="reject",
    ):
        alpha = np.asarray(alpha_cm, float)
        if alpha.ndim == 0:
            alpha = np.full(states.size, float(alpha))
        if (
            alpha.shape != (states.size,)
            or not np.all(np.isfinite(alpha))
            or np.any(alpha <= 0)
            or not np.isfinite(collision_frequency_s1)
            or collision_frequency_s1 < 0
            or isinstance(block_size, bool)
            or not isinstance(block_size, int)
            or block_size < 1
            or infeasible_policy not in {"reject", "renormalize"}
        ):
            raise ValueError(
                "positive alpha per state, finite frequency and explicit block/recursion controls required"
            )
        if states.j is not None and len(np.unique(states.j)) != 1:
            raise ValueError("energy operator requires a single J sector")
        self.states = states
        self.temperature_K = temperature_K
        self.collision_frequency_s1 = collision_frequency_s1
        self.block_size = block_size
        self.order = np.argsort(states.energy_cm)
        self.inverse = np.argsort(self.order)
        self.energy = states.energy_cm[self.order]
        self.alpha = alpha[self.order]
        self.log_pi = states.thermal_log_weights(temperature_K)[self.order]
        self._anchor = int(np.argmax(self.log_pi))
        self._thermal = np.exp(self.log_pi - self.log_pi[self._anchor])
        self._delegate = None
        if np.all(alpha == alpha[0]):
            from .collision_models import RecursiveDownExponentialOperator

            self._delegate = RecursiveDownExponentialOperator(
                states,
                temperature_K,
                float(alpha[0]),
                collision_frequency_s1,
                infeasible_policy=infeasible_policy,
            )
            self.diagonal_rates = self._delegate.diagonal_rates
            self.renormalized_energy_cm = self._delegate.renormalized_energy_cm
        else:
            n = states.size
            self._log_pair = np.full(n, -np.inf)
            diagonal = np.zeros(n)
            renormalized = []
            for h in range(n - 1, -1, -1):
                down = (
                    float(logsumexp(-(self.energy[h] - self.energy[:h]) / self.alpha[h]))
                    if h
                    else -np.inf
                )
                upward = (
                    float(
                        logsumexp(
                            self._log_pair[h + 1 :]
                            - (self.energy[h + 1 :] - self.energy[h]) / self.alpha[h + 1 :]
                            + self.log_pi[h + 1 :]
                            - self.log_pi[h]
                        )
                    )
                    if h + 1 < n
                    else -np.inf
                )
                if upward >= 0:
                    if infeasible_policy == "reject":
                        raise ValueError(
                            f"constant collision frequency infeasible at {self.energy[h]:g} cm-1"
                        )
                    renormalized.append(float(self.energy[h]))
                    diagonal[h] = -collision_frequency_s1 * math.exp(upward)
                else:
                    numerator = 0.0 if np.isneginf(upward) else np.log(-np.expm1(upward))
                    self._log_pair[h] = numerator - np.logaddexp(0.0, down)
                    diagonal[h] = collision_frequency_s1 * np.expm1(self._log_pair[h])
            self._diagonal = diagonal
            self.diagonal_rates = diagonal[self.inverse]
            self.renormalized_energy_cm = tuple(renormalized)
        super().__init__(dtype=np.dtype(float), shape=(states.size, states.size))

    def _rows(self, first, last):
        n = self.states.size
        i = np.arange(first, last)[:, None]
        j = np.arange(n)[None, :]
        high = np.maximum(i, j)
        delta = abs(self.energy[i] - self.energy[j])
        logarithm = self._log_pair[high] - delta / self.alpha[high]
        logarithm += np.where(i > j, self.log_pi[i] - self.log_pi[j], 0.0)
        logarithm = np.where(i == j, -np.inf, logarithm)
        with np.errstate(over="raise", under="ignore", invalid="raise"):
            return np.exp(logarithm) * self.collision_frequency_s1

    def _action(self, vector, transpose=False):
        if self._delegate is not None:
            return self._delegate.rmatvec(vector) if transpose else self._delegate @ vector
        vector = np.asarray(vector, float).reshape(-1)[self.order]
        if not np.all(np.isfinite(vector)):
            raise ValueError("finite Krylov vector required")
        vector = vector - vector[0] if transpose else vector - vector[self._anchor] * self._thermal
        result = self._diagonal * vector
        for first in range(0, self.states.size, self.block_size):
            last = min(first + self.block_size, self.states.size)
            rows = self._rows(first, last)
            if transpose:
                result += rows.T @ vector[first:last]
            else:
                result[first:last] += rows @ vector
        if not np.all(np.isfinite(result)):
            raise FloatingPointError(
                "energy-dependent collision action exceeds floating-point range"
            )
        return result[self.inverse]

    def _matvec(self, vector):
        return self._action(vector)

    def _rmatvec(self, vector):
        return self._action(vector, True)

    def _matmat(self, values):
        return np.column_stack([self._action(v) for v in values.T])

    @property
    def connectivity(self):
        if not self.collision_frequency_s1:
            return coo_matrix(self.shape).tocsc()
        a, b = self.order[:-1], self.order[1:]
        return coo_matrix(
            (np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), shape=self.shape
        ).tocsc()

    def dense_matrix(self, *, maximum_states=128):
        if self.states.size > maximum_states:
            raise ValueError("dense assembly exceeds explicit state budget")
        if self._delegate is not None:
            return self._delegate.dense_matrix(maximum_states=maximum_states)
        matrix = self._rows(0, self.states.size)
        np.fill_diagonal(matrix, self._diagonal)
        return matrix[np.ix_(self.inverse, self.inverse)]
