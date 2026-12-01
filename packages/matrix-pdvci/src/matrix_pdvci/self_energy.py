"""Energy-dependent Feshbach self energies for PDVCI diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SelfEnergyEvaluation:
    energy: complex
    sigma: np.ndarray
    derivative: np.ndarray


def feshbach_self_energy(
    hamiltonian: np.ndarray,
    selected: np.ndarray,
    external: np.ndarray,
    energy: complex,
    *,
    broadening: float = 0.0,
) -> SelfEnergyEvaluation:
    """Evaluate Sigma(E)=H_PQ(E-H_QQ)^-1 H_QP and its derivative.

    The optional positive broadening evaluates the retarded resolvent at
    ``E + i broadening``.  For bound-state calculations the default is real.
    """
    matrix = np.asarray(hamiltonian, dtype=complex)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Hamiltonian must be square")
    from .operators import _validate_hamiltonian
    _validate_hamiltonian(matrix)
    def indices(values):
        raw = np.asarray(values)
        if (raw.ndim != 1 or (raw.size and raw.dtype.kind not in "iu")
                or np.any(raw < 0) or np.any(raw >= len(matrix))
                or len(np.unique(raw)) != len(raw)):
            raise ValueError("P and Q require unique in-range integer indices")
        return raw.astype(int)
    selected, external = indices(selected), indices(external)
    if not np.isfinite(broadening) or broadening < 0.0:
        raise ValueError("broadening must be finite and nonnegative")
    spectral_energy = complex(energy) + 1j * broadening
    if not np.isfinite(spectral_energy):
        raise ValueError("resolvent energy must be finite")
    if set(selected).intersection(external):
        raise ValueError("P and Q spaces must be disjoint")
    if not len(external):
        zero = np.zeros((len(selected), len(selected)), dtype=complex)
        return SelfEnergyEvaluation(spectral_energy, zero, zero.copy())
    h_pq = matrix[np.ix_(selected, external)]
    h_qp = matrix[np.ix_(external, selected)]
    h_qq = matrix[np.ix_(external, external)]
    # Apply the resolvent only to the coupling columns, never form its inverse.
    denominator = spectral_energy * np.eye(len(external), dtype=complex) - h_qq
    resolved = np.linalg.solve(denominator, h_qp)
    sigma = h_pq @ resolved
    derivative = -(h_pq @ np.linalg.solve(denominator, resolved))
    return SelfEnergyEvaluation(spectral_energy, sigma, derivative)


def quasiparticle_weight(
    derivative: np.ndarray,
    model_vector: np.ndarray,
) -> float:
    """Return [1-d Sigma/dE]^-1 projected on a normalized P-space root."""
    vector = np.asarray(model_vector, dtype=complex).reshape(-1)
    norm = np.vdot(vector, vector).real
    if norm <= 0.0:
        raise ValueError("model-space vector must have nonzero norm")
    vector = vector / np.sqrt(norm)
    slope = np.vdot(vector, np.asarray(derivative) @ vector)
    return float(np.real_if_close(1.0 / (1.0 - slope)))
