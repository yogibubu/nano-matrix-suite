"""Transition-seeded block Lanczos for sparse vibrational Hamiltonians."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from matrix_gf.harmonic import CM_PER_HARTREE


@dataclass(frozen=True)
class TransitionBlock:
    """Projected poles and optical vertices in the supplied modal measure."""

    energies_cm: np.ndarray
    outgoing: np.ndarray
    incoming: np.ndarray
    sector_dimensions: tuple[tuple[int, int], ...]

    def correlation(self, times_cm, *, energy_reference_cm=0.0):
        """Return <f|mu exp(-i H t) mu|i> on the conjugate-cm time grid."""
        times = np.asarray(times_cm, dtype=float)
        if times.ndim != 1 or not np.all(np.isfinite(times)):
            raise ValueError("one finite one-dimensional time array required")
        phase = np.exp(-1j * np.outer(times, self.energies_cm - energy_reference_cm))
        return np.einsum("tm,mfa,mb->tfab", phase, self.outgoing, self.incoming, optimize=True)

    def raman_tensor(self, laser_cm, shifts_cm, *, gamma_cm, ground_cm=0.0,
                     include_antiresonant=True):
        """Evaluate the Kramers–Heisenberg sum on a finite active space."""
        laser = np.asarray(laser_cm, dtype=float)
        shifts = np.asarray(shifts_cm, dtype=float)
        if (laser.ndim != 1 or shifts.shape != (self.outgoing.shape[1],)
                or not np.all(np.isfinite(laser)) or np.any(laser <= 0)
                or not np.all(np.isfinite(shifts)) or not np.isfinite(ground_cm)
                or not np.isfinite(gamma_cm) or gamma_cm <= 0):
            raise ValueError("positive laser frequencies and width, and one shift per band required")
        energy = self.energies_cm - ground_cm
        resonant = 1 / (energy[None, :] - laser[:, None] - 1j * gamma_cm)
        tensor = np.einsum("lm,mfa,mb->lfab", resonant, self.outgoing,
                           self.incoming, optimize=True)
        if include_antiresonant:
            anti = 1 / (energy[None, None, :] + laser[:, None, None]
                        - shifts[None, :, None] + 1j * gamma_cm)
            tensor += np.einsum("lfm,mfb,ma->lfab", anti, self.outgoing,
                                self.incoming, optimize=True)
        return CM_PER_HARTREE * tensor


def _sector_projection(matrix, sources, cap):
    center = 0.5 * (matrix.diagonal().min() + matrix.diagonal().max())
    basis = np.empty((matrix.shape[0], cap), dtype=np.float64, order="F")
    projected = np.empty((cap, cap), dtype=np.float64, order="F")
    size = 0

    def append(candidate, threshold):
        nonlocal size
        active = basis[:, :size]
        for _ in range(2):
            candidate -= active @ (active.T @ candidate)
        norm = np.linalg.norm(candidate)
        if norm > threshold:
            if size == cap:
                raise ValueError("dimension limit is smaller than the transition block rank")
            basis[:, size] = candidate / norm
            size += 1

    for source in sources.T:
        for part in (source.real, source.imag):
            norm = np.linalg.norm(part)
            if norm:
                append(part / norm, 1e-12)

    column = 0
    while column < size:
        direction = basis[:, column]
        image = matrix @ direction - center * direction
        projected[:column+1, column] = basis[:, :column+1].T @ image
        if size < cap:
            append(image, 1e-12 * max(1.0, np.linalg.norm(image)))
        column += 1
    if not size:
        return np.empty(0), basis[:, :0]
    values, rotation = eigh(projected[:size, :size], lower=False, check_finite=False)
    return values + center, basis[:, :size] @ rotation


def transition_block_lanczos(hamiltonian_cm, incoming, outgoing, *,
                              maximum_dimension_per_sector):
    """Project a real symmetric sparse H from its incoming optical block.

    Incoming columns are ket coordinate vectors. Outgoing columns of shape
    (configuration, band, polarization) are bra coefficients, with the
    caller's conjugation already applied. Disconnected CSR sectors are
    solved independently. Enlarge the limit to assess spectral convergence.
    """
    cap = maximum_dimension_per_sector
    if isinstance(cap, bool) or not isinstance(cap, (int, np.integer)) or cap < 1:
        raise ValueError("positive integer dimension limit required")
    matrix = csr_matrix(getattr(hamiltonian_cm, "matrix_cm", hamiltonian_cm), copy=True)
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    rows, cols = matrix.shape
    if (rows != cols or not rows or np.iscomplexobj(matrix.data)
            or not np.all(np.isfinite(matrix.data))):
        raise ValueError("a finite, nonempty real symmetric Hamiltonian is required")
    matrix = matrix.astype(np.float64, copy=False)
    difference = matrix - matrix.T
    scale = max(1.0, np.max(abs(matrix.data), initial=0.0))
    if np.max(abs(difference.data), initial=0.0) > 1e-12 * scale:
        raise ValueError("Hamiltonian is not symmetric")
    right = np.asarray(incoming, dtype=complex)
    left = np.asarray(outgoing, dtype=complex)
    if (right.ndim != 2 or not right.shape[1] or left.ndim != 3
            or left.shape[1] < 1 or left.shape[2] != right.shape[1]
            or right.shape[0] != rows or left.shape[0] != rows
            or not np.all(np.isfinite(right)) or not np.all(np.isfinite(left))):
        raise ValueError("matching finite incoming and outgoing transition vectors required")

    count, labels = connected_components(matrix, directed=False)
    order = np.argsort(labels, kind="stable")
    offsets = np.r_[0, np.bincount(labels, minlength=count).cumsum()]
    energies = []
    outs = []
    ins = []
    dimensions = []
    for first, last in zip(offsets[:-1], offsets[1:], strict=True):
        group = order[first:last]
        block = matrix[group][:, group]
        energy, vectors = _sector_projection(block, right[group], min(cap, len(group)))
        energies.append(energy)
        dimensions.append((len(group), len(energy)))
        ins.append(vectors.T @ right[group])
        projected = vectors.T @ left[group].reshape(len(group), -1)
        outs.append(projected.reshape(len(energy), *left.shape[1:]))
    return TransitionBlock(np.concatenate(energies), np.concatenate(outs),
                           np.concatenate(ins), tuple(dimensions))
