"""Sine-DVR kinetic matrix for a mass-weighted bounded coordinate."""

from __future__ import annotations

import numpy as np
from scipy.fft import dstn, idstn
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator

from symmetric_qim_dvr import KINETIC_CM


def one_dimensional_sine_kinetic(grid: np.ndarray, halfwidth: float) -> csr_matrix:
    count = len(grid)
    expected = np.linspace(-halfwidth, halfwidth, count + 2)[1:-1]
    if not np.allclose(grid, expected, rtol=0, atol=1e-12):
        raise ValueError("sine DVR requires the interior Dirichlet grid")
    indices = np.arange(1, count + 1)
    transform = np.sqrt(2 / (count + 1)) * np.sin(
        np.pi * np.outer(indices, indices) / (count + 1))
    eigenvalues = KINETIC_CM * (np.pi * indices / (2 * halfwidth))**2
    matrix = (transform * eigenvalues) @ transform.T
    return csr_matrix(.5 * (matrix + matrix.T))


def three_dimensional_sine_hamiltonian(
    grids: list[np.ndarray], widths: tuple[float, float, float],
    potential: np.ndarray,
) -> LinearOperator:
    """Apply the separable sine kinetic energy without forming its dense Kronecker sum."""
    shape = tuple(len(grid) for grid in grids)
    if len(shape) != 3 or np.prod(shape) != len(potential):
        raise ValueError("three-dimensional potential has the wrong shape")
    kinetic_eigenvalues = []
    for grid, width in zip(grids, widths):
        count = len(grid)
        expected = np.linspace(-width, width, count + 2)[1:-1]
        if not np.allclose(grid, expected, rtol=0, atol=1e-12):
            raise ValueError("sine DVR requires the interior Dirichlet grid")
        quantum = np.arange(1, count + 1)
        kinetic_eigenvalues.append(KINETIC_CM * (np.pi * quantum / (2 * width))**2)
    spectrum = (kinetic_eigenvalues[0][:, None, None]
                + kinetic_eigenvalues[1][None, :, None]
                + kinetic_eigenvalues[2][None, None, :])
    potential_grid = potential.reshape(shape)

    def apply(vector: np.ndarray) -> np.ndarray:
        wavefunction = vector.reshape(shape)
        spectral = dstn(wavefunction, type=1, norm="ortho")
        kinetic = idstn(spectrum * spectral, type=1, norm="ortho")
        return (kinetic + potential_grid * wavefunction).ravel()

    size = len(potential)
    return LinearOperator((size, size), matvec=apply, dtype=np.float64)
