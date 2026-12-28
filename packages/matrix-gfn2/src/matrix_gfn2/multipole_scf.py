"""Restricted SCC convergence by modified Broyden mixing of atomic moments."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np
from scipy import linalg
from scipy.sparse.linalg import LinearOperator, gmres

from .density_solver import DensityBuildResult
from .multipole import AtomicMultipoles
from .scc import ShellPartition, fermi_occupations

_UPPER = np.triu_indices(3)
_QUADRUPOLE_WEIGHT = np.where(_UPPER[0] == _UPPER[1], 1.0, np.sqrt(2.0))


def scc_moment_vector(shell_charges: np.ndarray, multipoles: AtomicMultipoles) -> np.ndarray:
    quadrupoles = multipoles.quadrupoles_bohr2[:, _UPPER[0], _UPPER[1]]
    return np.concatenate((
        shell_charges,
        multipoles.dipoles_bohr.ravel(),
        (quadrupoles * _QUADRUPOLE_WEIGHT).ravel(),
    ))


def scc_mixing_weights(shells: int, atoms: int) -> np.ndarray:
    """Scale dipoles and quadrupoles in the secant fit, in atomic units."""
    weight = np.ones(shells + 9 * atoms)
    weight[shells:shells + 3 * atoms] = 2.0
    weight[shells + 3 * atoms:] = 0.5
    return weight


def atomic_density_guess(
    overlap: np.ndarray, partition: ShellPartition, electrons: int,
) -> np.ndarray:
    orbital_shell = np.asarray(partition.orbital_shell)
    occupations = np.asarray(partition.reference_population) / np.bincount(orbital_shell)
    populations = occupations[orbital_shell]
    populations *= electrons / np.sum(populations)
    return np.diag(populations / np.diag(overlap))


@dataclass(frozen=True)
class MultipoleSCFStep:
    fock: np.ndarray
    orbitals: DensityBuildResult
    density_residual: float
    moment_residual: float
    energy_change: float
    energy: float
    biased: bool


def canonical_scc_step(
    density: np.ndarray,
    fock_and_energy: Callable[[np.ndarray], tuple[np.ndarray, float]],
    diagonalize: Callable[[np.ndarray], DensityBuildResult],
    moments: Callable[[np.ndarray], np.ndarray],
) -> MultipoleSCFStep:
    fock, energy = fock_and_energy(density)
    orbitals = diagonalize(fock)
    output = orbitals.density
    _, output_energy = fock_and_energy(output)
    residual = moments(output) - moments(density)
    return MultipoleSCFStep(
        fock, orbitals, float(np.max(np.abs(output - density))),
        float(np.linalg.norm(residual) / np.sqrt(residual.size)),
        abs(output_energy - energy), output_energy, False,
    )


def frontier_scf_bias(
    orbitals: DensityBuildResult, overlap: np.ndarray, electrons: int,
) -> np.ndarray:
    """Couple the frontier orbitals transiently to explore another SCC basin."""
    homo = electrons // 2 - 1
    gap = orbitals.orbital_energies[homo + 1] - orbitals.orbital_energies[homo]
    vectors = overlap @ orbitals.orbital_coefficients[:, homo:homo + 2]
    coupling = np.outer(vectors[:, 0], vectors[:, 1])
    return 4.0 * gap * (coupling + coupling.T)


def _semicanonical_orbitals(
    occupied: np.ndarray, virtual: np.ndarray, fock: Callable[[np.ndarray], np.ndarray],
) -> DensityBuildResult:
    density = 2.0 * occupied @ occupied.T
    actual_fock = fock(density)
    occupied_e, occ_vectors = linalg.eigh(occupied.T @ actual_fock @ occupied)
    virtual_e, virt_vectors = linalg.eigh(virtual.T @ actual_fock @ virtual)
    return DensityBuildResult(
        density, "diagonalization", 0, False, 0.0,
        orbital_energies=np.concatenate((occupied_e, virtual_e)),
        orbital_coefficients=np.column_stack((occupied @ occ_vectors, virtual @ virt_vectors)),
    )


def newton_scc_orbitals(
    orbitals: DensityBuildResult,
    electrons: int,
    fock: Callable[[np.ndarray], np.ndarray],
    *,
    temperature_kelvin: float = 0.,
) -> DensityBuildResult | None:
    """Precondition a numerically idempotent reference by its orbital gaps.

    A finite electronic temperature need not imply fractional occupations in
    a gapped system. Eligibility uses the actual Fermi occupations; fractional
    references remain on their finite-temperature fixed-point solver.
    """
    occupied_count = electrons // 2
    if electrons % 2 or not 0 < occupied_count < len(orbitals.orbital_energies):
        return None
    occupations = fermi_occupations(
        orbitals.orbital_energies, electrons,
        temperature_kelvin=temperature_kelvin,
    )
    expected = np.r_[np.full(occupied_count, 2.),
                     np.zeros(len(occupations)-occupied_count)]
    if np.max(abs(occupations-expected)) > 1e-12:
        return None
    occupied = orbitals.orbital_coefficients[:, :occupied_count]
    virtual = orbitals.orbital_coefficients[:, occupied_count:]
    energies = orbitals.orbital_energies
    gaps = energies[None, occupied_count:] - energies[:occupied_count, None]
    if not gaps.size or np.min(gaps) <= 1e-6:
        return None
    density = orbitals.density
    initial_fock = fock(density)
    gradient = occupied.T @ initial_fock @ virtual

    def apply(flat_rotation):
        rotation = flat_rotation.reshape(gaps.shape)
        half = 2.0 * occupied @ rotation @ virtual.T
        direction = half + half.T
        # A directional derivative of the same SCC Fock avoids building a
        # dense orbital Hessian and does not require more diagonalizations.
        scale = 1e-4 / max(np.linalg.norm(direction), 1e-12)
        plus = fock(density + scale * direction)
        minus = fock(density - scale * direction)
        response = (plus - minus) / (2 * scale)
        return (rotation + (occupied.T @ response @ virtual) / gaps).ravel()

    operator = LinearOperator((gaps.size, gaps.size), matvec=apply, dtype=float)
    rotation, status = gmres(
        operator, (-gradient / gaps).ravel(), rtol=0.005, atol=1e-10,
        restart=min(32, gaps.size), maxiter=2,
    )
    if status != 0 or np.linalg.norm(rotation) > 0.25:
        return None
    rotation = rotation.reshape(gaps.shape)
    new_occupied = occupied + virtual @ rotation.T
    new_virtual = virtual - occupied @ rotation

    def orthonormalize(block, metric):
        cholesky = linalg.cholesky(metric, lower=True, check_finite=False)
        return linalg.solve_triangular(cholesky, block.T, lower=True).T

    new_occupied = orthonormalize(new_occupied, np.eye(occupied_count) + rotation @ rotation.T)
    new_virtual = orthonormalize(new_virtual, np.eye(gaps.shape[1]) + rotation.T @ rotation)
    return _semicanonical_orbitals(new_occupied, new_virtual, fock)


def multipole_broyden_steps(
    density: np.ndarray,
    fock_and_energy: Callable[[np.ndarray], tuple[np.ndarray, float]],
    diagonalize: Callable[[np.ndarray], DensityBuildResult],
    moments: Callable[[np.ndarray], np.ndarray],
    maximum_cycles: int,
    *,
    damping: float = 0.1,
    history: int = 80,
    frontier_bias: np.ndarray | None = None,
    mixing_weights: np.ndarray | None = None,
) -> Iterator[MultipoleSCFStep]:
    """Apply modified Broyden mixing to shell charges, dipoles, and quadrupoles.

    The multisecant update follows Johnson, Phys. Rev. B 38, 12807 (1988).

    AO moments are affine in the density. Lifting the same update coefficients
    to the AO density preserves their algebraic relation and reuses the normal
    SCC Fock builder. The accepted orbitals always come from a physical Fock.
    """
    moment_secants: list[np.ndarray] = []
    density_secants: list[np.ndarray] = []
    regularizers: list[float] = []
    previous_density = previous_update = previous_residual = None
    cached_state = fock_and_energy(density)
    previous_energy = cached_state[1]
    input_moments = moments(density)
    bias_cycles = 44 if frontier_bias is not None else 0
    for cycle in range(maximum_cycles):
        fock, energy = cached_state
        biased = cycle < bias_cycles
        if biased:
            fock = fock + (1.0 - cycle / (bias_cycles + 1)) * frontier_bias
        elif bias_cycles and cycle == bias_cycles:
            moment_secants.clear()
            density_secants.clear()
            regularizers.clear()
            previous_residual = None
        orbitals = diagonalize(fock)
        updated = orbitals.density
        update = updated - density
        residual = moments(updated) - input_moments
        norm = float(np.linalg.norm(residual))
        energy_change = abs(energy - previous_energy)
        yield MultipoleSCFStep(
            fock, orbitals, float(np.max(np.abs(update))),
            float(norm / np.sqrt(residual.size)), energy_change, energy, biased,
        )
        if mixing_weights is not None:
            residual *= mixing_weights
            norm = float(np.linalg.norm(residual))
        if previous_residual is not None:
            secant = residual - previous_residual
            length = float(np.linalg.norm(secant))
            if length > 1e-14:
                moment_secants.append(secant / length)
                density_secants.append(
                    (density - previous_density + damping * (update - previous_update)) / length
                )
                weight = np.clip(0.01 / max(norm, 1e-15), 1.0, 1e5)
                regularizers.append((0.01 / weight) ** 2)
                if len(moment_secants) > history:
                    del moment_secants[0], density_secants[0], regularizers[0]
        step = damping * update
        if moment_secants:
            secants = np.asarray(moment_secants)
            gram = secants @ secants.T + np.diag(regularizers)
            coefficients = linalg.solve(
                gram, secants @ residual, assume_a="pos", check_finite=False,
            )
            updates = np.asarray(density_secants).reshape(len(coefficients), -1)
            step -= (coefficients @ updates).reshape(density.shape)
        # A secant extrapolation may leave the domain of the unchanged
        # electronic functional. Reduce the numerical update; never clip
        # atomic charges or alter the functional parameters.
        trial_state = None
        scale = 1.0
        for _ in range(12):
            trial_density = density + scale * step
            try:
                trial_state = fock_and_energy(trial_density)
            except ValueError as error:
                if str(error) != "D4 effective nuclear charge plus partial charge must be positive":
                    raise
                scale *= 0.5
                continue
            break
        if trial_state is None:
            trial_density = density + damping * update
            trial_state = fock_and_energy(trial_density)
        previous_density, previous_update, previous_residual = density, update, residual
        if scale != 1.0:
            moment_secants.clear()
            density_secants.clear()
            regularizers.clear()
            previous_residual = None
        previous_energy = energy
        density = trial_density
        cached_state = trial_state
        input_moments = moments(density)
