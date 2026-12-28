"""Self-consistent molecular transition densities and an atomistic metal."""

from dataclasses import dataclass

import numpy as np

from .omega_fqfmu import _gaussian_pairs, _solve_response


@dataclass(frozen=True)
class MolecularTransitionResponse:
    energies_hartree: np.ndarray
    dipoles_au: np.ndarray
    metal_couplings: np.ndarray
    damping_hartree: float
    core_couplings: np.ndarray | None = None

    @classmethod
    def from_mapping(cls, data):
        return cls(np.asarray(data["energies_hartree"], dtype=float),
                   np.asarray(data["dipoles_au"], dtype=float),
                   np.asarray(data["metal_couplings"], dtype=float),
                   float(data["damping_hartree"]),
                   None if data.get("core_couplings") is None else
                   np.asarray(data["core_couplings"], dtype=float))


def transition_multipole_matrix(points, weights, density, atoms, charge_width, dipole_width):
    """Integrate the metal multipole potentials over real transition charge densities.

    The returned columns are all metal charges, then the three dipole
    components at each metal atom. All positions, weights and densities
    are in atomic units.
    """
    points = np.asarray(points, dtype=float)
    weights = np.asarray(weights, dtype=float)
    density = np.asarray(density, dtype=float)
    atoms = np.asarray(atoms, dtype=float)
    if (points.ndim != 2 or points.shape[1:] != (3,) or atoms.ndim != 2
            or atoms.shape[1:] != (3,) or len(atoms) == 0
            or weights.shape != (len(points),) or density.ndim != 2
            or density.shape[1] != len(points) or np.any(weights <= 0)
            or not all(np.isfinite(v).all() for v in (points, weights, density, atoms))
            or not np.isfinite([charge_width, dipole_width]).all()
            or min(charge_width, dipole_width) <= 0):
        raise ValueError("Malformed transition-density grid or metal coordinates")
    weighted = density * weights
    if np.any(abs(weighted.sum(axis=1)) > 1e-6 * np.sum(abs(weighted), axis=1)):
        raise ValueError("Transition density grid does not conserve charge")
    couplings = np.zeros((len(density), len(atoms)*4))
    for start in range(0, len(points), 2048):
        region = slice(start, start+2048)
        q, _, _ = _gaussian_pairs(points[region], atoms, charge_width, 1)
        _, d, _ = _gaussian_pairs(points[region], atoms, dipole_width, 2)
        couplings[:, :len(atoms)] += weighted[:, region] @ q
        couplings[:, len(atoms):] -= weighted[:, region] @ d.reshape(len(q), -1)
    return weighted @ points, couplings


def solve_feedback(matrix, source, laplacian, alpha, field, frequency, molecule, solver,
                   core_factors=None, matrix_diagonal=None):
    """Eliminate the metal multipoles from the coupled linear response.

    Uses the full transition-charge coupling in the supplied finite
    molecular subspace. The real transition densities define the same
    coupling in both directions.
    """
    n = laplacian.shape[0]
    energies = molecule.energies_hartree
    couplings = molecule.metal_couplings
    dipoles = molecule.dipoles_au
    damping = molecule.damping_hartree
    if (energies.ndim != 1 or not len(energies) or couplings.shape != (len(energies), 4*n)
            or dipoles.shape != (len(energies), 3) or np.any(energies <= 0)
            or not all(np.isfinite(v).all() for v in (energies, couplings, dipoles))
            or not np.isfinite(damping) or damping < 0):
        raise ValueError("Incompatible molecular transition response")
    photon = complex(frequency, damping)
    if np.any(energies == photon):
        raise ValueError("An undamped molecular excitation pole lies at the optical frequency")
    susceptibility = 1/(energies-photon) + 1/(energies+photon)
    source_from_molecule = np.vstack((
        laplacian @ couplings[:, :n].T,
        np.broadcast_to(alpha, (3*n,))[:, None] * couplings[:, n:].T,
    ))
    ncore = matrix.shape[0] - 4*n
    if ncore:
        core_couplings = np.asarray(molecule.core_couplings, dtype=float)
        factors = np.asarray(core_factors, dtype=complex)
        if (core_couplings.shape != (len(energies), ncore)
                or not np.isfinite(core_couplings).all()
                or factors.shape not in ((), (ncore,)) or not np.isfinite(factors).all()):
            raise ValueError("Molecular response needs matching dielectric-core couplings")
        couplings = np.column_stack((couplings, core_couplings))
        source_from_molecule = np.vstack((
            source_from_molecule, (core_couplings * factors).T,
        ))
    elif molecule.core_couplings is not None:
        raise ValueError("Core couplings supplied without a dielectric core")
    solved = _solve_response(matrix, np.column_stack((source, source_from_molecule)),
                             solver, matrix_diagonal)
    bare_metal = solved[:, 0]
    reaction = solved[:, 1:]
    schur = np.eye(len(energies)) - susceptibility[:, None] * (couplings @ reaction)
    molecular = np.linalg.solve(schur, susceptibility * (dipoles @ field - couplings @ bare_metal))
    return bare_metal - reaction @ molecular, molecular @ dipoles


def transition_core_couplings(points, weights, density, core):
    """Use the existing optical boundary projection for transition densities.

    Electronic-grid points, weights and charge transition densities are in
    atomic units. Significant density inside the continuum is not discarded:
    the existing boundary owner rejects overlapping point distributions.
    No metal atom may be represented in both the explicit and continuum parts.
    """
    from .dielectric_core import ellipsoid_core_projections, sphere_core_projections

    points = np.asarray(points, dtype=float)
    weights = np.asarray(weights, dtype=float)
    density = np.asarray(density, dtype=float)
    if (points.ndim != 2 or points.shape[1:] != (3,) or not len(points)
            or weights.shape != (len(points),) or density.ndim != 2
            or density.shape[1] != len(points) or not len(density)
            or np.any(weights <= 0)
            or not all(np.isfinite(v).all() for v in (points, weights, density))):
        raise ValueError("Malformed molecular transition grid")
    weighted = density * weights
    if np.any(abs(weighted.sum(axis=1)) > 1e-6 * np.sum(abs(weighted), axis=1)):
        raise ValueError("Transition density grid does not conserve charge")
    answer = None
    for start in range(0, len(points), 2048):
        section = slice(start, start + 2048)
        controls = (core["lmax"], core["quadrature_order"], points[section],
                    np.empty((0, 3)), 1e-8, 1e-8, _gaussian_pairs)
        if core["model"] == "sphere":
            projections = sphere_core_projections(
                core["center_bohr"], core["radius_bohr"], *controls)
        elif core["model"] == "epoc_ellipsoid":
            projections = ellipsoid_core_projections(
                core["center_bohr"], core["semiaxes_bohr"], core["rotation"], *controls)
        else:
            raise ValueError("Unknown optical dielectric core")
        contribution = weighted[:, section] @ projections[0][:, :len(points[section])].T
        answer = contribution if answer is None else answer + contribution
    return answer
