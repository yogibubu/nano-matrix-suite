"""Nonuniform optical perturbations on molecular transition densities."""

from pathlib import Path

import numpy as np

from .omega_fqfmu import HARTREE_NM, _gaussian_pairs, omega_fqfmu_fields


OPTICAL_REQUEST_SCHEMA = "matrix.trinity.optical_response.v1"


def optical_potential(points_bohr, field, origin_bohr, sites_bohr,
                      charges, dipoles, charge_width, dipole_width):
    """Electric potential in atomic units, with the exp(-i omega t) convention.

    The sources are induced charges and dipoles, not a local field sampled
    once at the molecule. Subtract the potential at the common origin.
    """
    points = np.asarray(points_bohr, dtype=float)
    sites = np.asarray(sites_bohr, dtype=float)
    origin = np.asarray(origin_bohr, dtype=float)
    field = np.asarray(field, dtype=complex)
    charges = np.asarray(charges, dtype=complex)
    dipoles = np.asarray(dipoles, dtype=complex)
    if (points.ndim != 2 or points.shape[1] != 3 or sites.ndim != 2
            or sites.shape[1] != 3 or origin.shape != (3,) or field.shape != (3,)
            or charges.shape != (len(sites),) or dipoles.shape != (len(sites), 3)):
        raise ValueError("Incompatible Cartesian grid or optical multipoles")
    if (not all(np.isfinite(a).all() for a in (points, sites, origin, field, charges, dipoles))
            or not np.isfinite([charge_width, dipole_width]).all()
            or min(charge_width, dipole_width) <= 0):
        raise ValueError("Optical grid, fields and source widths must be finite")
    homogeneous = -(points - origin) @ field
    if not len(sites):
        return homogeneous
    refs = origin[None, :]
    v0, _, _ = _gaussian_pairs(refs, sites, charge_width, 1)
    _, g0, _ = _gaussian_pairs(refs, sites, dipole_width, 2)
    reference = (v0 @ charges - np.einsum("pij,ij->p", g0, dipoles))[0]
    for start in range(0, len(points), 2048):
        section = slice(start, start + 2048)
        homogeneous[section] -= reference
        for first in range(0, len(sites), 1024):
            sources = slice(first, first + 1024)
            kernel, _, _ = _gaussian_pairs(points[section], sites[sources], charge_width, 1)
            _, gradient, _ = _gaussian_pairs(points[section], sites[sources], dipole_width, 2)
            homogeneous[section] += kernel @ charges[sources]
            homogeneous[section] -= np.einsum("pij,ij->p", gradient, dipoles[sources])
    return homogeneous


def transition_couplings(weights_bohr3, transition_charge_density, potentials):
    """Contract neutral signed electronic transition charge densities with potentials.

    Densities have shape (state, point) and potentials have shape (..., point).
    The input is charge density, with the electronic sign already included.
    """
    weights = np.asarray(weights_bohr3, dtype=float)
    density = np.asarray(transition_charge_density)
    potentials = np.asarray(potentials, dtype=complex)
    if (weights.ndim != 1 or density.ndim != 2 or density.shape[1] != weights.size
            or not potentials.ndim or potentials.shape[-1] != weights.size
            or not np.all(np.isfinite(weights) & (weights > 0))
            or np.iscomplexobj(density) or not np.isfinite(density).all()
            or not np.isfinite(potentials).all()):
        raise ValueError("Transition densities and optical potentials require the same finite grid")
    weighted = density * weights
    if np.any(abs(weighted.sum(axis=1)) > 1e-6 * np.sum(abs(weighted), axis=1)):
        raise ValueError("Transition density grid does not conserve charge")
    return potentials @ weighted.T


def optical_ao_matrices(weights_bohr3, ao_values, potentials):
    """Project scalar electric potentials into real molecular atomic orbitals.

    The electronic perturbation is minus the potential. AO arrays are
    evaluated in the geometry and ordering of the user's response backend.
    """
    weights = np.asarray(weights_bohr3, dtype=float)
    orbitals = np.asarray(ao_values, dtype=float)
    potential = np.asarray(potentials, dtype=complex)
    if (weights.ndim != 1 or orbitals.ndim != 2 or orbitals.shape[0] != weights.size
            or not potential.ndim or potential.shape[-1] != weights.size
            or not np.all(np.isfinite(weights) & (weights > 0))
            or not np.isfinite(orbitals).all() or not np.isfinite(potential).all()):
        raise ValueError("AO amplitudes and optical potentials require the same finite grid")
    return -np.einsum("pi,...p,pj->...ij", orbitals, potential * weights, orbitals,
                      optimize=True)


def write_gdv_optical_operators(path, matrices):
    """Export three real channels in the AO ordering of the GDV checkpoint."""
    matrices = np.asarray(matrices)
    if (matrices.ndim != 3 or matrices.shape[0] != 3 or matrices.shape[1] == 0
            or matrices.shape[1] != matrices.shape[2] or np.iscomplexobj(matrices)
            or not np.isfinite(matrices).all()
            or not np.allclose(matrices, matrices.transpose(0, 2, 1), atol=1e-12, rtol=0)):
        raise ValueError("GDV requires three real symmetric optical AO operators")
    nbasis = matrices.shape[1]
    row, col = np.tril_indices(nbasis)
    np.savetxt(path, matrices[:, row, col].reshape(-1), header=str(nbasis),
               comments="", fmt="%.17e")


def restricted_optical_response(a, b, operators_ov, photon_hartree, damping_hartree):
    """Damped restricted response of real orbitals to arbitrary optical channels.

    The singlet Casida blocks are compatible with PySCF TDHF/TDDFT
    `get_ab()`. Operators are occupied-by-virtual blocks in the same basis.
    Input optical channels may be complex. Reciprocity uses a transpose.
    """
    a = np.asarray(a)
    b = np.asarray(b)
    operators = np.asarray(operators_ov, dtype=complex)
    if (operators.ndim != 3 or a.shape != operators.shape[1:]*2 or b.shape != a.shape
            or np.iscomplexobj(a) or np.iscomplexobj(b) or not np.isfinite(a).all()
            or not np.isfinite(b).all() or not np.isfinite(operators).all()
            or not np.isfinite([photon_hartree, damping_hartree]).all()
            or min(photon_hartree, damping_hartree) < 0):
        raise ValueError("Incompatible restricted optical-response blocks")
    size = int(np.prod(operators.shape[1:]))
    a = a.reshape(size, size)
    b = b.reshape(size, size)
    photon = complex(photon_hartree, damping_hartree)
    shift = photon * np.eye(size)
    casida = np.block([[a - shift, b], [b, a + shift]])
    rhs = np.sqrt(2) * operators.reshape(len(operators), size).T
    rhs = np.vstack((rhs, rhs))
    return rhs.T @ np.linalg.solve(casida, rhs)


def projected_optical_response(energies_hartree, drive, reciprocal, photon_hartree,
                               damping_hartree):
    """Retarded spectral response between two (possibly complex) optical channels.

    Drive and reciprocal couplings are bilinear in their optical potentials.
    For real transition densities, conjugation of the electronic transition
    matrix element is already effected by using the same real density.
    """
    levels = np.asarray(energies_hartree, dtype=float)
    drive = np.asarray(drive, dtype=complex)
    reciprocal = np.asarray(reciprocal, dtype=complex)
    if (levels.ndim != 1 or not levels.size or drive.shape != levels.shape
            or reciprocal.shape != levels.shape or not np.isfinite(levels).all()
            or np.any(levels <= 0) or not np.isfinite(drive).all()
            or not np.isfinite(reciprocal).all()
            or not np.isfinite([photon_hartree, damping_hartree]).all()
            or min(photon_hartree, damping_hartree) < 0):
        raise ValueError("Spectral response requires positive excitation energies and finite optical inputs")
    photon = complex(photon_hartree, damping_hartree)
    if np.any(levels == photon):
        raise ValueError("An undamped excitation pole lies at the laser frequency")
    return np.sum(drive * reciprocal * (1 / (levels - photon) + 1 / (levels + photon)))


def run_optical_response(request_path, config):
    """Run the electronic response to two spatially resolved optical channels."""
    model = config["omega_fqfmu"].copy()
    wavelengths = [float(config["laser_nm"]), float(config["reciprocal_nm"])]
    polarization = np.asarray([model.pop("incident"), model.pop("detector")], dtype=float)
    if polarization.shape != (2, 3, 2):
        raise ValueError("Supply real/imaginary pairs for each optical polarization")
    polarization = polarization[:, :, 0] + 1j * polarization[:, :, 1]
    origin = np.asarray(model.pop("probe_bohr"), dtype=float)
    if model.get("core") is not None:
        raise ValueError("The electronic optical potential requires explicit metal sources")
    metal = omega_fqfmu_fields(wavelengths, **model, probe_bohr=origin,
                              polarization=polarization, return_response=True)
    material = model["material"]
    with np.load(Path(request_path).parent / config["ao_data"]) as data:
        points = data["points_bohr"]
        potentials = np.array([
            optical_potential(points, field, origin, model["atoms_bohr"],
                              metal.charge[i], metal.dipoles[i],
                              material["charge_width"], material["dipole_width"])
            for i, field in enumerate(polarization)
        ])
        uniform = -(metal.fields @ (points - origin).T)
        operators = optical_ao_matrices(data["weights_bohr3"], data["ao_values"],
                                        np.vstack((potentials, uniform)))
        occupied = data["occupied_coefficients"]
        virtual = data["virtual_coefficients"]
        result = restricted_optical_response(
            data["casida_a"], data["casida_b"], occupied.T @ operators @ virtual,
            HARTREE_NM / wavelengths[0], float(config["damping_hartree"]),
        )
    return {
        "schema": "matrix.trinity.optical_response_result.v1",
        "laser_nm": wavelengths[0], "reciprocal_nm": wavelengths[1],
        "nonuniform_response_bohr3": [result[1, 0].real, result[1, 0].imag],
        "uniform_response_bohr3": [result[3, 2].real, result[3, 2].imag],
    }
