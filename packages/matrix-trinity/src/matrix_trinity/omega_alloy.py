"""Atomistic optical response with material-specific charge and dipole response."""

import numpy as np
from scipy.special import expit

from .omega_fqfmu import (
    HARTREE_NM, MATERIAL_KEYS, MetalOpticalResponse, _gaussian_pairs, _solve_response,
)


def _pairs_by_material(left, right, left_type, right_type, left_width, right_width, derivative):
    shapes = ((), (3,), (3, 3))
    result = np.empty((len(left), len(right), *shapes[derivative]))
    for i, wi in enumerate(left_width):
        ia = np.flatnonzero(left_type == i)
        if not len(ia):
            continue
        for j, wj in enumerate(right_width):
            ja = np.flatnonzero(right_type == j)
            if len(ja):
                result[np.ix_(ia, ja)] = _gaussian_pairs(
                    left[ia], right[ja], np.hypot(wi, wj), 1 << derivative,
                )[derivative]
    return result


def _material_pairs(values, width, name):
    values = np.asarray(values, dtype=float)
    if (values.shape != (width, width) or not np.isfinite(values).all()
            or np.any(values <= 0) or not np.allclose(values, values.T, atol=1e-14, rtol=0)):
        raise ValueError(f"{name} must be a positive symmetric matrix over the materials")
    return values


def omega_fqfmu_alloy(wavelength_nm, *, atoms_bohr, probe_bohr, polarization,
                      species, site_species, pairs, solver="direct", return_response=False,
                      molecule=None):
    """Solve the species-resolved charge continuity and dipole equations.

    Species indices are zero-based. Junction parameters and interband
    neighbor cutoffs are given explicitly for each pair of species.
    """
    if solver == "matrix_free":
        raise ValueError("The matrix-free optical response currently requires a single metal")
    atoms = np.asarray(atoms_bohr, dtype=float)
    probes = np.asarray(probe_bohr, dtype=float)
    single_probe = probes.ndim == 1
    probes = np.atleast_2d(probes)
    site_type = np.asarray(site_species)
    wave = np.asarray(wavelength_nm, dtype=float)
    polarization = np.asarray(polarization, dtype=complex)
    if (atoms.ndim != 2 or atoms.shape[1:] != (3,) or not len(atoms)
            or probes.ndim != 2 or probes.shape[1:] != (3,) or not len(probes)
            or not np.isfinite(atoms).all() or not np.isfinite(probes).all()
            or site_type.shape != (len(atoms),) or site_type.dtype.kind not in "iu"
            or np.any(site_type < 0) or np.any(site_type >= len(species))):
        raise ValueError("Invalid metal sites, probes or species assignments")
    if polarization.shape == (3,):
        polarization = np.broadcast_to(polarization, (wave.size, 3))
    if (polarization.shape != (wave.size, 3) or not np.isfinite(polarization).all()
            or not np.isfinite(wave).all() or np.any(wave <= 0)):
        raise ValueError("Expected finite wavelengths and Cartesian polarizations")

    parameters = np.asarray([[s["material"][key] for key in MATERIAL_KEYS] for s in species])
    if not np.all(np.isfinite(parameters) & (parameters > 0)):
        raise ValueError("All optical material parameters must be finite and positive")
    tables = [np.asarray(s["optical_constants"], dtype=float) for s in species]
    for table in tables:
        if (table.ndim != 2 or table.shape[1] != 3 or len(table) < 2
                or not np.isfinite(table).all() or np.any(table[:, 1:] < 0)
                or np.any(np.diff(table[:, 0]) <= 0)
                or np.any(wave < table[0, 0]) or np.any(wave > table[-1, 0])):
            raise ValueError("Species optical constants must cover the optical wavelengths")

    distance = np.linalg.norm(atoms[:, None, :] - atoms, axis=2)
    n = len(atoms)
    if np.count_nonzero(distance < 1e-8) != n:
        raise ValueError("Metal sites must be distinct")
    site_pairs = np.ix_(site_type, site_type)
    nearest, steepness, scale, interband_cutoff = (
        _material_pairs(pairs[key], len(species), key)[site_pairs]
        for key in ("neighbor_distance", "fermi_steepness", "fermi_scale", "interband_cutoff")
    )
    area = parameters[site_type, 3]
    contact = np.zeros_like(distance)
    np.divide(area[:, None] * expit(-steepness * (distance / (nearest * scale) - 1)),
              distance, out=contact, where=distance > 0)
    indicators = (site_type[:, None] == np.arange(len(species))).astype(int)
    fractions = (distance <= interband_cutoff) @ indicators
    fractions = fractions / fractions.sum(axis=1, keepdims=True)

    charge_width, dipole_width = parameters[:, 8:10].T
    metal_pairs = atoms, atoms, site_type, site_type
    qq = _pairs_by_material(*metal_pairs, charge_width, charge_width, 0)
    qq[np.diag_indices(n)] = parameters[site_type, 7]
    qm = -_pairs_by_material(*metal_pairs, charge_width, dipole_width, 1).reshape(n, 3*n)
    mm = -_pairs_by_material(*metal_pairs, dipole_width, dipole_width, 2)
    mm[np.diag_indices(n)] = 0
    mm = mm.transpose(0, 2, 1, 3).reshape(3*n, 3*n)
    coulomb = np.block([[qq, qm], [qm.T, mm]])
    probe_pairs = probes, atoms, np.zeros(len(probes), dtype=int), site_type, [0.]
    gradient = _pairs_by_material(*probe_pairs, charge_width, 1)
    hessian = _pairs_by_material(*probe_pairs, dipole_width, 2)

    fields = np.empty((wave.size, len(probes), 3), dtype=complex)
    charges = np.empty((wave.size, n), dtype=complex)
    dipoles = np.empty((wave.size, n, 3), dtype=complex)
    moments = np.empty((wave.size, 3), dtype=complex)
    extinction = np.empty(wave.size)
    molecule_dipoles = None if molecule is None else np.empty((wave.size, 3), dtype=complex)
    for k, wavelength in enumerate(wave.flat):
        frequency = HARTREE_NM / wavelength
        tau, plasma, density = parameters[:, :3].T
        wd = frequency * (frequency + 1j / tau)
        mobility = (plasma**2 / (2 * np.pi * (1/tau - 1j*frequency)))[site_type]
        conductance = mobility[:, None] * contact
        conductance = (conductance + conductance.T) / 2
        laplacian = (np.diag(conductance.sum(axis=1)) - conductance) / mobility[:, None]
        epsilon = np.array([complex(np.interp(wavelength, t[:, 0], t[:, 1]),
                                    np.interp(wavelength, t[:, 0], t[:, 2]))**2 for t in tables])
        bulk_alpha = (epsilon - 1 + plasma**2 / wd) / (4 * np.pi * density)
        if np.any(abs(bulk_alpha) < 1e-30):
            raise ValueError("Vanishing species interband polarizability at the requested wavelength")
        alpha = (1 / (fractions @ (1 / bulk_alpha))).repeat(3)
        matrix = np.vstack((laplacian @ coulomb[:n], alpha[:, None] * coulomb[n:]))
        matrix[np.arange(n), np.arange(n)] += -1j*frequency / mobility
        matrix[np.arange(n, 4*n), np.arange(n, 4*n)] += 1
        field = polarization[k]
        rhs = np.r_[laplacian @ (atoms @ field), alpha * np.tile(field, n)]
        if molecule is None:
            response = _solve_response(matrix, rhs, solver)
        else:
            from .optical_feedback import solve_feedback

            response, molecule_dipoles[k] = solve_feedback(
                matrix, rhs, laplacian, alpha, field, frequency, molecule, solver,
            )
        charges[k] = response[:n]
        dipoles[k] = response[n:].reshape(n, 3)
        fields[k] = (field - np.einsum("i,pia->pa", charges[k], gradient)
                     + np.einsum("piab,ib->pa", hessian, dipoles[k]))
        moments[k] = charges[k] @ atoms + dipoles[k].sum(axis=0)
        if molecule_dipoles is not None:
            moments[k] += molecule_dipoles[k]
        norm = np.vdot(field, field).real
        extinction[k] = 4*np.pi*frequency/137.035999177 * np.vdot(
            field, moments[k],
        ).imag / norm if norm else 0
    fields = fields.reshape((*wave.shape, 3) if single_probe
                            else (*wave.shape, len(probes), 3))
    if not return_response:
        return fields
    return MetalOpticalResponse(fields, charges.reshape((*wave.shape, n)),
                                dipoles.reshape((*wave.shape, n, 3)),
                                moments.reshape((*wave.shape, 3)), extinction.reshape(wave.shape),
                                None if molecule_dipoles is None else
                                molecule_dipoles.reshape((*wave.shape, 3)))
