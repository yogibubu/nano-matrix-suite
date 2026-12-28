"""Quasistatic fluctuating charges and dipoles for a metal cluster.

Atomic units and exp(-i omega t) are used throughout the response equations.
Material parameters and optical constants are inputs to the model.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres
from scipy.special import erf, expit

try:
    from . import _sers_native
except ImportError:
    _sers_native = None  # The source-tree NumPy reference needs no build.


HARTREE_NM = 45.5633525
MATERIAL_KEYS = (
    "tau", "plasma_frequency", "atom_density", "area", "neighbor_distance",
    "fermi_steepness", "fermi_scale", "hardness", "charge_width", "dipole_width",
)


def interband_polarizability(w, epsilon, material):
    """Return the bulk interband response with a causal finite-cluster correction.

    The signed spectral weight is dimensionless per metal site; its energy and
    linewidth are in hartree. Omitting the mode preserves the published model.
    """
    tau, wp, density = (material[key] for key in ('tau', 'plasma_frequency', 'atom_density'))
    drude = 1 - wp**2 / (w * (w + 1j / tau))
    alpha = (epsilon - drude) / (4 * np.pi * density)
    mode = material.get('finite_cluster_lorentz')
    if mode is not None:
        try:
            energy, strength, width = (float(mode[key]) for key in
                                      ('energy_hartree', 'strength', 'linewidth_hartree'))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError('Require a finite-cluster Lorentz energy, strength and linewidth') from error
        if (not np.isfinite((energy, strength, width)).all()
                or energy <= 0 or width <= 0):
            raise ValueError('Finite-cluster Lorentz parameters must be finite with positive energy and linewidth')
        alpha += strength / (energy**2 - w**2 - 1j * width * w)
        if np.any(np.asarray(w) * np.imag(alpha) < -1e-12):
            raise ValueError('The completed finite-cluster interband response must remain passive')
    return alpha


def _kernel(vector, width):
    """Return the Gaussian Coulomb potential, gradient and Hessian."""
    r = np.linalg.norm(vector, axis=-1)
    x = r / width
    u = np.divide(vector, r[..., None], out=np.zeros_like(vector), where=r[..., None] > 0)
    pref = 2 / (np.sqrt(np.pi) * width)
    potential = np.full_like(r, pref)
    np.divide(erf(x), r, out=potential, where=r > 0)
    slope = pref * np.exp(-x**2)
    small = x < 0.02
    g = np.zeros_like(r)
    np.divide(slope - potential, r**2, out=g, where=~small)
    g = np.where(small, pref / width**2 * (-2/3 + x**2 * (2/5 + x**2 * (-1/7 + x**2/27))), g)
    b = np.where(small, pref / width**2 * x**2 * (4/5 + x**2 * (-4/7 + x**2 * 2/9)),
                 -2 * slope / width**2 - 3 * g)
    return potential, g[..., None] * vector, (g[..., None, None] * np.eye(3)
                                               + b[..., None, None] * u[..., :, None] * u[..., None, :])


def _gaussian_pairs(left, right, width, mask):
    if _sers_native is not None:
        return _sers_native.gaussian_pairs(left, right, width, mask)
    values = _kernel(left[:, None, :] - right, width)
    return tuple(value if mask & (1 << component) else None for component, value in enumerate(values))


@dataclass(frozen=True)
class MetalOpticalResponse:
    fields: np.ndarray
    charge: np.ndarray
    dipoles: np.ndarray
    total_dipole: np.ndarray
    extinction_bohr2: np.ndarray
    molecular_dipole: np.ndarray | None = None


def _solve_response(matrix, source, solver, diagonal=None):
    if solver == "direct":
        return np.linalg.solve(matrix, source)
    if solver not in {"gmres", "matrix_free"}:
        raise ValueError("Metal solver must be 'direct', 'gmres' or 'matrix_free'")
    if source.ndim == 2:
        return np.column_stack([_solve_response(matrix, column, solver, diagonal)
                                for column in source.T])
    if diagonal is None:
        diagonal = np.diag(matrix)
    inverse = np.ones_like(diagonal)
    np.divide(1, diagonal, out=inverse, where=abs(diagonal) > 1e-14)
    preconditioner = LinearOperator(matrix.shape, matvec=lambda v: inverse * v,
                                    dtype=matrix.dtype)
    response, status = gmres(matrix, source, M=preconditioner, restart=32,
                             maxiter=80, rtol=1e-11, atol=1e-14)
    if status != 0:
        raise ValueError("Iterative metal response did not converge")
    return response


def omega_fqfmu_fields(wavelength_nm, *, atoms_bohr, probe_bohr, material,
                       optical_constants, polarization, core=None, solver="auto",
                       return_response=False, molecule=None):
    """Return total complex fields at one or more probes for each incident wave."""
    xyz = np.asarray(atoms_bohr, dtype=float)
    probe = np.asarray(probe_bohr, dtype=float)
    single_probe = probe.ndim == 1
    probe = np.atleast_2d(probe)
    table = np.asarray(optical_constants, dtype=float)
    wavelengths = np.asarray(wavelength_nm, dtype=float)
    polarization = np.asarray(polarization, dtype=complex)
    params = np.array([material[key] for key in MATERIAL_KEYS], dtype=float)
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) == 0 or probe.ndim != 2
            or probe.shape[1] != 3 or len(probe) == 0
            or not np.isfinite(xyz).all() or not np.isfinite(probe).all()):
        raise ValueError("Metal atom positions and the probe must be finite Cartesian coordinates")
    if polarization.shape == (3,):
        polarization = np.broadcast_to(polarization, (wavelengths.size, 3))
    if polarization.shape != (wavelengths.size, 3) or not np.isfinite(polarization).all():
        raise ValueError("Expected a finite Cartesian incident vector per wavelength")
    if not np.all(np.isfinite(params) & (params > 0)):
        raise ValueError("All metal parameters must be finite and positive")
    if (table.ndim != 2 or table.shape[1] != 3 or len(table) < 2
            or not np.isfinite(table).all() or np.any(table[:, 0] <= 0)
            or np.any(np.diff(table[:, 0]) <= 0) or np.any(table[:, 1:] < 0)):
        raise ValueError("Optical constants require increasing positive wavelengths and n,k >= 0")
    if not np.all(np.isfinite(wavelengths) & (wavelengths >= table[0, 0])
                  & (wavelengths <= table[-1, 0])):
        raise ValueError("Optical constants must cover the laser and every Stokes wavelength")

    tau, wp, density, area, nearest, steepness, scale, eta, rq, rmu = params
    n = len(xyz)
    diagonal = np.arange(n)
    if solver == "auto":
        solver = "matrix_free" if n > 768 else "direct"
    matrix_free = solver == "matrix_free"
    if matrix_free:
        from .omega_matrixfree import AtomisticInteraction

        atomistic = AtomisticInteraction(xyz, params, _gaussian_pairs)
        laplacian = atomistic.laplacian
    else:
        vector = xyz[:, None, :] - xyz[None, :, :]
        distance = np.linalg.norm(vector, axis=-1)
        if np.count_nonzero(distance < 1e-8) != n:
            raise ValueError("Metal sites must be distinct")
        coupling = np.zeros_like(distance)
        np.divide(area * expit(-steepness * (distance / (scale * nearest) - 1)),
                  distance, out=coupling, where=distance > 0)
        laplacian = np.diag(coupling.sum(axis=1)) - coupling

        qq, _, _ = _gaussian_pairs(xyz, xyz, np.sqrt(2) * rq, 1)
        qq[diagonal, diagonal] = eta
        _, mixed, _ = _gaussian_pairs(xyz, xyz, np.hypot(rq, rmu), 2)
        _, _, dipole = _gaussian_pairs(xyz, xyz, np.sqrt(2) * rmu, 4)
        dipole[diagonal, diagonal] = 0
        qm = -mixed.reshape(n, 3 * n)
        mm = -dipole.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
        interaction = np.block([[laplacian @ qq, laplacian @ qm], [qm.T, mm]])
    source_q = (laplacian @ (polarization @ xyz.T).T).T
    source_mu = np.tile(polarization, (1, n))
    if not matrix_free:
        _, probe_gradient, _ = _gaussian_pairs(probe, xyz, rq, 2)
        _, _, probe_hessian = _gaussian_pairs(probe, xyz, rmu, 4)
    size = 4 * n
    if core is not None:
        from .dielectric_core import ellipsoid_core_projections, sphere_core_projections

        controls = (core["lmax"], core["quadrature_order"], xyz, probe, rq, rmu, _gaussian_pairs)
        model = core.get("model")
        if model == "sphere":
            coupling, core_field, direct_core, degrees = sphere_core_projections(
                core["center_bohr"], core["radius_bohr"], *controls)
        elif model == "epoc_ellipsoid":
            coupling, core_field, direct_core, single, transmission = ellipsoid_core_projections(
                core["center_bohr"], core["semiaxes_bohr"], core["rotation"], *controls)
        else:
            raise ValueError("Unknown optical dielectric core")
        ncore = len(coupling)
        if not matrix_free:
            upper_core = np.vstack((laplacian @ coupling[:, :n].T, coupling[:, n:].T))
            interaction = np.block([[interaction, upper_core], [coupling, np.zeros((ncore, ncore))]])
        incoming_core = polarization @ direct_core.T

    output = np.empty((wavelengths.size, len(probe), 3), dtype=complex)
    if return_response:
        response_charge = np.empty((wavelengths.size, n), dtype=complex)
        response_dipoles = np.empty((wavelengths.size, n, 3), dtype=complex)
        total_dipoles = np.empty((wavelengths.size, 3), dtype=complex)
        extinction_bohr2 = np.empty(wavelengths.size)
    molecular_dipoles = (np.empty((wavelengths.size, 3), dtype=complex)
                         if molecule is not None and return_response else None)
    dipole_diagonal = np.arange(n, size)
    for i, wavelength in enumerate(wavelengths.flat):
        w = HARTREE_NM / wavelength
        refractive = np.interp(wavelength, table[:, 0], table[:, 1])
        extinction = np.interp(wavelength, table[:, 0], table[:, 2])
        epsilon = (refractive + 1j * extinction)**2
        drude = 1 - wp**2 / (w * (w + 1j / tau))
        alpha = interband_polarizability(w, epsilon, material)
        shift = -2 * np.pi * w * (w + 1j / tau) / wp**2
        source = np.concatenate((source_q[i], alpha * source_mu[i]))
        if core is not None:
            if model == "sphere":
                factors = (core["radius_bohr"] * (2 * degrees + 1) / (4 * np.pi)
                           * degrees * (epsilon - 1) / (degrees * epsilon + degrees + 1))
                core_block = np.eye(ncore)
            else:
                factors = epsilon - 1
                core_block = factors * single + 4 * np.pi * transmission
            source = np.concatenate((source, factors * incoming_core[i]))
        matrix_diagonal = None
        if matrix_free:
            if core is None:
                matrix, matrix_diagonal = atomistic.operator(shift, alpha)
            else:
                matrix, matrix_diagonal = atomistic.operator(shift, alpha, coupling,
                                                              core_block, factors)
        else:
            matrix = interaction.astype(complex)
            matrix[diagonal, diagonal] += shift
            matrix[n:size] *= alpha
            matrix[dipole_diagonal, dipole_diagonal] += 1
            if core is not None:
                matrix[size:, :size] *= np.broadcast_to(factors, (ncore,))[:, None]
                matrix[size:, size:] = core_block
        try:
            if molecule is None:
                response = _solve_response(matrix, source, solver, matrix_diagonal)
            else:
                from .optical_feedback import solve_feedback

                response, molecular_dipole = solve_feedback(
                    matrix, source, laplacian, alpha, polarization[i], w, molecule, solver,
                    core_factors=factors if core is not None else None,
                    matrix_diagonal=matrix_diagonal,
                )
                if molecular_dipoles is not None:
                    molecular_dipoles[i] = molecular_dipole
        except np.linalg.LinAlgError as error:
            raise ValueError(f"Singular omega_fqfmu response at {wavelength:g} nm") from error
        charge = response[:n]
        dipole = response[n:size].reshape(n, 3)
        if matrix_free:
            for start in range(0, len(probe), 48):
                section = slice(start, start+48)
                _, gradient, _ = _gaussian_pairs(probe[section], xyz, rq, 2)
                _, _, hessian = _gaussian_pairs(probe[section], xyz, rmu, 4)
                output[i, section] = (polarization[i] - np.einsum("i,pia->pa", charge, gradient)
                                      + np.einsum("piab,ib->pa", hessian, dipole))
        else:
            output[i] = (polarization[i] - np.einsum("i,pia->pa", charge, probe_gradient)
                         + np.einsum("piab,ib->pa", probe_hessian, dipole))
        if core is not None:
            output[i] += core_field @ response[size:]
        if return_response:
            response_charge[i] = response[:n]
            response_dipoles[i] = response[n:size].reshape(n, 3)
            total_dipoles[i] = response_charge[i] @ xyz + response_dipoles[i].sum(axis=0)
            if core is not None:
                total_dipoles[i] += response[size:] @ direct_core
            if molecular_dipoles is not None:
                total_dipoles[i] += molecular_dipoles[i]
            incident_norm = np.vdot(polarization[i], polarization[i]).real
            extinction_bohr2[i] = (4 * np.pi * w / 137.035999177
                                   * np.vdot(polarization[i], total_dipoles[i]).imag
                                   / incident_norm if incident_norm else 0)
    fields = output.reshape((*wavelengths.shape, 3) if single_probe
                            else (*wavelengths.shape, len(probe), 3))
    if not return_response:
        return fields
    return MetalOpticalResponse(
        fields, response_charge.reshape((*wavelengths.shape, n)),
        response_dipoles.reshape((*wavelengths.shape, n, 3)),
        total_dipoles.reshape((*wavelengths.shape, 3)),
        extinction_bohr2.reshape(wavelengths.shape),
        None if molecular_dipoles is None else molecular_dipoles.reshape((*wavelengths.shape, 3)),
    )


def published_material(symbol):
    """Return an independent copy of the published Ag/Au omegaFQFmu profile.

    Giovannini et al., ACS Photonics 9, 3025 (2022), SI Table S3,
    DOI 10.1021/acsphotonics.2c00761.s001. All values are in atomic units.
    Measured bulk optical constants remain a separate required input.
    """
    from pathlib import Path
    import json
    profiles=json.loads((Path(__file__).parent/'data/omega_fqfmu_published.json').read_text())
    if symbol not in profiles:raise ValueError('Published profiles are available for Ag and Au')
    return dict(profiles[symbol]['material'])
