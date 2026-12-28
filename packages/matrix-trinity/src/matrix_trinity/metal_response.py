"""KeyMaker optical scans and field maps for atomistic nanoparticles."""

import numpy as np

from .optical_feedback import MolecularTransitionResponse
from .omega_alloy import omega_fqfmu_alloy
from .omega_fqfmu import omega_fqfmu_fields


METAL_REQUEST_SCHEMA = "matrix.trinity.metal_response.v1"


def _pairs(value):
    return np.stack((value.real, value.imag), axis=-1).tolist()


def run_metal_response(config):
    model = config["omega_fqfmu"].copy()
    polarization = np.asarray(model.pop("polarization"), dtype=float)
    if polarization.ndim not in (2, 3) or polarization.shape[-2:] != (3, 2):
        raise ValueError("Supply the incident polarization as three complex pairs per channel")
    polarization = polarization[..., 0] + 1j * polarization[..., 1]
    if "molecular_feedback" in model:
        model["molecule"] = MolecularTransitionResponse.from_mapping(model.pop("molecular_feedback"))
    if "species" in model:
        solver = omega_fqfmu_alloy
        if model.pop("core", None) is not None:
            raise ValueError("Use a fully atomistic particle for alloy spectra")
    else:
        solver = omega_fqfmu_fields
    wave = config["wavelength_nm"]
    if "quadrupoles" in model:
        from .omega_quadrupoles import omega_fqfmu_quadrupole_response

        if ("species" in model or model.get("core") is not None
                or "molecule" in model):
            raise ValueError("Quadrupolar response requires a homogeneous explicit particle")
        quadrupoles = model.pop("quadrupoles")
        model.pop("core", None)
        beta = np.asarray(quadrupoles["polarizability_bohr5"], dtype=float)
        if beta.shape != (np.size(wave), 2):
            raise ValueError("Supply one complex quadrupole polarizability per wavelength")
        model["quadrupole_polarizability"] = beta[:, 0] + 1j * beta[:, 1]
        model["quadrupole_static"] = float(quadrupoles["static_bohr5"])
        solver = omega_fqfmu_quadrupole_response
    response = solver(wave, polarization=polarization, return_response=True, **model)
    result = {
        "schema": "matrix.trinity.metal_response_result.v1",
        "wavelength_nm": wave,
        "probe_bohr": model["probe_bohr"],
        "fields": _pairs(response.fields),
        "charge": _pairs(response.charge),
        "dipoles_au": _pairs(response.dipoles),
        "total_dipole_au": _pairs(response.total_dipole),
        "extinction_bohr2": response.extinction_bohr2.tolist(),
    }
    if response.molecular_dipole is not None:
        result["molecular_dipole_au"] = _pairs(response.molecular_dipole)
    if hasattr(response, "quadrupoles_bohr2"):
        result["quadrupoles_au"] = _pairs(response.quadrupoles_bohr2)
        result["quadrupole_width_bohr"] = response.quadrupole_width_bohr
    return result
