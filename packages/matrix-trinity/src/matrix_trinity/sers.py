"""Harmonic Stokes SERS with a complex Raman tensor and reciprocal local fields."""

from dataclasses import dataclass
import argparse
import json
from pathlib import Path

import numpy as np


HC_OVER_KB_CM_K = 1.438776877
HARTREE_NM = 45.5633525
REQUEST_SCHEMA = "matrix.trinity.sers_request.v1"
RESULT_SCHEMA = "matrix.trinity.sers_result.v1"


@dataclass(frozen=True)
class SERSLines:
    shifts_cm: np.ndarray
    stokes_nm: np.ndarray
    real_only: np.ndarray
    complex_tensor: np.ndarray
    interference: np.ndarray
    imaginary_squared: np.ndarray


def _stokes_wavenumbers(shifts, laser_nm):
    if not np.isfinite(laser_nm) or laser_nm <= 0:
        raise ValueError("Laser wavelength must be positive and finite")
    laser_cm = 1e7 / laser_nm
    if shifts.ndim != 1 or shifts.size == 0 or not np.all(
        np.isfinite(shifts) & (shifts > 0) & (shifts < laser_cm)
    ):
        raise ValueError("Each Raman shift must lie between zero and the laser wavenumber")
    return laser_cm, laser_cm - shifts


def sers_stokes_lines(shifts_cm, tensors, *, laser_nm, excitation, reciprocal,
                     temperature_k, transitions=False):
    """Contract GDV-normalized tensors and fields in the same Cartesian axes.

    The reciprocal field is the field from an incoming wave in the detector
    channel. Its contraction with the induced dipole is bilinear.
    """
    shifts = np.asarray(shifts_cm, dtype=float)
    laser_cm, stokes = _stokes_wavenumbers(shifts, laser_nm)
    tensors = np.asarray(tensors, dtype=complex)
    excitation = np.asarray(excitation, dtype=complex)
    reciprocal = np.asarray(reciprocal, dtype=complex)
    distributed = tensors.ndim == 4
    field_shape = (tensors.shape[1], 3) if distributed else (3,)
    arrays = ((tensors, (shifts.size, *field_shape, 3)),
              (excitation, field_shape), (reciprocal, (shifts.size, *field_shape)))
    if any(array.shape != shape or not np.all(np.isfinite(array)) for array, shape in arrays):
        raise ValueError("Expected finite Raman tensors and Cartesian fields with matching sites")
    if not np.isfinite(temperature_k) or temperature_k < 0:
        raise ValueError("Temperature must be finite and nonnegative")
    population = 1.0 if temperature_k == 0 else (
        -1 / np.expm1(-HC_OVER_KB_CM_K * shifts / temperature_k)
    )
    if transitions and temperature_k != 0:
        raise ValueError("Anharmonic ground-state transition moments require T=0")
    weight = (stokes / laser_cm)**4 * population
    if not transitions:
        weight = weight / shifts
    contraction = "npi,npij,pj->n" if distributed else "ni,nij,j->n"
    real = np.einsum(contraction, reciprocal, tensors.real, excitation)
    imag = np.einsum(contraction, reciprocal, 1j * tensors.imag, excitation)
    return SERSLines(
        shifts, 1e7 / stokes, weight * abs(real)**2, weight * abs(real + imag)**2,
        2 * weight * (real.conj() * imag).real, weight * abs(imag)**2,
    )


def sphere_local_fields(wavelength_nm, optical_constants, *, radius_nm, gap_nm,
                        medium_index, normal, polarization):
    """Quasistatic field relative to the incident plane wave at a sphere."""
    table = np.asarray(optical_constants, dtype=float)
    wavelength = np.asarray(wavelength_nm, dtype=float)
    normal = np.asarray(normal, dtype=float)
    polarization = np.asarray(polarization, dtype=complex)
    if (table.ndim != 2 or table.shape[1] != 3 or len(table) < 2
            or not np.all(np.isfinite(table)) or np.any(table[:, 0] <= 0)
            or np.any(np.diff(table[:, 0]) <= 0) or np.any(table[:, 1:] < 0)):
        raise ValueError("Optical constants require increasing positive wavelengths and n,k >= 0")
    if not np.all(np.isfinite(wavelength) & (wavelength >= table[0, 0])
                  & (wavelength <= table[-1, 0])):
        raise ValueError("Optical constants must cover the laser and every Stokes wavelength")
    if (not np.all(np.isfinite([radius_nm, gap_nm, medium_index]))
            or radius_nm <= 0 or gap_nm < 0 or medium_index <= 0):
        raise ValueError("Invalid sphere radius, surface gap, or medium refractive index")
    if (normal.shape != (3,) or not np.isclose(np.linalg.norm(normal), 1)
            or polarization.shape != (3,) or not np.all(np.isfinite(polarization))):
        raise ValueError("Expected a unit surface normal and a finite Cartesian polarization")
    refractive = np.interp(wavelength, table[:, 0], table[:, 1])
    absorption = np.interp(wavelength, table[:, 0], table[:, 2])
    eps = (refractive + 1j * absorption)**2
    host = medium_index**2
    denominator = eps + 2 * host
    if np.any(denominator == 0):
        raise ValueError("Quasistatic sphere has an undamped pole at a requested wavelength")
    response = (eps - host) / denominator * (radius_nm / (radius_nm + gap_nm))**3
    return polarization + response[..., None] * (3 * normal * (normal @ polarization)
                                                  - polarization)


def broaden_sers(lines, axis_cm, *, fwhm_cm):
    """Return the two unit-area Gaussian convolutions on the same intensity scale."""
    axis = np.asarray(axis_cm, dtype=float)
    if axis.ndim != 1 or not np.all(np.isfinite(axis)) or np.any(np.diff(axis) <= 0):
        raise ValueError("Spectrum axis must be finite and strictly increasing")
    if not np.isfinite(fwhm_cm) or fwhm_cm <= 0:
        raise ValueError("Gaussian FWHM must be positive and finite")
    sigma = fwhm_cm / np.sqrt(8 * np.log(2))
    real = np.zeros_like(axis)
    full = np.zeros_like(axis)
    for shift, real_area, full_area in zip(lines.shifts_cm, lines.real_only, lines.complex_tensor):
        profile = np.exp(-0.5 * ((axis - shift) / sigma)**2) / (sigma * np.sqrt(2 * np.pi))
        real += real_area * profile
        full += full_area * profile
    return real, full


def _decode_fields(values, shape):
    pairs = np.asarray(values, dtype=float)
    if pairs.shape != (*shape, 2):
        raise ValueError("Complex fields require [real, imaginary] pairs per Cartesian component")
    return pairs[..., 0] + 1j * pairs[..., 1]


def run_sers_protocol(request_path):
    """Evaluate the versioned KeyMaker request using completed GDV or LINK response data."""
    path = Path(request_path)
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema") in ("matrix.trinity.quantum_field_response.v1",
                                "matrix.trinity.quantum_spatial_sers.v1"):
        from .quantum_field_response import run_quantum_field_protocol, run_quantum_sers_protocol
        return (run_quantum_field_protocol(path, config)
                if config["schema"] == "matrix.trinity.quantum_field_response.v1"
                else run_quantum_sers_protocol(path, config))
    from .metal_response import METAL_REQUEST_SCHEMA, run_metal_response
    from .optical_potential import OPTICAL_REQUEST_SCHEMA, run_optical_response

    if config.get("schema") == METAL_REQUEST_SCHEMA:
        return run_metal_response(config)
    if config.get("schema") == OPTICAL_REQUEST_SCHEMA:
        return run_optical_response(path, config)
    if config.get("schema") != REQUEST_SCHEMA:
        raise ValueError(f"Expected {REQUEST_SCHEMA}")
    laser_nm = float(config["laser_nm"])
    if not np.isfinite(laser_nm) or laser_nm <= 0:
        raise ValueError("Laser wavelength must be positive and finite")
    sources = {"gdv_log", "gdv_transition_log", "link_response", "trinity_surface", "raman_tensors"}.intersection(config)
    if len(sources) != 1:
        raise ValueError("Supply exactly one electronic Raman source")
    source = sources.pop()
    transitions = source in {"gdv_transition_log", "trinity_surface"}
    metadata = {}
    if source == "raman_tensors":
        data = json.loads((path.parent / config[source]).read_text())
        if (data.get("schema") != "matrix.trinity.raman_tensors.v1"
                or data.get("units") != "angstrom^2/sqrt(amu)"
                or not np.isclose(data["laser_nm"], laser_nm, rtol=0, atol=1e-8)):
            raise ValueError("Invalid external Raman tensor record or optical frequency")
        rows = sorted(data["modes"], key=lambda row: row["mode"])
        modes = [row["mode"] for row in rows]
        if (not modes or any(type(mode) is not int or mode < 1 for mode in modes)
                or len(set(modes)) != len(modes)):
            raise ValueError("External Raman mode IDs must be positive and distinct")
        shifts = np.array([row["shift_cm"] for row in rows], dtype=float)
        tensors = _decode_fields([row["tensor"] for row in rows], (len(modes), 3, 3))
        damping = float(data["damping_hartree"])
        if not np.isfinite(damping) or damping < 0:
            raise ValueError("External Raman damping must be finite and nonnegative")
    elif source == "trinity_surface":
        from .anharmonic_sers import trinity_raman_transitions

        modes, shifts, tensors, damping, state_labels, permutation = trinity_raman_transitions(
            path.parent / config[source], laser_nm,
        )
        metadata = {"trinity_basis_states": state_labels, "input_mode_permutation": permutation}
    elif source != "link_response":
        from matrix_gaussian.raman import read_gaussian_raman_tensors

        records = read_gaussian_raman_tensors(path.parent / config[source],
                                             transitions=transitions)
        target = HARTREE_NM / laser_nm
        selected = sorted(
            (record for record in records if abs(record.laser_hartree - target) < 5e-8),
            key=lambda record: record.mode,
        )
        modes = [record.mode for record in selected]
        if (modes != sorted({record.mode for record in records})
                or len({record.damping_hartree for record in selected}) != 1):
            raise ValueError("Expected one complete set of GDV modes at the selected laser")
        shifts = np.array([record.shift_cm for record in selected])
        tensors = [record.tensor for record in selected]
        damping = selected[0].damping_hartree
    else:
        from matrix_link.sers_response import read_link_raman_response

        modes, shifts, tensors, response_laser, damping = read_link_raman_response(
            path.parent / config["link_response"]
        )
        if abs(HARTREE_NM / response_laser - HARTREE_NM / laser_nm) >= 5e-8:
            raise ValueError("LINK response wavelength does not match the requested laser")
        shifts = np.asarray(shifts)
    _, stokes = _stokes_wavenumbers(shifts, laser_nm)
    temperature = float(config["temperature_k"])
    optical_response = None
    models = {"sphere", "fields", "omega_fqfmu"}.intersection(config)
    if len(models) != 1:
        raise ValueError("Supply exactly one sphere, reciprocal fields, or omega_fqfmu model")
    if "omega_fqfmu" in models:
        from .omega_fqfmu import omega_fqfmu_fields

        settings = config["omega_fqfmu"]
        substrate = {"atoms_bohr": settings["atoms_bohr"]}
        if "molecular_feedback" in settings:
            from .optical_feedback import MolecularTransitionResponse

            substrate["molecule"] = MolecularTransitionResponse.from_mapping(
                settings["molecular_feedback"],
            )
        optical_solver = omega_fqfmu_fields
        default_solver = "auto"
        if "species" in settings:
            from .omega_alloy import omega_fqfmu_alloy

            if settings.get("core") is not None:
                raise ValueError("The alloy response currently uses an atomistic particle")
            substrate.update({key: settings[key] for key in ("species", "site_species", "pairs")})
            optical_solver = omega_fqfmu_alloy
            default_solver = "direct"
        else:
            substrate.update({key: settings[key] for key in ("material", "optical_constants")})
            substrate["core"] = settings.get("core")
        if "quadrupoles" in settings:
            from .omega_quadrupoles import omega_fqfmu_quadrupole_response

            if ("species" in settings or settings.get("core") is not None
                    or "molecular_feedback" in settings):
                raise ValueError("Quadrupolar SERS currently requires a homogeneous explicit particle")
            quadrupoles = settings["quadrupoles"]
            substrate.pop("core", None)
            substrate["quadrupole_static"] = float(quadrupoles["static_bohr5"])
            substrate["quadrupole_polarizability"] = _decode_fields(
                quadrupoles["polarizability_bohr5"], (len(stokes) + 1,),
            )
            optical_solver = omega_fqfmu_quadrupole_response
        if "probes_bohr" in settings:
            if "probe_bohr" in settings:
                raise ValueError("Choose one point probe or molecular site probes")
            substrate["probe_bohr"] = settings["probes_bohr"]
            if "site_raman" in config:
                site = config["site_raman"]
                if (site["modes"] != modes
                        or not np.isclose(site["laser_nm"], laser_nm, rtol=0, atol=1e-8)
                        or not np.isclose(site["damping_hartree"], damping, rtol=0, atol=1e-12)
                        or not np.array_equal(np.asarray(site["positions_bohr"]),
                                              np.asarray(settings["probes_bohr"]))):
                    raise ValueError("Atomic Raman record must share modes, sites and optical conditions")
                site_tensors = _decode_fields(site["tensors"], (len(modes), len(settings["probes_bohr"]), 3, 3))
                if not np.isfinite(site_tensors).all():
                    raise ValueError("Atomic Raman tensors must be finite")
            elif source == "gdv_log":
                from matrix_gaussian.raman import read_gaussian_raman_site_tensors

                site_tensors = read_gaussian_raman_site_tensors(
                    path.parent / config[source], modes, len(settings["probes_bohr"]),
                )
            else:
                raise ValueError("Distributed SERS needs a matching site_raman record")
            if not np.allclose(site_tensors.sum(axis=1), tensors, atol=1e-10, rtol=1e-8):
                raise ValueError("Atomic-displacement tensors do not reconstruct the molecular tensor")
            tensors = site_tensors
        else:
            substrate["probe_bohr"] = settings["probe_bohr"]
        incident = _decode_fields(settings["incident"], (3,))
        detector = _decode_fields(settings["detector"], (3,))
        optical = optical_solver(
            np.concatenate(([laser_nm], 1e7 / stokes)), **substrate,
            polarization=np.vstack((incident, np.broadcast_to(detector, (len(stokes), 3)))),
            solver=settings.get("solver", default_solver),
            return_response=settings.get("print_multipoles", False),
        )
        optical_fields = optical
        if settings.get("print_multipoles", False):
            optical_fields = optical.fields
            optical_response = {
                name: np.stack((getattr(optical, name).real, getattr(optical, name).imag),
                               axis=-1).tolist()
                for name in ("charge", "dipoles", "total_dipole")
            }
            optical_response["extinction_bohr2"] = optical.extinction_bohr2.tolist()
            if hasattr(optical, "quadrupoles_bohr2"):
                quadrupoles = optical.quadrupoles_bohr2
                optical_response["quadrupoles_bohr2"] = np.stack(
                    (quadrupoles.real, quadrupoles.imag), axis=-1,
                ).tolist()
                optical_response["quadrupole_width_bohr"] = optical.quadrupole_width_bohr
            if optical.molecular_dipole is not None:
                dipole = optical.molecular_dipole
                optical_response["molecular_dipole"] = np.stack(
                    (dipole.real, dipole.imag), axis=-1,
                ).tolist()
        excitation, reciprocal = optical_fields[0], optical_fields[1:]
    elif "sphere" in models:
        settings = config["sphere"]
        sphere = {key: settings[key] for key in
                  ("optical_constants", "radius_nm", "gap_nm", "medium_index", "normal")}
        excitation = sphere_local_fields(laser_nm, **sphere, polarization=settings["incident"])
        reciprocal = sphere_local_fields(1e7 / stokes, **sphere, polarization=settings["detector"])
    else:
        fields = config["fields"]
        excitation = _decode_fields(fields["excitation"], (3,))
        reciprocal = _decode_fields(fields["reciprocal"], (len(modes), 3))
    lines = sers_stokes_lines(shifts, tensors, laser_nm=laser_nm,
                             excitation=excitation, reciprocal=reciprocal,
                             temperature_k=temperature, transitions=transitions)
    grid = config["grid_cm"]
    start, stop, step, fwhm = (float(grid[key]) for key in ("start", "stop", "step", "fwhm"))
    if not np.all(np.isfinite([start, stop, step])) or start >= stop or step <= 0:
        raise ValueError("Spectrum grid requires finite start < stop and positive step")
    ratio = (stop - start) / step
    if not np.isfinite(ratio) or ratio >= 1_000_000:
        raise ValueError("Spectrum grid exceeds one million points")
    axis = start + step * np.arange(int(np.floor(ratio + 1e-10)) + 1)
    real, full = broaden_sers(lines, axis, fwhm_cm=fwhm)
    return {
        "schema": RESULT_SCHEMA,
        **metadata,
        "laser_nm": laser_nm,
        "temperature_k": temperature,
        "damping_hartree": damping,
        "transition_moments": transitions,
        "excitation_field": np.stack((excitation.real, excitation.imag), axis=-1).tolist(),
        "reciprocal_fields": np.stack((reciprocal.real, reciprocal.imag), axis=-1).tolist(),
        "modes": modes,
        "shifts_cm": shifts.tolist(),
        "stokes_nm": lines.stokes_nm.tolist(),
        "intensity_real": lines.real_only.tolist(),
        "intensity_complex": lines.complex_tensor.tolist(),
        "interference": lines.interference.tolist(),
        "imaginary_squared": lines.imaginary_squared.tolist(),
        "axis_cm": axis.tolist(),
        "spectrum_real": real.tolist(),
        "spectrum_complex": full.tolist(),
        **({"metal_response": optical_response} if optical_response is not None else {}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run_sers_protocol(args.request), indent=2) + "\n")


if __name__ == "__main__":
    main()
