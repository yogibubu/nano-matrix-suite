"""Generate LINK complex Raman displacements from B3LYP/sTDA-xTB ONIOM.

The existing SERS workflow consumes the resulting LINK response. The xTB
term is a damped singlet sTDA response, not the static GFN2 polarizability.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .optical_potential import projected_optical_response
from .sers import HARTREE_NM, REQUEST_SCHEMA, run_sers_protocol

ONIOM_SCHEMA = "matrix.trinity.oniom_complex_raman.v1"
LINK_SCHEMA = "matrix.link.complex_raman_displacements.v1"


def _complex_tensor(values):
    array = np.asarray(values, dtype=float)
    if array.shape != (3, 3, 2) or not np.isfinite(array).all():
        raise ValueError("A finite Cartesian 3-by-3 tensor of real/imaginary pairs is required")
    tensor = array[..., 0] + 1j * array[..., 1]
    if not np.allclose(tensor, tensor.T, atol=1e-8, rtol=1e-6):
        raise ValueError("The high-level dipole polarizability must be reciprocal")
    return (tensor + tensor.T) / 2


def _coordinates(values, count):
    xyz = np.asarray(values, dtype=float)
    if xyz.shape != (count, 3) or not np.isfinite(xyz).all():
        raise ValueError(f"Expected {count} finite Cartesian positions in angstrom")
    return xyz


def spectral_polarizability(energies, dipoles, photon, damping):
    """Reuse the optical response for each pair of electric-dipole channels."""
    energies = np.asarray(energies, dtype=float)
    dipoles = np.asarray(dipoles)
    if energies.ndim != 1 or dipoles.shape != (energies.size, 3) or np.iscomplexobj(dipoles):
        raise ValueError("Expected three real electric-transition dipoles per excitation")
    result = np.empty((3, 3), dtype=complex)
    for i, j in zip(*np.triu_indices(3), strict=True):
        result[i, j] = result[j, i] = projected_optical_response(
            energies, dipoles[:, i], dipoles[:, j], photon, damping
        )
    return result


class _XTBPolarizability:
    """One converged, closed-shell xTB region with a fixed sTDA space."""

    def __init__(self, atoms, charge, coords, roots, window_ev, photon, damping):
        from matrix_gfn2 import GFN2Calculator
        from matrix_gfn2.stda import freeze_closed_shell_stda_selection, grimme_xtb_stda

        self.calculator = GFN2Calculator(
            atoms, charge=charge, multiplicity=1, temperature_kelvin=0.0,
            maximum_scf_iterations=650
        )
        self.options = dict(roots=roots, spectral_range_ev=window_ev)
        self.photon = photon
        self.damping = damping
        self.solve = grimme_xtb_stda
        state = self._ground_state(coords)
        excited = self.solve(state, **self.options)
        self.count = len(excited.excitation_energies_hartree)
        self._check_roots(excited)
        self.selection = freeze_closed_shell_stda_selection(
            state, excited, spectral_range_ev=window_ev
        )

    def _ground_state(self, coords):
        options = dict(retain_orbitals=True, compute_cm5=False, compute_bond_orders=False)
        try:
            result = self.calculator.evaluate(coords, **options)
        except RuntimeError as error:
            if str(error) != "MATRIX-GFN2 ISCF did not converge":
                raise
            # Reuse a thermally converged density as a starting guess. The
            # response still uses the zero-temperature result.
            self.calculator.temperature_kelvin = 1000.0
            try:
                self.calculator.evaluate(coords, compute_bond_orders=False,
                                         compute_gradient=False)
            finally:
                self.calculator.temperature_kelvin = 0.0
            result = self.calculator.evaluate(coords, **options)
        state = result.orbital_state
        if not result.converged or state is None or state.reference_kind != "restricted-closed-shell":
            raise ValueError("ONIOM optical xTB requires a converged closed-shell reference")
        return state

    def _check_roots(self, excited):
        levels = excited.excitation_energies_hartree
        if not excited.converged or len(levels) != self.count or not len(levels):
            raise ValueError("The xTB response lost roots or failed to converge")
        if levels[-1] <= self.photon + 2*self.damping:
            raise ValueError("The sTDA roots stop too close to or below the laser; increase the root count")

    def __call__(self, coords):
        from matrix_gfn2.tda_two_photon import molecular_dipole_mo

        state = self._ground_state(coords)
        excited = self.solve(state, selection_reference=self.selection, **self.options)
        self._check_roots(excited)
        mu_mo = molecular_dipole_mo(state)
        mu_ov = mu_mo[:, excited.occupied_orbitals, excited.virtual_orbitals]
        dipoles = np.sqrt(2.0) * (excited.amplitudes @ mu_ov.T)
        return spectral_polarizability(
            excited.excitation_energies_hartree, dipoles, self.photon, self.damping
        )


def _read_model(config):
    if config.get("schema") != ONIOM_SCHEMA:
        raise ValueError(f"Expected {ONIOM_SCHEMA}")
    atoms = tuple(config["atoms"])
    indices = config["model_atom_indices"]
    if (not atoms or not indices or any(type(i) is not int or not 1 <= i <= len(atoms) for i in indices)
            or len(set(indices)) != len(indices)):
        raise ValueError("Model indices must be distinct one-based indices in the real system")
    reference = _coordinates(config["reference_coordinates_angstrom"], len(atoms))
    laser, damping = (float(config[k]) for k in ("laser_nm", "damping_hartree"))
    roots, window = config["xtb_roots"], float(config["xtb_window_ev"])
    charges = config.get("real_charge", 0), config.get("model_charge", 0)
    if (not np.isfinite([laser, damping, window]).all() or min(laser, damping, window) <= 0
            or type(roots) is not int or roots <= 0 or any(type(q) is not int for q in charges)):
        raise ValueError("Specify positive optical and sTDA settings and integer charges")
    if any(type(config.get(k, 1)) is not int or config.get(k, 1) != 1
           for k in ("real_multiplicity", "model_multiplicity")):
        raise ValueError("Unrestricted xTB optical ONIOM is not available in this entry point")
    return atoms, np.asarray(indices)-1, reference, laser, damping, roots, window, charges


def build_link_response(config):
    """Evaluate low(real) + high(model) - low(model) before differencing."""
    from matrix_chem import BOHR_TO_ANGSTROM

    atoms, indices, reference, laser, damping, roots, window, charges = _read_model(config)
    if not config["modes"]:
        raise ValueError("At least one signed Raman displacement is required")
    modes, identifiers = [], set()
    for entry in config["modes"]:
        mode = entry["mode"]
        if type(mode) is not int or mode < 1 or mode in identifiers:
            raise ValueError("Mode identifiers must be distinct positive integers")
        identifiers.add(mode)
        shift, step = (float(entry[k]) for k in ("shift_cm", "step_angstrom_sqrt_amu"))
        if not np.isfinite([shift, step]).all() or not (0 < shift < 1e7/laser) or step <= 0:
            raise ValueError(f"Invalid Raman shift or displacement for mode {mode}")
        row = dict(mode=mode, shift_cm=shift, step_angstrom_sqrt_amu=step)
        for sign in ("minus", "plus"):
            point = entry[sign]
            xyz = _coordinates(point["coordinates_angstrom"], len(atoms))
            high_xyz = _coordinates(point["high_coordinates_angstrom"], len(indices))
            if not np.allclose(high_xyz, xyz[indices], atol=1e-7, rtol=0):
                raise ValueError(f"High-level coordinates or Cartesian frame differ for mode {mode}/{sign}")
            row[sign] = xyz, _complex_tensor(point["high_tensor_angstrom3"])
        if not np.allclose((row["minus"][0] + row["plus"][0])/2,
                           reference, atol=1e-7, rtol=0):
            raise ValueError(f"Displacements for mode {mode} must be opposite about the reference")
        modes.append(row)

    response_args = roots, window, HARTREE_NM/laser, damping
    real = _XTBPolarizability(atoms, charges[0], reference, *response_args)
    model = _XTBPolarizability(tuple(atoms[i] for i in indices), charges[1],
                              reference[indices], *response_args)
    for entry in modes:
        for sign in ("minus", "plus"):
            xyz, high = entry[sign]
            tensor = high + BOHR_TO_ANGSTROM**3 * (real(xyz) - model(xyz[indices]))
            entry[sign] = np.stack((tensor.real, tensor.imag), axis=-1).tolist()
    return dict(schema=LINK_SCHEMA, laser_nm=laser, damping_hartree=damping, modes=modes,
                oniom_partition=dict(atoms=list(atoms), model_atom_indices=config["model_atom_indices"],
                                     reference_coordinates_angstrom=reference.tolist(),
                                     xtb_roots=roots, xtb_window_ev=window))


def _check_plasmonic_partition(config, sers, response_path, sers_path):
    from matrix_chem import BOHR_TO_ANGSTROM

    if sers.get("schema") != REQUEST_SCHEMA or "omega_fqfmu" not in sers:
        raise ValueError("Use the atomistic SERS request with the ONIOM response")
    if (sers_path.parent / sers["link_response"]).resolve() != response_path.resolve():
        raise ValueError("The SERS request must read the ONIOM-produced LINK response")
    if not np.isclose(float(sers["laser_nm"]), float(config["laser_nm"]), atol=1e-7, rtol=0):
        raise ValueError("The SERS and ONIOM laser wavelengths must agree")
    real = np.asarray(config["reference_coordinates_angstrom"]) / BOHR_TO_ANGSTROM
    atoms = sers["omega_fqfmu"]["atoms_bohr"]
    classical = _coordinates(atoms, len(atoms))
    if np.any(np.linalg.norm(classical[:, None] - real[None, :], axis=-1) < 1e-3):
        raise ValueError("An atom included in the xTB real region also appears in the plasmonic shell")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("response", type=Path)
    parser.add_argument("--sers-request", type=Path)
    args = parser.parse_args()
    config = json.loads(args.request.read_text(encoding="utf-8"))
    if args.sers_request:
        sers = json.loads(args.sers_request.read_text(encoding="utf-8"))
        _read_model(config)
        _check_plasmonic_partition(config, sers, args.response, args.sers_request)
    response = build_link_response(config)
    args.response.write_text(json.dumps(response, indent=2)+"\n", encoding="utf-8")
    if args.sers_request:
        print(json.dumps(run_sers_protocol(args.sers_request)))


if __name__ == "__main__":
    main()
