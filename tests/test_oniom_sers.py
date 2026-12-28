import json
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_link.sers_response import read_link_raman_response
from matrix_trinity import oniom_sers


def test_spectral_tensor_retains_both_frequency_branches_and_dipole_sign():
    dipoles = np.array([[1.0, -0.5, 0.0], [0.2, 0.0, 0.5]])
    energies = np.array([0.11, 0.25])
    z = 0.10 + 0.004j
    expected = sum(np.outer(mu, mu) * (1/(energy-z) + 1/(energy+z))
                   for energy, mu in zip(energies, dipoles, strict=True))
    tensor = oniom_sers.spectral_polarizability(energies, dipoles, z.real, z.imag)
    np.testing.assert_allclose(tensor, expected)
    np.testing.assert_allclose(tensor, tensor.T)


def test_xtb_polarizability_uses_selected_configurations_and_spin_factor(monkeypatch):
    provider = object.__new__(oniom_sers._XTBPolarizability)
    provider._ground_state = lambda xyz: SimpleNamespace()
    excited = SimpleNamespace(occupied_orbitals=np.array([0]), virtual_orbitals=np.array([1]),
                               amplitudes=np.ones((1, 1)), converged=True,
                               excitation_energies_hartree=np.array([0.2]))
    provider.options = {}
    provider.count = 1
    provider.photon, provider.damping = 0.08, 0.004
    provider.selection = object()

    def solve(state, *, selection_reference):
        assert selection_reference is provider.selection
        return excited

    provider.solve = solve
    mu = np.zeros((3, 2, 2))
    mu[:, 0, 1] = [1, -2, 0]
    module = ModuleType("matrix_gfn2.tda_two_photon")
    module.molecular_dipole_mo = lambda state: mu
    monkeypatch.setitem(sys.modules, module.__name__, module)
    actual = provider(np.zeros((1, 3)))
    expected = oniom_sers.spectral_polarizability(
        np.array([0.2]), np.sqrt(2) * mu[:, 0, 1][None],
        provider.photon, provider.damping
    )
    np.testing.assert_allclose(actual, expected)


def test_oniom_polarizabilities_are_subtracted_before_the_raman_difference(monkeypatch, tmp_path):
    reference = np.array([[0., 0., 0.], [1., 0., 0.], [3., 0., 0.]])
    mode = dict(mode=1, shift_cm=1050, step_angstrom_sqrt_amu=0.1)
    for sign, q in (("plus", .1), ("minus", -.1)):
        xyz = reference.copy()
        xyz[0, 1] = q
        high = np.eye(3) * q * (2+3j)
        mode[sign] = dict(coordinates_angstrom=xyz, high_coordinates_angstrom=xyz[:2],
                          high_tensor_angstrom3=np.stack((high.real, high.imag), axis=-1))
    config = dict(schema=oniom_sers.ONIOM_SCHEMA, atoms=["C", "O", "Ag"], model_atom_indices=[1, 2],
                  reference_coordinates_angstrom=reference, laser_nm=514.5, damping_hartree=.004,
                  xtb_roots=6, xtb_window_ev=7.0, modes=[mode])

    class SyntheticXTB:
        def __init__(self, atoms, *args):
            self.factor = len(atoms)

        def __call__(self, xyz):
            return self.factor * xyz[0, 1] * np.eye(3) * (4+5j)

    monkeypatch.setattr(oniom_sers, "_XTBPolarizability", SyntheticXTB)
    response_path = tmp_path / "response.json"
    response_path.write_text(json.dumps(oniom_sers.build_link_response(config)))
    _, _, tensors, _, _ = read_link_raman_response(response_path)
    np.testing.assert_allclose(tensors[0], np.eye(3)*(2+3j+BOHR_TO_ANGSTROM**3*(4+5j)))

    sers = dict(schema=oniom_sers.REQUEST_SCHEMA, link_response="response.json", laser_nm=514.5,
                omega_fqfmu=dict(atoms_bohr=[[0., 0., 7.]]))
    oniom_sers._check_plasmonic_partition(config, sers, response_path, tmp_path / "sers.json")
    sers["omega_fqfmu"]["atoms_bohr"] = [(reference[-1]/BOHR_TO_ANGSTROM).tolist()]
    with pytest.raises(ValueError, match="also appears"):
        oniom_sers._check_plasmonic_partition(config, sers, response_path, tmp_path / "sers.json")
