"""Bounded algebraic tests: no electronic jobs or SCF calls."""

from contextlib import contextmanager
import json
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from matrix_chem import BOHR_TO_ANGSTROM
from matrix_link.sers_response import read_link_raman_response
from matrix_pyscf.optical_response import restricted_response_data
from matrix_trinity.pyscf_response import (
    PySCFComplexPolarizability, anharmonic_raman_samples, link_raman_displacements,
)


@pytest.fixture
def reference(monkeypatch):
    """Use the documented PySCF interfaces with an exactly soluble reference."""
    class RHF:
        converged = True
        mo_coeff = np.eye(3)
        mo_occ = np.array([2., 0., 0.])
        mo_energy = np.array([-.3, .1, .2])

    class Molecule:
        spin, charge, natm, cart = 0, 0, 1, False
        basis, ecp = "synthetic", {}
        origin = np.zeros(3)

        @contextmanager
        def with_common_orig(self, origin):
            old = self.origin.copy()
            self.origin = np.array(origin)
            try:
                yield
            finally:
                self.origin = old

        def intor_symmetric(self, name, comp):
            assert name == "int1e_r" and comp == 3
            return self.position

        def atom_coords(self, unit):
            assert unit == "Bohr"
            return np.zeros((1, 3))

        def atom_symbol(self, i):
            assert i == 0
            return "He"

    mf = RHF()
    mf.mol = Molecule()
    dipoles = np.array([[.2, -.4], [.5, .3], [-.1, .2]])
    position = np.zeros((3, 3, 3))
    position[:, 0, 1:] = dipoles
    position[:, 1:, 0] = dipoles
    mf.mol.position = position
    mf.a = np.diag([.25, .4]).reshape(1, 2, 1, 2)
    mf.b = np.diag([.03, .04]).reshape(1, 2, 1, 2)
    mf.calls = 0

    def get_ab():
        mf.calls += 1
        return mf.a, mf.b

    modules = {name: ModuleType(name) for name in ("pyscf", "pyscf.tdscf", "pyscf.scf", "pyscf.scf.hf")}
    modules["pyscf"].__version__ = "synthetic-test"
    modules["pyscf.tdscf"].TDA = lambda obj: SimpleNamespace(get_ab=get_ab)
    modules["pyscf"].tdscf = modules["pyscf.tdscf"]
    modules["pyscf.scf.hf"].RHF = RHF
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return mf, dipoles


def test_tda_complete_spectral_identity_and_spin_factor(reference):
    mf, dipoles = reference
    response = PySCFComplexPolarizability(mf)
    for laser in (355., 514.5, 1064.):
        z = 45.5633525 / laser + .0037j
        expected = sum(2 * np.outer(d, d) * (1 / (e-z) + 1 / (e+z))
                       for e, d in zip([.25, .4], dipoles.T, strict=True))
        actual = response.tensor(laser_nm=laser, damping_hartree=.0037)
        np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=1e-14)
        np.testing.assert_allclose(actual, actual.T)
        assert np.linalg.eigvalsh(actual.imag).min() > -1e-12
    assert mf.calls == 1
    np.testing.assert_array_equal(mf.b.reshape(2, 2).diagonal(), [.03, .04])


def test_full_response_against_independent_diagonal_casida_identity(reference):
    mf, dipoles = reference
    response = PySCFComplexPolarizability(mf, approximation="full")
    z = 45.5633525 / 514.5 + .0037j
    expected = sum(4*(a-b)*np.outer(d, d)/(a*a-b*b-z*z)
                   for a, b, d in zip([.25, .4], [.03, .04], dipoles.T, strict=True))
    np.testing.assert_allclose(response.tensor(laser_nm=514.5, damping_hartree=.0037), expected)


def test_cartesian_tensor_covariance_and_origin_restoration(reference):
    mf, _ = reference
    rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    original = PySCFComplexPolarizability(mf).tensor(laser_nm=514.5, damping_hartree=.004)
    mf.mol.position = np.einsum("ab,bij->aij", rotation, mf.mol.position)
    rotated = PySCFComplexPolarizability(mf, origin_bohr=[1., 2., 3.])
    np.testing.assert_allclose(rotated.tensor(laser_nm=514.5, damping_hartree=.004),
                               rotation @ original @ rotation.T)
    np.testing.assert_array_equal(mf.mol.origin, np.zeros(3))


@pytest.mark.parametrize("change, match", [
    (lambda mf: setattr(mf, "converged", False), "converged"),
    (lambda mf: setattr(mf, "mo_occ", np.array([1., 1., 0.])), "closed-shell"),
    (lambda mf: setattr(mf, "mo_coeff", mf.mo_coeff.astype(complex)), "closed-shell"),
    (lambda mf: setattr(mf.mol, "spin", 2), "closed-shell"),
])
def test_invalid_references_fail_before_matrix_allocation(reference, change, match):
    mf, _ = reference
    change(mf)
    with pytest.raises(ValueError, match=match):
        restricted_response_data(mf)
    assert mf.calls == 0


def test_dense_budget_checked_before_get_ab(reference):
    mf, _ = reference
    with pytest.raises(ValueError, match="2 excitations"):
        restricted_response_data(mf, max_excitations=1)
    assert mf.calls == 0


@pytest.mark.parametrize("laser, damping", [(0., .0037), (514.5, 0.), (float("nan"), .004)])
def test_invalid_optical_settings(reference, laser, damping):
    mf, _ = reference
    response = PySCFComplexPolarizability(mf)
    with pytest.raises(ValueError, match="positive and finite"):
        response.tensor(laser_nm=laser, damping_hartree=damping)


def test_raman_interchange_preserves_complex_derivative_and_units(reference, tmp_path):
    mf, _ = reference
    response = PySCFComplexPolarizability(mf)
    record = response.record(laser_nm=514.5, damping_hartree=.0037)
    minus, plus = json.loads(json.dumps(record)), json.loads(json.dumps(record))
    derivative = np.arange(18, dtype=float).reshape(3, 3, 2) / 10
    step = .02
    center = np.array(record["tensor_au"])
    minus["tensor_au"] = (center - step * derivative).tolist()
    plus["tensor_au"] = (center + step * derivative).tolist()
    payload = link_raman_displacements([
        dict(mode=3, shift_cm=1012., step_angstrom_sqrt_amu=step, minus=minus, plus=plus),
    ], laser_nm=514.5, damping_hartree=.0037)
    path = tmp_path / "raman.json"
    path.write_text(json.dumps(payload))
    modes, shifts, tensors, laser, damping = read_link_raman_response(path)
    assert modes == [3] and shifts == [1012.] and laser == 514.5 and damping == .0037
    np.testing.assert_allclose(tensors[0],
                               (derivative[..., 0] + 1j*derivative[..., 1]) * BOHR_TO_ANGSTROM**3)
    samples = anharmonic_raman_samples([([-1], minus), ([1], plus)],
        step_dimensionless=.02, laser_nm=514.5, damping_hartree=.0037)
    np.testing.assert_allclose(samples["samples"][0]["tensor_au"], minus["tensor_au"])
    json.dumps(samples)


def test_samples_reject_mixed_damping_models_and_duplicate_offsets(reference):
    mf, _ = reference
    response = PySCFComplexPolarizability(mf)
    record = response.record(laser_nm=514.5, damping_hartree=.0037)
    with pytest.raises(ValueError, match="distinct"):
        anharmonic_raman_samples([([0], record), ([0], record)],
            step_dimensionless=.02, laser_nm=514.5, damping_hartree=.0037)
    other = json.loads(json.dumps(record))
    other["damping_hartree"] = .005
    with pytest.raises(ValueError, match="damping"):
        anharmonic_raman_samples([([0], other)],
            step_dimensionless=.02, laser_nm=514.5, damping_hartree=.0037)
    other = json.loads(json.dumps(record))
    other["metadata"]["xc"] = "different-functional"
    with pytest.raises(ValueError, match="electronic model"):
        anharmonic_raman_samples([([0], record), ([1], other)],
            step_dimensionless=.02, laser_nm=514.5, damping_hartree=.0037)


def test_saved_blocks_reproduce_reference_and_respect_excitation_gauge(reference):
    mf, dipoles = reference
    original = PySCFComplexPolarizability(mf)
    options = dict(metadata={"backend": "pyscf", "reference_space": "complete synthetic space"})
    signs = np.diag([-1., 1.])
    a = signs @ mf.a.reshape(2, 2) @ signs
    saved = PySCFComplexPolarizability.from_response_blocks(
        a, -dipoles @ signs, **options)
    np.testing.assert_allclose(saved.tensor(laser_nm=514.5, damping_hartree=.0037),
                               original.tensor(laser_nm=514.5, damping_hartree=.0037))
    full = PySCFComplexPolarizability.from_response_blocks(
        mf.a.reshape(2, 2), -dipoles, b_hartree=mf.b.reshape(2, 2),
        approximation="full", **options)
    np.testing.assert_allclose(full.tensor(laser_nm=514.5, damping_hartree=.0037),
        PySCFComplexPolarizability(mf, approximation="full").tensor(
            laser_nm=514.5, damping_hartree=.0037))


def test_saved_partial_sector_is_not_exported_as_a_full_raman_tensor(reference):
    mf, dipoles = reference
    saved = PySCFComplexPolarizability.from_response_blocks(
        mf.a.reshape(2, 2), dipoles[:1], components=("x",),
        metadata={"backend": "pyscf", "reference_space": "x dipole sector"})
    assert saved.tensor(laser_nm=514.5, damping_hartree=.0037).shape == (1, 1)
    with pytest.raises(ValueError, match="partial Cartesian"):
        saved.record(laser_nm=514.5, damping_hartree=.0037)


@pytest.mark.parametrize("options, match", [
    ({"max_excitations": 1}, "max_excitations"),
    ({"metadata": {"backend": "pyscf"}}, "reference_space"),
    ({"approximation": "full"}, "saved B"),
    ({"components": ("z", "y", "x")}, "Cartesian"),
    ({"a_hartree": np.array([[.2, .1], [.0, .3]])}, "symmetric"),
])
def test_saved_response_rejects_incompatible_inputs(options, match):
    args = dict(a_hartree=np.diag([.2, .3]), dipole_ov_au=np.ones((3, 2)),
                metadata={"backend": "pyscf", "reference_space": "synthetic"})
    args.update(options)
    with pytest.raises(ValueError, match=match):
        PySCFComplexPolarizability.from_response_blocks(**args)
