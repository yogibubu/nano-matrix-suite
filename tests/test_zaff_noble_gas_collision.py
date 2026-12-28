import numpy as np
import pytest

from matrix_architect.model import BOHR_TO_ANGSTROM
from matrix_architect.noble_gas_collision import Zaff0NobleGasCollision
from matrix_architect.seed_compiler import compile_zaff_seed_model
from matrix_zaff.dispersion_tail import ExpPEDispersionPair
from matrix_zaff.radial import uff_to_exppe


def test_exp_pe_continuation_preserves_well_and_has_a_monotone_dispersion_tail():
    depth, minimum = .002, 7.
    pair = ExpPEDispersionPair(depth, minimum)
    original = uff_to_exppe(depth, minimum)
    for radius in (.9 * minimum, minimum, 1.5 * minimum):
        reference = original.derivatives(radius)
        assert pair.energy_gradient(radius) == pytest.approx((reference.energy, reference.first))
    radii = np.linspace(minimum * 1.001, minimum * 4, 500)
    assert all(pair.energy_gradient(r)[1] > 0 for r in radii)
    for radius in (1.5 * minimum, 2. * minimum, 3. * minimum):
        step = 1.e-5
        energy, gradient = pair.energy_gradient(radius)
        below, lower_gradient = pair.energy_gradient(radius - step)
        above, upper_gradient = pair.energy_gradient(radius + step)
        assert gradient == pytest.approx((above - below) / (2 * step), rel=1e-7)
        assert (upper_gradient - gradient) / step == pytest.approx(
            (gradient - lower_gradient) / step, rel=2e-4,
        )
    assert pair.energy_gradient(40)[0] == pytest.approx(-pair.c6_hartree_bohr6 / 40**6)


def test_clco_argon_field_has_no_gas_charge_response_and_has_analytic_forces():
    angle = np.deg2rad(129.1)
    molecule = np.array([[1.8*np.cos(angle), 1.8*np.sin(angle), 0.], [0., 0., 0.], [1.15, 0., 0.]])
    seed = compile_zaff_seed_model(("Cl", "C", "O"), molecule)
    assert seed["topology_bonds"] == [[0, 1], [1, 2]]
    seed["charge_response"]["default_model"] = "variational_qeq_sqe"
    evaluator = Zaff0NobleGasCollision(seed, "Ar")
    assert len(evaluator.molecule.charge_response.sites) == 3
    assert evaluator.gas_prior.vdw_well_depth_kcal_per_mol == .185
    xyz = np.vstack((molecule, [.2, -.5, 5.])) / BOHR_TO_ANGSTROM
    result = evaluator.energy_gradient(xyz)
    np.testing.assert_allclose(result.gradient_hartree_per_bohr.sum(axis=0), 0, atol=1e-10)
    np.testing.assert_allclose(np.cross(xyz, result.gradient_hartree_per_bohr).sum(axis=0),
                               0, atol=1e-10)
    step = 1.e-4
    for index in (0, 9, 11):
        shift = np.zeros_like(xyz)
        shift.flat[index] = step
        plus = evaluator.energy_gradient(xyz + shift).energy_hartree
        minus = evaluator.energy_gradient(xyz - shift).energy_hartree
        assert result.gradient_hartree_per_bohr.flat[index] == pytest.approx(
            (plus - minus) / (2 * step), rel=5e-6, abs=1e-10,
        )
