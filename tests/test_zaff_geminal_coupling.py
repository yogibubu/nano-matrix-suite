from __future__ import annotations

import numpy as np
import pytest

from matrix_architect.model import ZaffForceField, evaluate_force_field
from matrix_zaff.geminal_coupling import ZaffGeminalXHCoupling


def test_geminal_kij_is_zero_without_fit_and_dissociates_with_fit() -> None:
    reference_bohr = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.8], [1.7, 0.0, 0.0]])
    coupling = ZaffGeminalXHCoupling(0, 1, 2, 1.8, 1.7, 1.0, 1.1, -0.017)
    cross_hessian = coupling.reference_hessian(reference_bohr)
    from matrix_architect.model import BOHR_TO_ANGSTROM

    plain = ZaffForceField(
        atoms=("O", "H", "H"),
        reference_coordinates_angstrom=reference_bohr * BOHR_TO_ANGSTROM,
        hessian_hartree_per_bohr2=np.zeros_like(cross_hessian),
    )
    assert plain.geminal_xh_couplings == ()
    assert plain.to_dict()["geminal_xh_couplings"] == []
    assert evaluate_force_field(plain, reference_bohr * BOHR_TO_ANGSTROM).energy_hartree == 0.0
    fitted = ZaffForceField(
        atoms=plain.atoms,
        reference_coordinates_angstrom=plain.reference_coordinates_angstrom,
        hessian_hartree_per_bohr2=cross_hessian,
        geminal_xh_couplings=(coupling,),
    )
    assert ZaffForceField.from_dict(fitted.to_dict()).geminal_xh_couplings == (coupling,)
    assert fitted.to_dict()["model"] == "ZAFF_COMPILED_HARMONIC_WITH_DISSOCIATING_GEMINAL_XH_V1"
    at_reference = evaluate_force_field(fitted, fitted.reference_coordinates_angstrom)
    np.testing.assert_allclose(at_reference.hessian_hartree_per_bohr2, cross_hessian, atol=1.0e-12)
    xyz = reference_bohr.copy()
    xyz[1, 2] += 0.15
    xyz[2, 0] += 0.12
    result = evaluate_force_field(fitted, xyz * BOHR_TO_ANGSTROM)
    h = 1.0e-5
    plus = xyz.copy(); plus[1, 2] += h
    minus = xyz.copy(); minus[1, 2] -= h
    plus_energy = evaluate_force_field(fitted, plus * BOHR_TO_ANGSTROM, properties=("energy",)).energy_hartree
    minus_energy = evaluate_force_field(fitted, minus * BOHR_TO_ANGSTROM, properties=("energy",)).energy_hartree
    assert result.gradient_hartree_per_bohr[5] == pytest.approx((plus_energy - minus_energy) / (2 * h), abs=1.0e-9)
    plus_gradient = evaluate_force_field(fitted, plus * BOHR_TO_ANGSTROM, properties=("gradient",)).gradient_hartree_per_bohr
    minus_gradient = evaluate_force_field(fitted, minus * BOHR_TO_ANGSTROM, properties=("gradient",)).gradient_hartree_per_bohr
    np.testing.assert_allclose(result.hessian_hartree_per_bohr2[:, 5], (plus_gradient - minus_gradient) / (2 * h), atol=1.0e-8)
    far = reference_bohr.copy()
    far[1, 2] = 20.0
    far[2, 0] += 0.2
    assert abs(evaluate_force_field(fitted, far * BOHR_TO_ANGSTROM, properties=("energy",)).energy_hartree) < 1.0e-12
