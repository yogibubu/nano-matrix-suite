from __future__ import annotations

import numpy as np
import pytest

from matrix_architect import (
    GfnffPreparedBondLayer,
    GfnffPreparedNCILayer,
    compile_gfnff_migration_model,
    compile_zaff_seed_model,
)
from matrix_zaff import GFNFFNCIModel


def _coordinates() -> np.ndarray:
    return np.asarray(
        (
            (0.0, 0.0, 0.0),
            (4.0, 0.0, 0.0),
            (2.9, 0.2, 0.1),
            (0.0, 5.0, 0.0),
            (4.0, 5.0, 0.2),
            (2.9, 5.2, 0.0),
            (4.1, 6.5, 0.4),
            (3.9, 3.4, -0.3),
            (5.8, 0.1, 0.2),
        )
    )


def _prepared(*, coverage_certified: bool = True) -> GfnffPreparedNCILayer:
    return GfnffPreparedNCILayer(
        hydrogen_bond_atoms=np.asarray(
            (
                (0, 1, 2, -1, -1, -1, -1),
                (3, 4, 5, 6, 7, -1, -1),
                (0, 1, 2, 8, 3, -1, -1),
                (3, 4, 5, 6, 7, 8, -1),
            )
        ),
        hydrogen_bond_parameters=np.asarray(
            (
                # mode, qH, rAB, out-of-line, long, alpha, short,
                # caa/constant, cbb, ca2, cb2, pBH, pAB, neighbor cut,
                # N, scale, LP distance, LP cut, bend ref/shift,
                # torsion shift/count
                (
                    1,
                    0.8,
                    2.5,
                    4.0,
                    25.0,
                    2.0,
                    0.8,
                    0.5,
                    0.6,
                    0.7,
                    0.8,
                    0,
                    0,
                    3,
                    0,
                    1,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                ),
                (
                    2,
                    0.85,
                    2.6,
                    4.0,
                    25.0,
                    2.0,
                    0.8,
                    0.5,
                    0,
                    0,
                    0,
                    1.2,
                    -0.2,
                    3,
                    2,
                    1,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                ),
                (
                    3,
                    0.82,
                    2.6,
                    4.0,
                    25.0,
                    2.0,
                    0.8,
                    0.45,
                    0,
                    0,
                    0,
                    1.2,
                    -0.2,
                    3,
                    2,
                    1,
                    0.35,
                    56.0,
                    0,
                    0,
                    0,
                    0,
                ),
                (
                    4,
                    0.78,
                    2.6,
                    4.0,
                    25.0,
                    2.0,
                    0.8,
                    0.42,
                    0,
                    0,
                    0,
                    1.2,
                    -0.2,
                    3,
                    1,
                    1,
                    0,
                    0,
                    2.0943951023931953,
                    0.2,
                    0.3,
                    2,
                ),
            )
        ),
        halogen_bond_atoms=np.asarray(((0, 1, 8),)),
        halogen_bond_parameters=np.asarray(((0.4, 3.0, 4.0, 25.0, 2.0, 0.8, 1.0),)),
        bonded_atm_atoms=np.asarray(((3, 4, 6),)),
        bonded_atm_amplitudes_hartree_bohr9=np.asarray((0.02,)),
        coverage_certified=coverage_certified,
    )


def test_exact_gfnff_nci_gradient_and_hvp_match_finite_differences() -> None:
    model = GFNFFNCIModel.from_record(_prepared().record(9))
    coordinates = _coordinates()
    direction = np.asarray(
        (
            (0.10, -0.04, 0.03),
            (-0.08, 0.05, 0.02),
            (0.03, -0.06, 0.07),
            (-0.02, 0.08, -0.05),
            (0.04, -0.03, 0.06),
            (-0.07, 0.00, -0.09),
            (0.02, 0.06, -0.04),
            (-0.05, -0.02, 0.08),
            (0.01, -0.07, 0.03),
        )
    )
    result = model.evaluate(coordinates)
    product = model.hessian_vector_product(coordinates, direction)
    step = 2.0e-5
    plus = model.evaluate(coordinates + step * direction)
    minus = model.evaluate(coordinates - step * direction)

    assert result.gradient_hartree_per_bohr @ direction.reshape(-1) == pytest.approx(
        (plus.energy_hartree - minus.energy_hartree) / (2.0 * step), abs=2.0e-10
    )
    np.testing.assert_allclose(
        product,
        (plus.gradient_hartree_per_bohr - minus.gradient_hartree_per_bohr) / (2.0 * step),
        atol=3.0e-8,
        rtol=5.0e-7,
    )
    assert (
        result.hydrogen_bond_count,
        result.halogen_bond_count,
        result.bonded_atm_count,
    ) == (4, 1, 1)


def test_architect_nci_coverage_is_explicit_and_fail_closed() -> None:
    coordinates = _coordinates()
    seed = compile_zaff_seed_model(tuple("CCOCCONCF"), coordinates)
    topology = tuple(tuple(pair) for pair in seed["topology_bonds"])
    bonds = GfnffPreparedBondLayer(
        bonds=topology,
        amplitudes_hartree=-np.full(len(topology), 0.2),
        exponents_per_bohr2=np.full(len(topology), 0.8),
        reference_distances_bohr=np.full(len(topology), 1.5),
    )

    certified = compile_gfnff_migration_model(seed, bonds, nci=_prepared())
    uncertified = compile_gfnff_migration_model(
        seed, bonds, nci=_prepared(coverage_certified=False)
    )

    assert certified["gfnff_nci"]["derivative_storage"] == "MATRIX_FREE"
    assert certified["gfnff_migration"]["implemented_term_families"] == [
        "bond",
        "hydrogen_bond",
        "halogen_bond",
        "bonded_atm",
    ]
    assert "hydrogen_bond" in uncertified["gfnff_migration"]["missing_term_families"]
    assert uncertified["gfnff_migration"]["calculator_ready"] is False


def test_architect_rejects_unimplemented_hydrogen_bond_variant() -> None:
    parameters = np.zeros((1, 22))
    parameters[0, (0, 1, 2, 3, 4, 5, 6, 15)] = (5, 0.8, 2.5, 4, 25, 2, 0.8, 1)
    with pytest.raises(ValueError, match="unsupported GFN-FF hydrogen-bond variant"):
        GfnffPreparedNCILayer(
            hydrogen_bond_atoms=np.asarray(((0, 1, 2, -1, -1, -1, -1),)),
            hydrogen_bond_parameters=parameters,
        )
