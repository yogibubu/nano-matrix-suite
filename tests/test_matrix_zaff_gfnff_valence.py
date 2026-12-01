from __future__ import annotations

import numpy as np
import pytest

from matrix_architect import (
    GfnffPreparedBondLayer,
    GfnffPreparedValenceLayer,
    compile_gfnff_migration_model,
    compile_zaff_seed_model,
)
from matrix_zaff import GFNFFValenceModel


def _coordinates() -> np.ndarray:
    return np.asarray(
        (
            (0.0, 0.0, 0.0),
            (1.8, 0.1, 0.0),
            (3.3, 0.9, -0.2),
            (4.7, 0.2, 0.8),
            (1.6, -1.4, 0.5),
            (3.0, 2.0, 0.9),
        )
    )


def _model() -> GFNFFValenceModel:
    return GFNFFValenceModel(
        angle_atoms=np.asarray(((0, 1, 2), (1, 2, 5))),
        angle_parameters=np.asarray(
            (
                (1.95, 0.18, 9.0, 10.0),
                (np.pi, 0.11, 10.0, 11.0),
            )
        ),
        torsion_atoms=np.asarray(
            (
                (0, 1, 2, 3),
                (1, 0, 4, 2),
                (2, 1, 5, 3),
            )
        ),
        torsion_parameters=np.asarray(
            (
                (3.0, 3.0, 0.25, 0.035, 9.0, 10.0, 11.0),
                (0.0, 0.0, 0.0, 0.022, 8.0, 8.5, 9.0),
                (-1.0, 0.0, 0.35, 0.018, 9.0, 9.5, 10.0),
            )
        ),
        special_torsion_atoms=np.asarray(((0, 1, 2, 5),)),
        special_torsion_amplitudes_hartree=np.asarray((3.75e-4,)),
    )


def test_exact_gfnff_valence_gradient_and_hvp_match_finite_differences() -> None:
    model = _model()
    coordinates = _coordinates()
    direction = np.asarray(
        (
            (0.10, -0.04, 0.03),
            (-0.08, 0.05, 0.02),
            (0.03, -0.06, 0.07),
            (-0.02, 0.08, -0.05),
            (0.04, -0.03, 0.06),
            (-0.07, 0.00, -0.09),
        )
    )
    result = model.evaluate(coordinates)
    product = model.hessian_vector_product(coordinates, direction)
    step = 2.0e-5
    plus = model.evaluate(coordinates + step * direction)
    minus = model.evaluate(coordinates - step * direction)

    assert result.gradient_hartree_per_bohr @ direction.reshape(-1) == pytest.approx(
        (plus.energy_hartree - minus.energy_hartree) / (2.0 * step),
        abs=3.0e-10,
    )
    np.testing.assert_allclose(
        product,
        (plus.gradient_hartree_per_bohr - minus.gradient_hartree_per_bohr) / (2.0 * step),
        atol=5.0e-8,
        rtol=5.0e-7,
    )
    assert (result.angle_count, result.torsion_count, result.special_torsion_count) == (
        2,
        3,
        1,
    )


@pytest.mark.parametrize("epsilon", (0.0, 1e-7, 0.2))
def test_cosine_angle_has_regular_gradient_and_hvp_at_linear_geometry(epsilon):
    model = GFNFFValenceModel(
        angle_atoms=np.array([[0, 1, 2]]),
        angle_parameters=np.array([[1.95, 0.18, 9.0, 10.0]]),
        torsion_atoms=np.empty((0, 4), dtype=int),
        torsion_parameters=np.empty((0, 7)),
        special_torsion_atoms=np.empty((0, 4), dtype=int),
        special_torsion_amplitudes_hartree=np.empty(0),
    )
    xyz = np.array([[-1.8, 0., 0.], [0., 0., 0.], [1.9, epsilon, 0.]])
    direction = np.array([[.1, .2, -.1], [-.1, .1, .2], [0., -.3, -.1]])
    step = 1e-5
    result = model.evaluate(xyz)
    plus, minus = model.evaluate(xyz + step * direction), model.evaluate(xyz - step * direction)
    assert np.all(np.isfinite(result.gradient_hartree_per_bohr))
    assert result.gradient_hartree_per_bohr @ direction.ravel() == pytest.approx(
        (plus.energy_hartree - minus.energy_hartree) / (2 * step), abs=1e-10
    )
    np.testing.assert_allclose(
        model.hessian_vector_product(xyz, direction),
        (plus.gradient_hartree_per_bohr - minus.gradient_hartree_per_bohr) / (2 * step),
        atol=1e-9, rtol=1e-7,
    )


def test_architect_marks_three_valence_families_but_remains_fail_closed() -> None:
    coordinates = np.asarray(((0.0, 0.0, 0.0), (0.75, 0.0, 0.0), (1.2, 0.7, 0.0), (1.8, 1.0, 0.5)))
    seed = compile_zaff_seed_model(("C", "C", "C", "H"), coordinates)
    topology = tuple(tuple(pair) for pair in seed["topology_bonds"])
    bonds = GfnffPreparedBondLayer(
        bonds=topology,
        amplitudes_hartree=-np.full(len(topology), 0.2),
        exponents_per_bohr2=np.full(len(topology), 0.8),
        reference_distances_bohr=np.full(len(topology), 1.5),
    )
    valence = GfnffPreparedValenceLayer(
        angle_atoms=((0, 1, 2),),
        angle_parameters=np.asarray(((1.9, 0.2, 9.0, 9.0),)),
        torsion_atoms=((0, 1, 2, 3),),
        torsion_parameters=np.asarray(((3.0, 3.0, 0.0, 0.03, 9.0, 9.0, 9.0),)),
        special_torsion_atoms=((0, 1, 2, 3),),
        special_torsion_amplitudes_hartree=np.asarray((3.75e-4,)),
    )
    compiled = compile_gfnff_migration_model(seed, bonds, valence=valence)

    assert compiled["gfnff_valence"]["derivative_storage"] == "MATRIX_FREE"
    assert compiled["gfnff_migration"]["implemented_term_families"] == [
        "bond",
        "angle",
        "torsion",
        "special_torsion",
    ]
    assert compiled["gfnff_migration"]["calculator_ready"] is False
