from __future__ import annotations

import math

import numpy as np
import pytest

from matrix_architect import (
    compile_uff_model,
    evaluate_uff_model,
    load_uff_model,
    load_uff_parameters,
    save_uff_model,
)


BOHR_TO_ANGSTROM = 0.52917721092


def _water() -> tuple[tuple[str, ...], np.ndarray]:
    return (
        ("O", "H", "H"),
        np.asarray(
            (
                (0.000000, 0.000000, 0.000000),
                (0.957200, 0.000000, 0.000000),
                (-0.239987, 0.927297, 0.000000),
            )
        ),
    )


def test_architect_bundles_complete_classic_uff_parameter_table() -> None:
    table = load_uff_parameters()

    assert len(table) == 127
    assert table["H_"].r1_angstrom == 0.354
    assert table["C_3"].theta0_radian == np.deg2rad(109.47)
    assert table["O_3"].electronegativity == 8.741
    assert table["Fe6+2"].effective_charge == 2.43


def test_architect_uff_hydrogen_bond_uses_original_equations() -> None:
    model = compile_uff_model(("H", "H"), np.asarray(((0.0, 0.0, 0.0), (0.74, 0.0, 0.0))))

    term = model.bonds[0]
    expected_distance = 2.0 * 0.354
    expected_force = 2.0 * 332.06 * 0.712**2 / expected_distance**3
    assert term.bond_order == 1.0
    assert term.equilibrium_angstrom == expected_distance
    assert term.force_kcal_mol_angstrom2 == pytest.approx(expected_force)


def test_architect_uff_gradient_matches_independent_finite_difference() -> None:
    atoms, coordinates = _water()
    model = compile_uff_model(atoms, coordinates)
    analytic = evaluate_uff_model(model, coordinates, properties=("energy", "gradient"))
    assert analytic.gradient_hartree_per_bohr is not None
    step_angstrom = 1.0e-6
    numerical = np.zeros(coordinates.size)
    for index in range(coordinates.size):
        plus = coordinates.reshape(-1).copy()
        minus = coordinates.reshape(-1).copy()
        plus[index] += step_angstrom
        minus[index] -= step_angstrom
        plus_energy = evaluate_uff_model(
            model, plus.reshape(coordinates.shape), properties=("energy",)
        ).energy_hartree
        minus_energy = evaluate_uff_model(
            model, minus.reshape(coordinates.shape), properties=("energy",)
        ).energy_hartree
        numerical[index] = (
            (plus_energy - minus_energy) / (2.0 * step_angstrom) * BOHR_TO_ANGSTROM
        )

    assert np.max(np.abs(numerical - analytic.gradient_hartree_per_bohr)) < 1.0e-9


def test_architect_uff_is_rigid_body_invariant_and_hessian_is_symmetric() -> None:
    atoms, coordinates = _water()
    model = compile_uff_model(atoms, coordinates)
    reference = evaluate_uff_model(model, coordinates)
    angle = 0.731
    rotation = np.asarray(
        (
            (math.cos(angle), -math.sin(angle), 0.0),
            (math.sin(angle), math.cos(angle), 0.0),
            (0.0, 0.0, 1.0),
        )
    )
    moved = coordinates @ rotation.T + np.asarray((2.3, -1.1, 0.7))
    transformed = evaluate_uff_model(model, moved)

    assert transformed.energy_hartree == pytest.approx(reference.energy_hartree, abs=1.0e-14)
    assert reference.gradient_hartree_per_bohr is not None
    assert transformed.gradient_hartree_per_bohr is not None
    expected_gradient = reference.gradient_hartree_per_bohr.reshape(-1, 3) @ rotation.T
    assert np.allclose(
        transformed.gradient_hartree_per_bohr.reshape(-1, 3),
        expected_gradient,
        atol=2.0e-12,
    )
    assert transformed.hessian_hartree_per_bohr2 is not None
    assert np.allclose(
        transformed.hessian_hartree_per_bohr2,
        transformed.hessian_hartree_per_bohr2.T,
        atol=1.0e-13,
    )


def test_architect_uff_model_round_trip_is_immutable(tmp_path) -> None:
    atoms, coordinates = _water()
    model = compile_uff_model(atoms, coordinates)
    restored = load_uff_model(save_uff_model(tmp_path / "water.uff.json", model))

    assert restored.atom_types == ("O_3", "H_", "H_")
    assert restored.topology_bonds == model.topology_bonds
    assert restored.to_dict() == model.to_dict()


def test_architect_uff_uses_oracle_pi_typing_without_rdkit() -> None:
    atoms = ("C", "C", "H", "H", "H", "H")
    coordinates = np.asarray(
        (
            (-0.670, 0.000, 0.000),
            (0.670, 0.000, 0.000),
            (-1.230, 0.920, 0.000),
            (-1.230, -0.920, 0.000),
            (1.230, 0.920, 0.000),
            (1.230, -0.920, 0.000),
        )
    )

    model = compile_uff_model(atoms, coordinates)

    assert model.atom_types[:2] == ("C_2", "C_2")
    assert model.bonds[0].bond_order == 2.0
