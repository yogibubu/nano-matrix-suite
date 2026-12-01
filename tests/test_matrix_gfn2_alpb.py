"""Checks for the native ALPB polar building block."""

import numpy as np
import pytest

from matrix_gfn2.alpb import (
    ALPBParameters,
    alpb_energy_components_hartree,
    alpb_fixed_charge_energy_gradient_hartree,
    alpb_polar_energy_hartree,
    alpb_polar_matrix_hartree,
    alpb_surface_areas_bohr2,
    born_radii_bohr,
)
from matrix_gfn2.alpb_hessian import (
    ALPBHessianOperator,
    alpb_energy_hessian_vector_product_hartree,
    alpb_geometry_hessian_columns_hartree,
    alpb_mixed_geometry_charge_hartree,
)


def test_methanol_parameters_cover_gfn2_elements():
    parameters = ALPBParameters.gfn2_methanol()
    assert parameters.dielectric == pytest.approx(32.7)
    assert parameters.born_scale == pytest.approx(1.66003361)
    assert len(parameters.radii_bohr) == 94
    assert len(parameters.descreening) == 94
    assert len(parameters.surface_tension_hartree_per_bohr2) == 94


def test_all_tblite_gfn2_alpb_solvents_load_with_complete_parameters():
    names = ALPBParameters.available_gfn2_solvents()
    assert len(names) == 25
    assert {"methanol", "water", "acetone", "dmso", "thf"} <= set(names)
    for name in names:
        parameters = ALPBParameters.gfn2(name)
        assert parameters.solvent == name
        assert parameters.dielectric > 1.0
        assert parameters.born_scale > 0.0
        assert len(parameters.descreening) == 94
        assert len(parameters.radii_bohr) == 94
        assert len(parameters.surface_tension_hartree_per_bohr2) == 94
        assert len(parameters.hydrogen_bond_sqrt_kcal) == 94
    assert ALPBParameters.gfn2("H2O").solvent == "water"
    assert ALPBParameters.gfn2("n-hexane").solvent == "hexane"
    with pytest.raises(ValueError, match="unavailable"):
        ALPBParameters.gfn2("not-a-solvent")


def test_polar_reaction_matrix_has_translation_and_permutation_symmetry():
    parameters = ALPBParameters.gfn2_methanol()
    numbers = np.array([8, 1, 1])
    xyz = np.array([[0.0, 0.0, 0.0], [1.43, 0.0, 1.08], [-1.43, 0.0, 1.08]])
    matrix = alpb_polar_matrix_hartree(xyz, numbers, parameters)
    assert np.allclose(matrix, matrix.T, atol=1.0e-15)
    assert np.all(np.linalg.eigvalsh(matrix) < 0.0)
    assert np.allclose(
        matrix,
        alpb_polar_matrix_hartree(xyz + [11.0, -7.0, 4.0], numbers, parameters),
        atol=1.0e-13,
    )
    permutation = [2, 0, 1]
    permuted = alpb_polar_matrix_hartree(
        xyz[permutation], numbers[permutation], parameters
    )
    assert np.allclose(permuted, matrix[np.ix_(permutation, permutation)])
    charges = np.array([-0.7, 0.35, 0.35])
    energy = alpb_polar_energy_hartree(xyz, numbers, charges, parameters)
    assert energy == pytest.approx(0.5 * charges @ matrix @ charges)
    assert energy < 0.0


def test_born_radii_are_finite_for_mg_pocket():
    parameters = ALPBParameters.gfn2_methanol()
    numbers = np.array([12, 8, 7, 6, 1])
    xyz = np.array(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 3.8], [3.7, 0.0, 0.0],
         [5.5, 0.0, 0.0], [6.5, 0.0, 0.0]]
    )
    radii = born_radii_bohr(xyz, numbers, parameters)
    assert np.all(np.isfinite(radii))
    assert np.all(radii > 0.0)


def test_methanol_full_fixed_charge_energy_decomposition():
    parameters = ALPBParameters.gfn2_methanol()
    numbers = np.array([8, 1, 1])
    xyz = np.array([[0.0, 0.0, 0.0], [1.43, 0.0, 1.08], [-1.43, 0.0, 1.08]])
    charges = np.array([-0.7, 0.35, 0.35])
    areas = alpb_surface_areas_bohr2(xyz, numbers, parameters)
    assert np.all(areas > 0.0)
    components = alpb_energy_components_hartree(xyz, numbers, charges, parameters)
    assert set(components) == {
        "electrostatic", "cavity_dispersion", "hydrogen_bond",
        "reference_shift", "total",
    }
    assert components["total"] == pytest.approx(
        sum(value for key, value in components.items() if key != "total")
    )
    moved = alpb_energy_components_hartree(
        xyz + [2.0, 3.0, -5.0], numbers, charges, parameters
    )
    assert moved["total"] == pytest.approx(components["total"], abs=1.0e-13)


@pytest.mark.parametrize(
    ("solvent", "charges", "reference"),
    [
        (
            "methanol", [-0.65328225, 0.32664112, 0.32664113],
            [-0.004306476949, -0.002304636592, -0.007550749600,
             0.003944919816, -0.010216943326],
        ),
        (
            "water", [-0.71797470, 0.35898735, 0.35898735],
            [-0.007789333940, 0.001959575494, -0.014697474459,
             0.001080759698, -0.019446473207],
        ),
        (
            "acetone", [-0.64136589, 0.32068295, 0.32068295],
            [-0.002896065700, -0.006099254154, -0.007216280740,
             0.005924141264, -0.010287459330],
        ),
    ],
)
def test_fixed_charge_components_match_xtb_671_reference(solvent, charges, reference):
    xyz_angstrom = np.array(
        [[0.0, 0.0, -0.06210553594663],
         [0.76277119791855, 0.0, 0.53533676484968],
         [-0.76277120576058, 0.0, 0.53533677109695]]
    )
    components = alpb_energy_components_hartree(
        xyz_angstrom * 1.8897261254578281,
        np.array([8, 1, 1]),
        np.asarray(charges),
        ALPBParameters.gfn2(solvent),
    )
    for key, expected in zip(
        ("electrostatic", "cavity_dispersion", "hydrogen_bond",
         "reference_shift", "total"),
        reference,
        strict=True,
    ):
        # xTB's charges file is rounded to eight decimal places.
        assert components[key] == pytest.approx(expected, abs=5.0e-9)


@pytest.mark.parametrize("solvent", ["water", "methanol", "acetone"])
def test_full_fixed_charge_gradient_matches_energy_difference(solvent):
    parameters = ALPBParameters.gfn2(solvent)
    numbers = np.array([8, 1, 1])
    xyz = np.array([[0.0, 0.0, -0.117], [1.43, 0.02, 1.011],
                    [-1.39, -0.01, 1.093]])
    charges = np.array([-0.72, 0.34, 0.38])
    _, gradient = alpb_fixed_charge_energy_gradient_hartree(
        xyz, numbers, charges, parameters
    )
    difference = np.zeros_like(xyz)
    step = 1.0e-5
    for atom in range(3):
        for axis in range(3):
            plus = xyz.copy()
            minus = xyz.copy()
            plus[atom, axis] += step
            minus[atom, axis] -= step
            difference[atom, axis] = (
                alpb_energy_components_hartree(
                    plus, numbers, charges, parameters
                )["total"]
                - alpb_energy_components_hartree(
                    minus, numbers, charges, parameters
                )["total"]
            ) / (2.0 * step)
    assert np.max(np.abs(gradient - difference)) < 2.0e-7
    assert np.max(np.abs(np.sum(gradient, axis=0))) < 1.0e-12


@pytest.mark.parametrize("solvent", ["methanol", "water", "acetone"])
def test_alpb_analytic_hessian_vector_matches_gradient_difference(solvent):
    pytest.importorskip("torch")
    parameters = ALPBParameters.gfn2(solvent)
    numbers = np.array([8, 1, 1])
    xyz = np.array([[0.0, 0.0, -0.117], [1.43, 0.02, 1.011],
                    [-1.39, -0.01, 1.093]])
    # A nonzero net charge also exercises the ALPB shape correction.
    charges = np.array([-0.62, 0.30, 0.42])
    direction = np.array([[0.1, 0.2, 0.3], [-0.2, 0.3, 0.1],
                          [0.2, -0.1, -0.2]])
    charge_direction = np.array([0.01, -0.02, 0.03])
    hessian_product, _ = alpb_energy_hessian_vector_product_hartree(
        xyz, numbers, charges, parameters, direction, charge_direction,
    )
    step = 1.0e-4
    plus = alpb_fixed_charge_energy_gradient_hartree(
        xyz + step * direction, numbers,
        charges + step * charge_direction, parameters,
    )[1]
    minus = alpb_fixed_charge_energy_gradient_hartree(
        xyz - step * direction, numbers,
        charges - step * charge_direction, parameters,
    )[1]
    assert np.max(np.abs(hessian_product - (plus - minus) / (2 * step))) < 1.0e-8


def test_reusable_alpb_hessian_operator_matches_independent_products():
    pytest.importorskip("torch")
    parameters = ALPBParameters.gfn2("methanol")
    numbers = np.array([8, 1, 1])
    xyz = np.array([[0.0, 0.0, -0.117], [1.43, 0.02, 1.011],
                    [-1.39, -0.01, 1.093]])
    charges = np.array([-0.62, 0.30, 0.42])
    operator = ALPBHessianOperator(xyz, numbers, charges, parameters)
    directions = (
        (np.eye(9)[2].reshape(3, 3), np.zeros(3)),
        (np.zeros((3, 3)), np.eye(3)[1]),
        (np.ones((3, 3)) * 0.1, np.array([0.01, -0.02, 0.03])),
    )
    for coordinate_direction, charge_direction in directions:
        reusable = operator.matvec(coordinate_direction, charge_direction)
        independent = alpb_energy_hessian_vector_product_hartree(
            xyz, numbers, charges, parameters,
            coordinate_direction, charge_direction,
        )
        assert np.max(np.abs(reusable[0] - independent[0])) < 1.0e-12
        assert np.max(np.abs(reusable[1] - independent[1])) < 1.0e-12
    batched = operator.matvec_batch(
        np.stack([item[0] for item in directions]),
        np.stack([item[1] for item in directions]),
    )
    for index, (coordinate_direction, charge_direction) in enumerate(directions):
        independent = alpb_energy_hessian_vector_product_hartree(
            xyz, numbers, charges, parameters,
            coordinate_direction, charge_direction,
        )
        assert np.max(np.abs(batched[0][index] - independent[0])) < 1.0e-12
        assert np.max(np.abs(batched[1][index] - independent[1])) < 1.0e-12
    mixed = alpb_mixed_geometry_charge_hartree(xyz, numbers, charges, parameters)
    for atom in range(3):
        charge_direction = np.eye(3)[atom]
        reference, _ = operator.matvec(np.zeros((3, 3)), charge_direction)
        assert np.max(np.abs(mixed[:, atom] - reference.ravel())) < 1.0e-12
    columns = np.array([0, 2, 8])
    geometry_block = alpb_geometry_hessian_columns_hartree(
        xyz, numbers, charges, parameters, columns,
    )
    for local, coordinate in enumerate(columns):
        reference, _ = operator.matvec(
            np.eye(9)[coordinate].reshape(3, 3), np.zeros(3),
        )
        assert np.max(np.abs(geometry_block[:, local] - reference.ravel())) < 1.0e-12


def test_self_consistent_alpb_hessian_matches_fresh_gradient_differences():
    pytest.importorskip("torch")
    from matrix_gfn2 import GFN2Calculator

    xyz = np.array(
        [[0.0, 0.0, -0.06210553594663],
         [0.76277119791855, 0.0, 0.53533676484968],
         [-0.76277120576058, 0.0, 0.53533677109695]]
    )
    def calculator():
        return GFN2Calculator(
            ["O", "H", "H"], charge=0, multiplicity=1,
            density_solver="auto", alpb_solvent="methanol",
        )

    worker = calculator()
    state = worker.evaluate(
        xyz, retain_orbitals=True, compute_bond_orders=False,
    ).orbital_state
    analytic = worker.ground_state_hessian(state)
    numerical = np.empty((9, 9))
    eye = np.eye(9).reshape(9, 3, 3)
    step_angstrom = 2.0e-4
    for column in range(9):
        # A new session at each displaced geometry avoids the dense SCF's
        # warm-start-dependent stopping threshold in a stringent FD check.
        plus = calculator().evaluate(
            xyz + step_angstrom * eye[column], compute_bond_orders=False,
        ).gradient_hartree_per_bohr
        minus = calculator().evaluate(
            xyz - step_angstrom * eye[column], compute_bond_orders=False,
        ).gradient_hartree_per_bohr
        numerical[:, column] = (
            (plus - minus) / (2.0 * step_angstrom * 1.8897261254578281)
        ).ravel()
    assert np.max(np.abs(analytic.hessian_hartree_per_bohr2 - numerical)) < 2.0e-6
    assert analytic.reciprocity_error_hartree_per_bohr2 < 2.0e-6
    assert analytic.translational_residual_hartree_per_bohr2 < 2.0e-6
    operator = worker.ground_state_hessian_operator(state)
    direction = np.arange(9, dtype=float) / 9.0
    assert np.max(np.abs(
        operator.matvec(direction)
        - analytic.hessian_hartree_per_bohr2 @ direction
    )) < 2.0e-7
    parallel = worker.ground_state_hessian_matrix_free(state, workers=2)
    assert np.max(np.abs(
        parallel.hessian_hartree_per_bohr2
        - analytic.hessian_hartree_per_bohr2
    )) < 2.0e-7


def test_alpb_surface_neighbor_screening_preserves_distant_fragment_derivatives():
    pytest.importorskip("torch")
    parameters = ALPBParameters.gfn2("methanol")
    one = np.array([[0.0, 0.0, 0.0], [1.43, 0.0, 1.08],
                    [-1.43, 0.0, 1.08]])
    xyz = np.vstack((one, one + [25.0, 0.0, 0.0]))
    numbers = np.array([8, 1, 1, 8, 1, 1])
    charges = np.array([-0.7, 0.35, 0.35] * 2)
    direction = np.arange(18, dtype=float).reshape(6, 3) / 100.0
    areas = alpb_surface_areas_bohr2(xyz, numbers, parameters)
    assert np.allclose(
        areas[:3], alpb_surface_areas_bohr2(one, numbers[:3], parameters),
        atol=1.0e-12,
    )
    analytic, _ = alpb_energy_hessian_vector_product_hartree(
        xyz, numbers, charges, parameters, direction, np.zeros(6),
    )
    step = 1.0e-4
    plus = alpb_fixed_charge_energy_gradient_hartree(
        xyz + step * direction, numbers, charges, parameters,
    )[1]
    minus = alpb_fixed_charge_energy_gradient_hartree(
        xyz - step * direction, numbers, charges, parameters,
    )[1]
    assert np.max(np.abs(analytic - (plus - minus) / (2 * step))) < 1.0e-8
