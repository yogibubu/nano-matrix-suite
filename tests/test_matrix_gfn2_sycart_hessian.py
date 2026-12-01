from __future__ import annotations

import numpy as np

from matrix_gfn2 import (
    GFN2Calculator,
    build_sycart_hessian_plan,
    harmonic_analysis,
    numerical_hessian,
    optimize_geometry,
    sycart_hessian_to_sonic,
    sycart_numerical_hessian,
    sycart_to_sonic_matrix,
)


def _water_symmetry_adapted_sycart(coordinates: np.ndarray) -> tuple[np.ndarray, tuple[str, ...]]:
    def internals(values: np.ndarray) -> np.ndarray:
        oh1 = values[1] - values[0]
        oh2 = values[2] - values[0]
        lengths = np.asarray((np.linalg.norm(oh1), np.linalg.norm(oh2)))
        angle = np.arccos(np.dot(oh1, oh2) / np.prod(lengths))
        return np.asarray(((lengths[0] + lengths[1]) / np.sqrt(2.0), angle,
                           (lengths[0] - lengths[1]) / np.sqrt(2.0)))

    rows = np.zeros((3, 9))
    step = 1.0e-5
    flat = coordinates.reshape(-1)
    for column in range(9):
        positive = flat.copy()
        negative = flat.copy()
        positive[column] += step
        negative[column] -= step
        rows[:, column] = (
            internals(positive.reshape(3, 3)) - internals(negative.reshape(3, 3))
        ) / (2.0 * step)
    centered = coordinates - np.mean(coordinates, axis=0, keepdims=True)
    rigid = np.zeros((9, 6))
    rigid[:, :3] = np.tile(np.eye(3), (3, 1))
    for atom, vector in enumerate(centered):
        offset = 3 * atom
        rigid[offset:offset + 3, 3:] = np.asarray(
            ((0.0, -vector[2], vector[1]),
             (vector[2], 0.0, -vector[0]),
             (-vector[1], vector[0], 0.0))
        )
    _, singular, vh = np.linalg.svd(rigid.T, full_matrices=True)
    rank = np.count_nonzero(singular > singular[0] * 1.0e-12)
    rigid_basis = vh[:rank].T
    projected = (np.eye(9) - rigid_basis @ rigid_basis.T) @ rows.T
    basis = np.linalg.qr(projected)[0]
    return basis, ("A1", "A1", "B2")


def test_sycart_hessian_matches_projected_cartesian_reference() -> None:
    atoms = ("O", "H", "H")
    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (0.758602, 0.0, 0.504284), (-0.758602, 0.0, 0.504284))
    )
    calculator = GFN2Calculator(
        atoms,
        maximum_scf_iterations=200,
        scf_mixer_tolerance=1.0e-9,
        scf_energy_tolerance_hartree=1.0e-10,
    )
    optimized = optimize_geometry(
        calculator,
        coordinates,
        maximum_iterations=60,
        gradient_tolerance_hartree_per_bohr=1.0e-6,
    )
    assert optimized.converged

    basis, irreps = _water_symmetry_adapted_sycart(optimized.coordinates_angstrom)
    plan = build_sycart_hessian_plan(
        atoms,
        optimized.coordinates_angstrom,
        basis_cartesian_from_sycart=basis,
        irreps=irreps,
        step_bohr=1.0e-3,
    )
    result = sycart_numerical_hessian(calculator, plan, workers=1)
    cartesian_reference = numerical_hessian(
        calculator, optimized.coordinates_angstrom, workers=1, step_bohr=1.0e-3
    )
    projected_reference = plan.basis.T @ cartesian_reference @ plan.basis
    np.testing.assert_allclose(
        result.hessian_hartree_per_coordinate2,
        projected_reference,
        atol=1.2e-5,
        rtol=0.0,
    )
    assert result.hessian_hartree_per_coordinate2[0, 2] == 0.0
    assert result.hessian_hartree_per_coordinate2[1, 2] == 0.0
    assert np.linalg.matrix_rank(result.hessian_hartree_per_coordinate2) == 3

    cartesian = plan.basis @ result.hessian_hartree_per_coordinate2 @ plan.basis.T
    harmonic = harmonic_analysis(
        cartesian,
        optimized.coordinates_angstrom,
        np.asarray((15.999, 1.008, 1.008)),
    )
    assert np.all(harmonic.frequencies_cm1 > 0.0)


def test_stationary_hessian_sycart_sonic_congruence() -> None:
    atoms = ("O", "H", "H")
    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (0.75, 0.0, 0.50), (-0.75, 0.0, 0.50))
    )
    basis, irreps = _water_symmetry_adapted_sycart(coordinates)
    plan = build_sycart_hessian_plan(
        atoms,
        coordinates,
        basis_cartesian_from_sycart=basis,
        irreps=irreps,
    )
    hessian = np.asarray(
        ((1.2, 0.1, -0.2), (0.1, 0.9, 0.3), (-0.2, 0.3, 1.5))
    )
    coordinate_change = np.asarray(
        ((1.0, 0.2, 0.0), (0.0, 1.1, 0.1), (0.1, 0.0, 0.8))
    )
    sonic_b_cartesian = coordinate_change @ plan.basis.T
    sonic = sycart_hessian_to_sonic(plan, hessian, sonic_b_cartesian)
    jacobian = sycart_to_sonic_matrix(plan, sonic_b_cartesian)
    np.testing.assert_allclose(jacobian.T @ sonic @ jacobian, hessian, atol=2.0e-12)


def test_matrix_free_analytic_hessian_projects_directly_to_sycart() -> None:
    atoms = ("O", "H", "H")
    coordinates = np.asarray(
        ((0.0, 0.0, 0.0), (0.758602, 0.0, 0.504284), (-0.758602, 0.0, 0.504284))
    )
    basis, irreps = _water_symmetry_adapted_sycart(coordinates)
    plan = build_sycart_hessian_plan(
        atoms,
        coordinates,
        basis_cartesian_from_sycart=basis,
        irreps=irreps,
    )
    calculator = GFN2Calculator(atoms, temperature_kelvin=0.0)
    state = calculator.evaluate(
        coordinates, retain_orbitals=True, compute_bond_orders=False
    ).orbital_state
    dense = calculator.ground_state_hessian(state).hessian_hartree_per_bohr2
    projected_reference = plan.basis.T @ dense @ plan.basis
    projected = calculator.ground_state_hessian_operator(state).project_sycart(plan)
    vector = np.asarray((0.3, -0.2, 0.4))

    np.testing.assert_allclose(
        projected.matvec(vector),
        projected_reference @ vector,
        atol=2.0e-8,
        rtol=2.0e-7,
    )
    result = projected.lowest_eigenpairs(
        1,
        diagonal=np.diag(projected_reference),
        backend="python-davidson",
        tolerance=5.0e-8,
    )
    assert result.converged
    np.testing.assert_allclose(
        result.eigenvalues[0], np.linalg.eigvalsh(projected_reference)[0], atol=2.0e-8
    )
