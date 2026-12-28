from __future__ import annotations

import numpy as np
import pytest


def _water():
    return (
        ("O", "H", "H"),
        np.asarray(
            (
                (0.0, 0.0, 0.0),
                (0.758602, 0.0, 0.504284),
                (-0.758602, 0.0, 0.504284),
            )
        ),
    )


def test_oracle_gfn2_contract_freezes_operations_and_orbits() -> None:
    from matrix_oracle import freeze_matrix_gfn2_symmetry

    atoms, coordinates = _water()
    contract = freeze_matrix_gfn2_symmetry(atoms, coordinates)

    assert contract.schema == "matrix.oracle-gfn2.frozen-point-group.v1"
    assert contract.point_group == "C2V"
    assert len(contract.operations) == 4
    assert contract.atom_orbits == ((0,), (1, 2))
    assert len(contract.digest) == 64


def test_symmetry_blocks_preserve_complete_water_result() -> None:
    from matrix_gfn2 import GFN2Calculator
    from matrix_oracle import freeze_matrix_gfn2_symmetry

    atoms, coordinates = _water()
    contract = freeze_matrix_gfn2_symmetry(atoms, coordinates)
    plain = GFN2Calculator(atoms, density_solver="diagonalization").evaluate(
        coordinates
    )
    blocked = GFN2Calculator(
        atoms,
        density_solver="diagonalization",
        symmetry_contract=contract,
    ).evaluate(coordinates)

    assert blocked.energy_hartree == pytest.approx(plain.energy_hartree, abs=2.0e-12)
    np.testing.assert_allclose(
        blocked.gradient_hartree_per_bohr,
        plain.gradient_hartree_per_bohr,
        atol=3.0e-12,
    )
    np.testing.assert_allclose(blocked.charges_electron, plain.charges_electron, atol=3.0e-12)
    assert blocked.cm5_charges_electron is None
    np.testing.assert_allclose(blocked.bond_orders, plain.bond_orders, atol=3.0e-12)
    assert blocked.telemetry is not None
    assert blocked.telemetry.schema == "matrix.gfn2.telemetry.v1.1"
    assert blocked.telemetry.solver.used_backend == "symmetry-blocks"
    assert blocked.telemetry.symmetry_point_group == "C2V"
    assert blocked.telemetry.symmetry_solver_mode == "symmetry-blocked"
    assert blocked.telemetry.symmetry_block_dimensions == (3, 1, 2)
    assert blocked.telemetry.symmetry_shell_orbit_count == 3
    assert blocked.telemetry.symmetry_fock_off_block_error < 2.0e-12
    assert blocked.telemetry.symmetry_density_off_block_error < 2.0e-12
    assert blocked.telemetry.total_wall_seconds >= blocked.telemetry.iscf_wall_seconds
    assert blocked.telemetry.model_wall_seconds > 0.0
    assert blocked.telemetry.initial_solver_wall_seconds > 0.0
    assert blocked.telemetry.final_solver_wall_seconds > 0.0
    assert blocked.telemetry.post_scf_wall_seconds >= blocked.telemetry.final_solver_wall_seconds
    assert blocked.telemetry.gradient_wall_seconds > 0.0
    assert blocked.telemetry.bond_order_wall_seconds > 0.0


def test_expanded_gradient_scc_charges_and_bond_orders_are_point_group_covariant() -> None:
    from matrix_gfn2 import GFN2Calculator
    from matrix_oracle import freeze_matrix_gfn2_symmetry

    atoms, coordinates = _water()
    contract = freeze_matrix_gfn2_symmetry(atoms, coordinates)
    result = GFN2Calculator(
        atoms,
        density_solver="diagonalization",
        symmetry_contract=contract,
    ).evaluate(coordinates)

    assert result.cm5_charges_electron is None
    for operation in contract.operations:
        permutation = np.asarray(operation.permutation, dtype=int)
        rotation = np.asarray(operation.rotation, dtype=float)
        for source, target in enumerate(permutation):
            np.testing.assert_allclose(
                result.gradient_hartree_per_bohr[target],
                rotation @ result.gradient_hartree_per_bohr[source],
                atol=5.0e-11,
                rtol=0.0,
            )
            assert result.charges_electron[target] == pytest.approx(
                result.charges_electron[source], abs=5.0e-12
            )
        mapped_orders = result.bond_orders[np.ix_(permutation, permutation)]
        np.testing.assert_allclose(
            mapped_orders,
            result.bond_orders,
            atol=5.0e-12,
            rtol=0.0,
        )


def test_d_shell_representation_is_certified_for_tetrahedral_iron() -> None:
    from matrix_gfn2 import GFN2Calculator
    from matrix_oracle import freeze_matrix_gfn2_symmetry

    atoms = ("Fe", "H", "H", "H", "H")
    radius = 1.5 / np.sqrt(3.0)
    coordinates = radius * np.asarray(
        (
            (0.0, 0.0, 0.0),
            (1.0, 1.0, 1.0),
            (1.0, -1.0, -1.0),
            (-1.0, 1.0, -1.0),
            (-1.0, -1.0, 1.0),
        )
    )
    contract = freeze_matrix_gfn2_symmetry(atoms, coordinates)
    # The numerical comparison resolves below the unchanged force bound.
    controls = dict(density_solver="diagonalization",
                    scf_energy_tolerance_hartree=1.0e-12,
                    scf_mixer_tolerance=1.0e-12,
                    maximum_scf_iterations=500)
    plain = GFN2Calculator(atoms, **controls).evaluate(coordinates)
    blocked = GFN2Calculator(
        atoms,
        symmetry_contract=contract,
        **controls,
    ).evaluate(coordinates)

    assert contract.point_group == "TD"
    assert len(contract.operations) == 24
    assert blocked.energy_hartree == pytest.approx(plain.energy_hartree, abs=3.0e-12)
    np.testing.assert_allclose(
        blocked.gradient_hartree_per_bohr,
        plain.gradient_hartree_per_bohr,
        atol=4.0e-12,
    )
    assert blocked.telemetry is not None
    assert sum(blocked.telemetry.symmetry_block_dimensions) == len(blocked.density)


def test_frozen_group_rejects_a_symmetry_broken_geometry() -> None:
    from matrix_gfn2 import GFN2Calculator
    from matrix_oracle import freeze_matrix_gfn2_symmetry

    atoms, coordinates = _water()
    contract = freeze_matrix_gfn2_symmetry(atoms, coordinates)
    broken = coordinates.copy()
    broken[1, 2] += 0.02

    with pytest.raises(RuntimeError, match="left frozen C2V symmetry"):
        GFN2Calculator(atoms, symmetry_contract=contract).evaluate(broken)


def _water_adapter():
    from matrix_gfn2 import GFN2Calculator
    from matrix_oracle import freeze_matrix_gfn2_symmetry

    atoms, coordinates = _water()
    contract = freeze_matrix_gfn2_symmetry(atoms, coordinates)
    calculator = GFN2Calculator(atoms, symmetry_contract=contract)
    adapter = calculator._model(coordinates / 0.529177210903)[-2]
    assert adapter is not None
    return adapter, contract, coordinates


def test_irrep_blocks_are_compact_and_certified() -> None:
    adapter, _, _ = _water_adapter()
    assert adapter.block_labels == ("A1", "B1", "B2")
    assert adapter.block_dimensions == (3, 1, 2)
    assert adapter.block_batches == ((1, (1,)), (2, (2,)), (3, (0,)))
    identity = np.eye(adapter.transformation.shape[0])
    blocked = adapter.to_blocks(identity)
    assert blocked.stored_elements < identity.size
    np.testing.assert_allclose(adapter.from_blocks(blocked), identity, atol=2.0e-12)
    assert adapter.commutator_error(identity) < 1.0e-14


def test_frozen_geometry_manifold_preserves_point_group() -> None:
    adapter, _, coordinates = _water_adapter()
    manifold = adapter.geometry_manifold(coordinates)
    displaced = manifold.expand(np.linspace(-0.01, 0.01, manifold.dimension))
    projected = adapter.project_geometry(displaced)
    np.testing.assert_allclose(projected, displaced, atol=2.0e-12)
    np.testing.assert_allclose(manifold.compress(displaced), np.linspace(-0.01, 0.01, manifold.dimension))


def test_symmetry_restart_certifies_contract_and_salc(tmp_path) -> None:
    from matrix_gfn2 import SymmetryRestart

    adapter, _, _ = _water_adapter()
    density = adapter.symmetrize_matrix(np.eye(adapter.transformation.shape[0]))
    restart = SymmetryRestart.create(adapter, density)
    path = tmp_path / "symmetry-restart.npz"
    restart.save(path)
    restored = SymmetryRestart.load(path)
    np.testing.assert_allclose(restored.expand_density(adapter), density, atol=2.0e-12)


def test_symmetry_solver_has_deterministic_orbital_phases() -> None:
    adapter, _, _ = _water_adapter()
    dimension = sum(adapter.block_dimensions)
    fock = adapter.symmetrize_matrix(np.diag(np.linspace(-1.0, 1.0, dimension)))
    energies_a, coefficients_a = adapter.solve(fock)
    energies_b, coefficients_b = adapter.solve(
        fock, reference_coefficients=coefficients_a
    )
    np.testing.assert_array_equal(energies_a, energies_b)
    np.testing.assert_array_equal(coefficients_a, coefficients_b)
    assert np.all(
        coefficients_a[np.argmax(np.abs(coefficients_a), axis=0), np.arange(len(energies_a))]
        >= 0.0
    )


def test_asymmetric_solvent_embedding_uses_full_matrix_without_error() -> None:
    from matrix_gfn2 import GFN2Calculator
    from matrix_oracle import freeze_matrix_gfn2_symmetry

    atoms, coordinates = _water()
    contract = freeze_matrix_gfn2_symmetry(atoms, coordinates)
    result = GFN2Calculator(
        atoms,
        symmetry_contract=contract,
        point_charges_electron=(0.1,),
        point_charge_coordinates_angstrom=np.asarray(((2.0, 0.3, 0.1),)),
    ).evaluate(coordinates)
    assert result.telemetry is not None
    assert result.telemetry.symmetry_point_group == "C2V"
    assert result.telemetry.symmetry_embedding_mode == "symmetry-breaking-full-matrix"
    assert result.telemetry.symmetry_solver_mode == "full-matrix-fallback"
    assert result.telemetry.symmetry_full_matrix_reason is not None
    assert result.telemetry.solver.used_backend != "symmetry-blocks"
    assert result.telemetry.symmetry_block_dimensions == ()
    assert result.telemetry.symmetry_block_storage_fraction == pytest.approx(1.0)
    assert result.telemetry.symmetry_shell_orbit_count == 0


def test_asymmetric_embedding_fallback_survives_geometry_updates() -> None:
    from matrix_gfn2 import GFN2Calculator
    from matrix_oracle import freeze_matrix_gfn2_symmetry

    atoms, coordinates = _water()
    contract = freeze_matrix_gfn2_symmetry(atoms, coordinates)
    calculator = GFN2Calculator(
        atoms,
        symmetry_contract=contract,
        point_charges_electron=(0.1,),
        point_charge_coordinates_angstrom=np.asarray(((2.0, 0.3, 0.1),)),
    )
    reference = GFN2Calculator(
        atoms,
        point_charges_electron=(0.1,),
        point_charge_coordinates_angstrom=np.asarray(((2.0, 0.3, 0.1),)),
    )
    updated = coordinates.copy()
    updated[1:, 2] += 0.01
    first = calculator.evaluate(coordinates)
    second = calculator.evaluate(updated)
    first_reference = reference.evaluate(coordinates)
    second_reference = reference.evaluate(updated)
    assert first.telemetry is not None and second.telemetry is not None
    assert first.telemetry.symmetry_solver_mode == "full-matrix-fallback"
    assert second.telemetry.symmetry_solver_mode == "full-matrix-fallback"
    assert np.isfinite(first.energy_hartree)
    assert np.isfinite(second.energy_hartree)
    assert first.energy_hartree == pytest.approx(first_reference.energy_hartree, abs=2.0e-10)
    assert second.energy_hartree == pytest.approx(second_reference.energy_hartree, abs=2.0e-10)
    np.testing.assert_allclose(
        first.gradient_hartree_per_bohr,
        first_reference.gradient_hartree_per_bohr,
        atol=2.0e-7,
    )
    np.testing.assert_allclose(
        second.gradient_hartree_per_bohr,
        second_reference.gradient_hartree_per_bohr,
        atol=2.0e-7,
    )


def test_symmetric_embedding_retains_irrep_blocks() -> None:
    from matrix_gfn2 import GFN2Calculator
    from matrix_oracle import freeze_matrix_gfn2_symmetry

    atoms, coordinates = _water()
    contract = freeze_matrix_gfn2_symmetry(atoms, coordinates)
    result = GFN2Calculator(
        atoms,
        symmetry_contract=contract,
        point_charges_electron=(0.1,),
        point_charge_coordinates_angstrom=np.mean(coordinates, axis=0)[None, :],
    ).evaluate(coordinates)
    assert result.telemetry is not None
    assert result.telemetry.symmetry_embedding_mode == "symmetry-adapted"
    assert result.telemetry.symmetry_solver_mode == "symmetry-blocked"
    assert result.telemetry.symmetry_embedding_orbits == ((0,),)
    assert result.telemetry.solver.used_backend == "symmetry-blocks"


def test_symmetry_blocks_support_certified_sp2() -> None:
    from matrix_gfn2 import GFN2Calculator
    from matrix_oracle import freeze_matrix_gfn2_symmetry

    atoms, coordinates = _water()
    contract = freeze_matrix_gfn2_symmetry(atoms, coordinates)
    result = GFN2Calculator(
        atoms,
        temperature_kelvin=0.0,
        density_solver="dense-sp2",
        dense_sp2_min_orbitals=1,
        symmetry_contract=contract,
    ).evaluate(coordinates)
    assert result.telemetry is not None
    assert result.telemetry.solver.used_solver == "symmetry-block-sp2"
    assert result.telemetry.solver.idempotency_error < 1.0e-6


def test_symmetry_sp2_gradient_matches_diagonalization_and_finite_difference() -> None:
    from matrix_gfn2 import GFN2Calculator
    from matrix_oracle import freeze_matrix_gfn2_symmetry

    atoms, coordinates = _water()
    contract = freeze_matrix_gfn2_symmetry(atoms, coordinates)
    sp2 = GFN2Calculator(
        atoms,
        temperature_kelvin=0.0,
        density_solver="dense-sp2",
        dense_sp2_min_orbitals=1,
        symmetry_contract=contract,
    )
    diagonal = GFN2Calculator(
        atoms, temperature_kelvin=0.0, density_solver="diagonalization"
    )
    result = sp2.evaluate(coordinates)
    reference = diagonal.evaluate(coordinates)
    np.testing.assert_allclose(
        result.gradient_hartree_per_bohr,
        reference.gradient_hartree_per_bohr,
        atol=2.0e-5,
        rtol=2.0e-5,
    )
    direction = np.zeros_like(coordinates)
    direction[1, 0] = 1.0
    direction[2, 0] = -1.0
    step = 1.0e-4
    plus = sp2.evaluate(coordinates + step * direction).energy_hartree
    minus = sp2.evaluate(coordinates - step * direction).energy_hartree
    finite_difference = (plus - minus) / (2.0 * step)
    # The public test geometry is expressed in Angstrom while the gradient is
    # reported per bohr.
    analytic = float(np.sum(result.gradient_hartree_per_bohr * direction) * 1.8897259886)
    assert finite_difference == pytest.approx(analytic, abs=2.0e-4, rel=2.0e-4)


def test_hessian_modes_and_benchmark_carry_irrep_labels() -> None:
    from matrix_gfn2 import harmonic_analysis, symmetry_benchmark

    adapter, _, coordinates = _water_adapter()
    trial = np.diag(np.linspace(0.5, 2.0, 9))
    hessian = adapter.symmetrize_hessian(trial)
    modes = adapter.classify_cartesian_modes(hessian, (15.999, 1.008, 1.008))
    assert len(modes) == 9
    assert min(mode.irrep_weight for mode in modes) > 1.0 - 2.0e-10
    harmonic = harmonic_analysis(
        hessian,
        coordinates,
        np.asarray((15.999, 1.008, 1.008)),
        symmetry_adapter=adapter,
    )
    assert len(harmonic.mode_irreps) == len(harmonic.frequencies_cm1)
    assert min(harmonic.mode_irrep_weights) > 1.0 - 2.0e-10
    benchmark = symmetry_benchmark(adapter)
    assert benchmark.storage_reduction > 1.0
    assert benchmark.cubic_work_reduction > benchmark.storage_reduction


@pytest.mark.parametrize(
    ("atoms", "coordinates", "multiplicity", "expected_group"),
    (
        (
            ("N", "H", "H", "H"),
            np.asarray(
                ((0.0, 0.0, 0.0), (0.94, 0.0, 0.25),
                 (-0.47, 0.8140638796, 0.25), (-0.47, -0.8140638796, 0.25))
            ),
            1,
            "C3V",
        ),
        (
            ("O", "C", "O"),
            np.asarray(((0.0, 0.0, -1.16), (0.0, 0.0, 0.0), (0.0, 0.0, 1.16))),
            1,
            "DINFH",
        ),
        (
            ("O", "O"),
            np.asarray(((0.0, 0.0, -0.605), (0.0, 0.0, 0.605))),
            3,
            "DINFH",
        ),
    ),
)
def test_symmetry_corpus_energy_gradient_parity(
    atoms, coordinates, multiplicity, expected_group
) -> None:
    from matrix_gfn2 import GFN2Calculator
    from matrix_oracle import freeze_matrix_gfn2_symmetry

    contract = freeze_matrix_gfn2_symmetry(atoms, coordinates)
    plain = GFN2Calculator(atoms, multiplicity=multiplicity).evaluate(coordinates)
    blocked = GFN2Calculator(
        atoms, multiplicity=multiplicity, symmetry_contract=contract
    ).evaluate(coordinates)
    assert contract.point_group == expected_group
    assert blocked.energy_hartree == pytest.approx(plain.energy_hartree, abs=5.0e-12)
    np.testing.assert_allclose(
        blocked.gradient_hartree_per_bohr,
        plain.gradient_hartree_per_bohr,
        atol=5.0e-10,
    )
    assert blocked.telemetry is not None
    assert blocked.telemetry.symmetry_fock_commutator_error < 5.0e-10
    assert blocked.telemetry.symmetry_density_commutator_error < 5.0e-10


def test_symmetry_cache_and_small_system_execution_policy_are_configurable() -> None:
    from matrix_gfn2 import GFN2Calculator
    from matrix_oracle import freeze_matrix_gfn2_symmetry

    atoms, coordinates = _water()
    contract = freeze_matrix_gfn2_symmetry(atoms, coordinates)
    calculator = GFN2Calculator(
        atoms,
        symmetry_contract=contract,
        symmetry_cache_capacity=1,
        symmetry_small_system_host_threshold=256,
    )
    result = calculator.evaluate(coordinates)
    repeat = calculator.evaluate(coordinates)
    assert result.telemetry is not None
    assert repeat.telemetry is not None
    assert repeat.telemetry.symmetry_solver_mode == "symmetry-blocked"
    assert repeat.telemetry.symmetry_cache_hits >= 1
    assert repeat.telemetry.symmetry_cache_misses == 1
    assert len(calculator._symmetry_basis_cache) == 1
    with pytest.raises(ValueError, match="symmetry cache capacity"):
        GFN2Calculator(atoms, symmetry_cache_capacity=0)
