import numpy as np
import pytest


def test_nonlinear_internal_coordinate_step_realizes_bond_targets():
    from matrix_link import nonlinear_internal_coordinate_step

    coordinates = np.asarray([[0.0, 0.0, 0.0], [1.0, 0.2, 0.0]], dtype=float)

    def evaluate(coords):
        delta = coords[1] - coords[0]
        distance = float(np.linalg.norm(delta))
        unit = delta / distance
        b_matrix = np.zeros((1, 6), dtype=float)
        b_matrix[0, :3] = -unit
        b_matrix[0, 3:] = unit
        return np.asarray([distance]), b_matrix

    result = nonlinear_internal_coordinate_step(
        coordinates,
        np.asarray([1.35]),
        evaluate,
    )

    assert result.converged
    assert result.values == pytest.approx([1.35], abs=1.0e-10)
    assert np.linalg.norm(result.residual) < 1.0e-9
    assert result.iterations >= 1


def test_nonlinear_internal_coordinate_step_keeps_fixed_atoms_exactly_fixed():
    from matrix_link import nonlinear_internal_coordinate_step

    coordinates = np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=float)

    def evaluate(coords):
        delta = coords[1] - coords[0]
        distance = float(np.linalg.norm(delta))
        unit = delta / distance
        row = np.zeros((1, 6))
        row[0, :3] = -unit
        row[0, 3:] = unit
        return np.asarray([distance]), row

    result = nonlinear_internal_coordinate_step(
        coordinates,
        np.asarray([1.2]),
        evaluate,
        fixed_atom_indices=(0,),
    )

    assert result.converged
    np.testing.assert_allclose(result.coordinates_angstrom[0], coordinates[0], atol=0.0)
    assert result.coordinates_angstrom[1, 0] == pytest.approx(1.2)


def test_gdv_redq2x_realizes_bond_target_in_bohr_radian_contract():
    from matrix_link import ANGSTROM_TO_BOHR, gdv_redq2x_internal_coordinate_step

    coordinates = np.asarray([[0.0, 0.0, 0.0], [1.0, 0.2, 0.0]], dtype=float)

    def evaluate(coords):
        delta = coords[1] - coords[0]
        distance = float(np.linalg.norm(delta))
        unit = delta / distance
        row = np.zeros((1, 6), dtype=float)
        row[0, :3] = -unit
        row[0, 3:] = unit
        return np.asarray([distance]), row

    result = gdv_redq2x_internal_coordinate_step(
        coordinates,
        np.asarray([1.35]),
        evaluate,
        coordinate_unit_scales=np.asarray([ANGSTROM_TO_BOHR]),
    )

    assert result.converged
    assert result.values == pytest.approx([1.35], abs=1.0e-8)
    assert result.iterations >= 2


def test_gdv_redq2x_accepts_redundant_residual_after_cartesian_stall():
    from matrix_link import ANGSTROM_TO_BOHR, gdv_redq2x_internal_coordinate_step

    coordinates = np.zeros((1, 3), dtype=float)

    def evaluate(coords):
        value = float(coords[0, 0])
        return np.asarray([value, value]), np.asarray(
            [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=float
        )

    result = gdv_redq2x_internal_coordinate_step(
        coordinates,
        np.asarray([0.1, -0.1]),
        evaluate,
        coordinate_unit_scales=np.asarray(
            [ANGSTROM_TO_BOHR, ANGSTROM_TO_BOHR]
        ),
    )

    assert result.converged
    assert result.iterations == 1
    assert result.values == pytest.approx([0.0, 0.0], abs=1.0e-15)
    assert result.residual == pytest.approx([0.1, -0.1], abs=1.0e-15)


def test_gdv_redq2x_stops_after_capped_redundant_cartesian_stall():
    """RedQ2X exits on Cartesian convergence even when DQ was capped."""

    from matrix_link import ANGSTROM_TO_BOHR, gdv_redq2x_internal_coordinate_step

    coordinates = np.zeros((1, 3), dtype=float)

    def evaluate(coords):
        value = float(coords[0, 0])
        return np.asarray([value, value]), np.asarray(
            [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=float
        )

    result = gdv_redq2x_internal_coordinate_step(
        coordinates,
        np.asarray([0.3, -0.3]),
        evaluate,
        coordinate_unit_scales=np.asarray(
            [ANGSTROM_TO_BOHR, ANGSTROM_TO_BOHR]
        ),
    )

    assert result.converged
    assert result.iterations == 1
    assert result.values == pytest.approx([0.0, 0.0], abs=1.0e-15)
    assert result.residual == pytest.approx([0.3, -0.3], abs=1.0e-15)


def test_gdv_sleqs3_matches_the_source_iterative_linear_solve():
    from matrix_link.internal_coordinates import _gdv_sleqs3

    matrix = np.asarray([[1.0, 0.99], [0.99, 1.0]])
    right_hand_side = np.asarray([1.0, 2.0])
    inverse_guess = np.diag(1.0 / np.diag(matrix))

    solution, _refined_inverse, status = _gdv_sleqs3(
        matrix,
        right_hand_side,
        inverse_guess,
    )

    assert status == 0
    np.testing.assert_allclose(
        solution,
        np.linalg.solve(matrix, right_hand_side),
        rtol=1.0e-12,
        atol=1.0e-12,
    )


def test_gdv_mlpxx1_adds_the_source_translation_operator():
    from matrix_link.internal_coordinates import _gdv_mlpxx1_operator

    coordinates_bohr = np.asarray([[1.0, 2.0, 3.0]])
    b_matrix = np.zeros((1, 3))

    operator = _gdv_mlpxx1_operator(
        b_matrix,
        coordinates_bohr,
        np.arange(3),
    )

    np.testing.assert_allclose(operator, np.eye(3), atol=0.0)


def test_gdv_sonic_ts_convergence_uses_internal_force_components():
    from types import SimpleNamespace

    from matrix_link import OptimizerSettings
    from matrix_link.optimizer import _convergence_gradient

    internal_gradient = np.asarray([4.4864307059180994e-4, 2.0e-4])
    evaluation = SimpleNamespace(gradient_hartree_per_bohr=np.ones(6))
    service = SimpleNamespace(
        coordinate_model=SimpleNamespace(kind="sonic"),
    )

    result = _convergence_gradient(
        evaluation,
        internal_gradient,
        OptimizerSettings(stationary_point="transition_state"),
        service,
    )

    np.testing.assert_array_equal(result, internal_gradient)


def test_constrained_corrector_preserves_soft_null_space():
    from matrix_link import constrained_internal_coordinate_step

    coordinates = np.asarray([[0.4, 0.1, 0.0]], dtype=float)

    def evaluate(coords):
        x, y, _z = coords[0]
        return np.asarray([x, x + y]), np.asarray(
            [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0]], dtype=float
        )

    result = constrained_internal_coordinate_step(
        coordinates,
        np.asarray([0.4, 1.2]),
        evaluate,
        solve_indices=(1,),
        protected_indices=(0,),
    )

    assert result.converged
    assert result.values == pytest.approx([0.4, 1.2], abs=1.0e-9)
    assert result.coordinates_angstrom[0, 0] == pytest.approx(0.4, abs=1.0e-12)


def test_constrained_corrector_protects_delocalized_internal_combination():
    from matrix_link import constrained_internal_coordinate_step

    coordinates = np.asarray([[0.4, 0.1, 0.0]], dtype=float)

    def evaluate(coords):
        x, y, _z = coords[0]
        return np.asarray([x, y]), np.asarray(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=float
        )

    # Raise y from 0.1 to 0.8 while protecting the delocalized coordinate x+y.
    result = constrained_internal_coordinate_step(
        coordinates,
        np.asarray([-0.3, 0.8]),
        evaluate,
        solve_indices=(1,),
        protected_combinations=np.asarray([[1.0, 1.0]]),
    )

    assert result.converged
    assert result.values == pytest.approx([-0.3, 0.8], abs=1.0e-9)
    assert sum(result.values) == pytest.approx(0.5, abs=1.0e-10)


def test_hybrid_backtransform_uses_finite_rotation_for_large_acyclic_torsion():
    from matrix_link import hybrid_internal_coordinate_step
    from matrix_smith import (
        FrozenGIC,
        GICDefinition,
        GICPrimitive,
        build_gic_b_matrix,
        evaluate_gic_values,
    )

    coordinates = np.asarray(
        [
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [1.5, 0.8, 0.8],
        ],
        dtype=float,
    )
    primitive_specs = (
        ("R12", "STRETCH", "R", (1, 2)),
        ("R23", "STRETCH", "R", (2, 3)),
        ("R34", "STRETCH", "R", (3, 4)),
        ("A123", "BEND", "A", (1, 2, 3)),
        ("A234", "BEND", "A", (2, 3, 4)),
        ("D1234", "TORSION", "D", (1, 2, 3, 4)),
    )
    primitives = tuple(
        GICPrimitive(
            identifier=identifier,
            name=identifier,
            family=family,
            function=function,
            atoms=atoms,
        )
        for identifier, family, function, atoms in primitive_specs
    )
    gics = tuple(
        FrozenGIC(
            identifier=f"G{index + 1}",
            name=primitive.name,
            family=primitive.family,
            irrep="A",
            primitive_id=primitive.identifier,
            gaussian_expression="NONE",
        )
        for index, primitive in enumerate(primitives)
    )
    definition = GICDefinition(
        backend="test",
        point_group="C1",
        symmetrize=False,
        target_rank=len(gics),
        rank=len(gics),
        candidate_count=len(gics),
        reference_coordinates_angstrom=tuple(tuple(row) for row in coordinates),
        primitives=primitives,
        gics=gics,
    )

    def evaluate(coords):
        values = evaluate_gic_values(definition, coordinates_angstrom=coords)
        rows = np.asarray(build_gic_b_matrix(definition, coordinates_angstrom=coords).rows)
        return values, rows

    reference_values, _ = evaluate(coordinates)
    target = reference_values.copy()
    target[-1] += 2.4
    result = hybrid_internal_coordinate_step(definition, coordinates, target, evaluate)

    assert result.converged
    assert result.finite_torsion_indices == (5,)
    assert result.continuation_indices == ()
    assert result.substeps == 1
    assert result.values == pytest.approx(target, abs=2.0e-8)
    # The exact relative rotation is split between both graph components to
    # minimize Cartesian displacement; the two atoms on the rotation axis do
    # not move, while both terminal sides share the torsional change.
    assert result.coordinates_angstrom[1:3] == pytest.approx(
        coordinates[1:3], abs=1.0e-10
    )
    assert np.linalg.norm(result.coordinates_angstrom[0] - coordinates[0]) > 0.1
    assert np.linalg.norm(result.coordinates_angstrom[3] - coordinates[3]) > 0.1


def test_direct_rigid_acyclic_torsion_step_uses_values_only():
    from matrix_link import direct_acyclic_torsion_step
    from matrix_smith import FrozenGIC, GICDefinition, GICPrimitive, evaluate_gic_values

    coordinates = np.asarray(
        [
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [1.5, 0.8, 0.8],
        ],
        dtype=float,
    )
    primitive_specs = (
        ("R12", "STRETCH", "R", (1, 2)),
        ("R23", "STRETCH", "R", (2, 3)),
        ("R34", "STRETCH", "R", (3, 4)),
        ("A123", "BEND", "A", (1, 2, 3)),
        ("A234", "BEND", "A", (2, 3, 4)),
        ("D1234", "TORSION", "D", (1, 2, 3, 4)),
    )
    primitives = tuple(
        GICPrimitive(
            identifier=identifier,
            name=identifier,
            family=family,
            function=function,
            atoms=atoms,
        )
        for identifier, family, function, atoms in primitive_specs
    )
    gics = tuple(
        FrozenGIC(
            identifier=f"G{index + 1}",
            name=primitive.name,
            family=primitive.family,
            irrep="A",
            primitive_id=primitive.identifier,
            gaussian_expression="NONE",
        )
        for index, primitive in enumerate(primitives)
    )
    definition = GICDefinition(
        backend="test",
        point_group="C1",
        symmetrize=False,
        target_rank=len(gics),
        rank=len(gics),
        candidate_count=len(gics),
        reference_coordinates_angstrom=tuple(tuple(row) for row in coordinates),
        primitives=primitives,
        gics=gics,
    )
    value_evaluations = 0

    def evaluate_values(coords):
        nonlocal value_evaluations
        value_evaluations += 1
        return evaluate_gic_values(definition, coordinates_angstrom=coords)

    target = evaluate_values(coordinates)
    target[-1] += 2.4
    reference_distances = np.linalg.norm(
        coordinates[:, None, :] - coordinates[None, :, :], axis=2
    )
    result = direct_acyclic_torsion_step(
        definition,
        coordinates,
        target,
        evaluate_values,
    )

    assert result is not None
    assert result.method == "DIRECT_RIGID_ACYCLIC_TORSION"
    assert result.torsion_indices == (5,)
    assert result.values == pytest.approx(target, abs=2.0e-8)
    assert value_evaluations <= 9
    realized_distances = np.linalg.norm(
        result.coordinates_angstrom[:, None, :]
        - result.coordinates_angstrom[None, :, :],
        axis=2,
    )
    for left, right in ((0, 1), (1, 2), (2, 3)):
        assert realized_distances[left, right] == pytest.approx(
            reference_distances[left, right], abs=1.0e-12
        )
    alternate = direct_acyclic_torsion_step(
        definition,
        coordinates,
        target,
        evaluate_values,
        fixed_atom_indices=(3,),
    )
    assert alternate is not None
    assert alternate.values == pytest.approx(target, abs=2.0e-8)
    np.testing.assert_allclose(
        alternate.coordinates_angstrom[3],
        coordinates[3],
        atol=0.0,
    )


def test_direct_rigid_multiple_torsions_need_only_initial_and_final_values():
    from matrix_link import direct_acyclic_torsion_step
    from matrix_smith import (
        FrozenGIC,
        GICDefinition,
        GICPrimitive,
        evaluate_gic_values,
    )

    coordinates = np.asarray(
        [
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [2.0, 1.0, 0.7],
            [3.3, 1.2, 1.1],
        ]
    )
    bonds = tuple(
        GICPrimitive(
            identifier=f"R{left}{right}",
            name=f"R{left}{right}",
            family="STRETCH",
            function="R",
            atoms=(left, right),
        )
        for left, right in ((1, 2), (2, 3), (3, 4), (4, 5))
    )
    torsion_primitives = tuple(
        GICPrimitive(
            identifier=identifier,
            name=identifier,
            family="TORSION",
            function="D",
            atoms=atoms,
        )
        for identifier, atoms in (
            ("D1234", (1, 2, 3, 4)),
            ("D2345", (2, 3, 4, 5)),
        )
    )
    gics = tuple(
        FrozenGIC(
            identifier=f"GIC{index + 1}",
            name=primitive.name,
            family=primitive.family,
            irrep="A",
            primitive_id=primitive.identifier,
            gaussian_expression="NONE",
        )
        for index, primitive in enumerate(torsion_primitives)
    )
    definition = GICDefinition(
        backend="test",
        point_group="C1",
        symmetrize=False,
        target_rank=2,
        rank=2,
        candidate_count=2,
        reference_coordinates_angstrom=tuple(tuple(row) for row in coordinates),
        primitives=(*bonds, *torsion_primitives),
        gics=gics,
    )
    evaluations = 0

    def values(coords):
        nonlocal evaluations
        evaluations += 1
        return evaluate_gic_values(definition, coordinates_angstrom=coords)

    initial = values(coordinates)
    target = initial + np.asarray([1.1, -0.9])
    evaluations = 0
    result = direct_acyclic_torsion_step(
        definition,
        coordinates,
        target,
        values,
    )

    assert result is not None
    assert result.values == pytest.approx(target, abs=2.0e-9)
    assert evaluations == 2


def test_hybrid_backtransform_routes_ring_torsion_through_continuation():
    from matrix_link import hybrid_internal_coordinate_step
    from matrix_smith import (
        FrozenGIC,
        GICDefinition,
        GICPrimitive,
        build_gic_b_matrix,
        evaluate_gic_values,
    )

    coordinates = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.4, 0.0, 0.0],
            [1.4, 1.4, 0.0],
            [0.0, 1.4, 0.15],
        ],
        dtype=float,
    )
    specs = (
        ("R12", "STRETCH", "R", (1, 2)),
        ("R23", "STRETCH", "R", (2, 3)),
        ("R34", "STRETCH", "R", (3, 4)),
        ("R41", "STRETCH", "R", (4, 1)),
        ("A123", "BEND", "A", (1, 2, 3)),
        ("D1234", "RING_PUCKERING", "D", (1, 2, 3, 4)),
    )
    primitives = tuple(
        GICPrimitive(
            identifier=identifier,
            name=identifier,
            family=family,
            function=function,
            atoms=atoms,
        )
        for identifier, family, function, atoms in specs
    )
    gics = tuple(
        FrozenGIC(
            identifier=f"G{index + 1}",
            name=primitive.name,
            family=primitive.family,
            irrep="A",
            primitive_id=primitive.identifier,
            gaussian_expression="NONE",
        )
        for index, primitive in enumerate(primitives)
    )
    definition = GICDefinition(
        backend="test",
        point_group="C1",
        symmetrize=False,
        target_rank=6,
        rank=6,
        candidate_count=6,
        reference_coordinates_angstrom=tuple(tuple(row) for row in coordinates),
        primitives=primitives,
        gics=gics,
    )

    def evaluate(coords):
        values = evaluate_gic_values(definition, coordinates_angstrom=coords)
        rows = np.asarray(build_gic_b_matrix(definition, coordinates_angstrom=coords).rows)
        return values, rows

    reference, _ = evaluate(coordinates)
    target = reference.copy()
    target[-1] += 0.60
    result = hybrid_internal_coordinate_step(definition, coordinates, target, evaluate)

    assert result.converged
    assert result.finite_torsion_indices == ()
    assert result.continuation_indices == (5,)
    assert result.substeps == 6
    assert result.values == pytest.approx(target, abs=2.0e-8)


def test_hybrid_backtransform_moves_only_native_ring_phase_with_local_predictor():
    from matrix_link import hybrid_internal_coordinate_step, ring_phase_only_targets
    from matrix_smith import FrozenGIC, GICDefinition, GICPrimitive

    coordinates = np.zeros((5, 3), dtype=float)
    coordinates[0, 0] = 0.10
    primitives = (
        GICPrimitive(
            "RP1", "RPck0001", "RING_PUCKER_COMPONENT", "RPCK", (1, 2, 3, 4, 5)
        ),
        GICPrimitive(
            "RP2", "RPck0002", "RING_PUCKER_COMPONENT", "RPCK", (1, 2, 3, 4, 5)
        ),
    )
    gics = tuple(
        FrozenGIC(
            identifier=f"G{index + 1}",
            name=primitive.name,
            family=primitive.family,
            irrep="A",
            primitive_id=primitive.identifier,
            gaussian_expression="NONE",
        )
        for index, primitive in enumerate(primitives)
    )
    definition = GICDefinition(
        backend="test",
        point_group="C1",
        symmetrize=False,
        target_rank=2,
        rank=2,
        candidate_count=2,
        reference_coordinates_angstrom=tuple(tuple(row) for row in coordinates),
        primitives=primitives,
        gics=gics,
    )

    def evaluate(coords):
        values = np.asarray([coords[0, 0], coords[1, 1]])
        rows = np.zeros((2, coords.size), dtype=float)
        rows[0, 0] = 1.0
        rows[1, 4] = 1.0
        return values, rows

    requested = np.asarray([0.0, 0.30])
    phase_target = ring_phase_only_targets(
        definition, evaluate(coordinates)[0], requested
    )
    assert phase_target == pytest.approx([0.0, 0.10], abs=1.0e-12)

    result = hybrid_internal_coordinate_step(
        definition, coordinates, requested, evaluate
    )

    assert result.converged
    assert result.finite_ring_phase_indices == (0, 1)
    assert result.continuation_indices == ()
    assert result.substeps == 1
    assert result.values == pytest.approx([0.0, 0.10], abs=1.0e-9)
    assert np.hypot(*result.values) == pytest.approx(0.10, abs=1.0e-9)

    prescribed = hybrid_internal_coordinate_step(
        definition, coordinates, requested, evaluate, ring_phase_only=False
    )
    assert prescribed.converged
    assert prescribed.finite_ring_phase_indices == ()
    assert prescribed.values == pytest.approx(requested, abs=1.0e-9)
    assert np.hypot(*prescribed.values) == pytest.approx(0.30, abs=1.0e-9)


def test_direct_rigid_ring_puckering_uses_local_rows_and_value_only_trials():
    from matrix_link import (
        direct_rigid_soft_step,
        ring_puckering_block_specs,
    )
    from matrix_smith import FrozenGIC, GICDefinition, GICPrimitive

    coordinates = np.zeros((5, 3), dtype=float)
    coordinates[0, 0] = 0.10
    primitives = (
        GICPrimitive(
            "RP1", "RPck0001", "RING_PUCKER_COMPONENT", "RPCK", (1, 2, 3, 4, 5)
        ),
        GICPrimitive(
            "RP2", "RPck0002", "RING_PUCKER_COMPONENT", "RPCK", (1, 2, 3, 4, 5)
        ),
    )
    gics = tuple(
        FrozenGIC(
            identifier=f"G{index + 1}",
            name=primitive.name,
            family=primitive.family,
            irrep="A",
            primitive_id=primitive.identifier,
            gaussian_expression="NONE",
        )
        for index, primitive in enumerate(primitives)
    )
    definition = GICDefinition(
        backend="test",
        point_group="C1",
        symmetrize=False,
        target_rank=2,
        rank=2,
        candidate_count=2,
        reference_coordinates_angstrom=tuple(tuple(row) for row in coordinates),
        primitives=primitives,
        gics=gics,
    )
    full_value_calls = 0
    local_row_calls = 0
    local_value_calls = 0

    def values(coords):
        return np.asarray([coords[0, 0], coords[1, 1]])

    def evaluate_values(coords):
        nonlocal full_value_calls
        full_value_calls += 1
        return values(coords)

    def evaluate_subset(coords, indices):
        nonlocal local_row_calls
        local_row_calls += 1
        rows = np.zeros((2, coords.size), dtype=float)
        rows[0, 0] = 1.0
        rows[1, 4] = 1.0
        selected = np.asarray(indices, dtype=int)
        return values(coords)[selected], rows[selected]

    def evaluate_values_subset(coords, indices):
        nonlocal local_value_calls
        local_value_calls += 1
        return values(coords)[np.asarray(indices, dtype=int)]

    result = direct_rigid_soft_step(
        definition,
        coordinates,
        np.asarray([0.0, 0.30]),
        evaluate_values,
        evaluate_subset=evaluate_subset,
        evaluate_values_subset=evaluate_values_subset,
        ring_blocks=ring_puckering_block_specs(definition),
        current_values=values(coordinates),
    )

    assert result is not None
    assert result.method == "DIRECT_RIGID_RING_PUCKERING"
    assert result.ring_indices == (0, 1)
    assert result.values == pytest.approx([0.0, 0.10], abs=1.0e-9)
    assert 1 <= local_row_calls <= 6
    assert local_value_calls >= 1
    assert full_value_calls == 1  # final certification only


def test_shared_projector_secant_update_satisfies_accepted_secant():
    from matrix_link import secant_projector_update

    projector = np.eye(2)
    previous_q = np.zeros(2)
    current_q = np.asarray([0.1, 0.0])
    previous_x = np.zeros((1, 2))
    current_x = np.asarray([[0.12, 0.0]])

    result = secant_projector_update(
        projector, previous_q, previous_x, current_q, current_x
    )

    assert result.accepted
    assert result.cartesian_from_q is not None
    assert result.cartesian_from_q @ current_q == pytest.approx(current_x.reshape(-1))


def test_transport_internal_hessian_changes_tangent_basis():
    from matrix_link import transport_internal_hessian

    hessian = np.diag([2.0, 3.0])
    old_b = np.eye(2)
    new_cartesian_from_q = np.asarray([[0.0, 1.0], [1.0, 0.0]])

    transported = transport_internal_hessian(hessian, old_b, new_cartesian_from_q)

    assert transported == pytest.approx(np.diag([3.0, 2.0]))


def test_periodic_primitive_value_is_continuous_across_branch():
    from matrix_smith.evaluation import _continuous_primitive_value
    from matrix_smith.models import GICPrimitive

    primitive = GICPrimitive(
        identifier="P001",
        name="torsion",
        family="TORSION",
        function="D",
        atoms=(1, 2, 3, 4),
    )
    reference = np.deg2rad(179.0)
    value = np.deg2rad(-179.0)

    continuous = _continuous_primitive_value(primitive, value, reference)

    assert continuous == pytest.approx(np.deg2rad(181.0))
