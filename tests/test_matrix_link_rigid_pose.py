from __future__ import annotations

from dataclasses import replace
from io import StringIO
import json

import numpy as np
import pytest

from matrix_link import (
    DockingContact,
    endpoint_path_block_constraint_matrix,
    endpoint_path_constraint_orthogonal_basis,
    fit_rigid_docking_contacts,
    realize_rigid_pose_endpoint_path,
    realize_sonic_endpoint_block_progress_from_seed,
    realize_sonic_endpoint_scalar_progress_from_seed,
    two_contact_closure_directions,
)

from matrix_link.pose_service import serve_pose_requests
from matrix_link.internal_coordinates import cartesian_from_internal_jacobian
from matrix_link.rigid_pose import RigidComplexModel
from matrix_link import (
    GeometryEvaluationService,
    OptimizerCoordinateModel,
    OptimizerSettings,
)
from matrix_smith import (
    FrozenGIC,
    GICDefinition,
    GICPrimitive,
    build_gic_b_matrix,
    build_sparse_gic_b_matrix,
    evaluate_gic_subset,
    evaluate_gic_values,
    evaluate_gic_values_subset,
)


def test_internal_jacobian_row_scaling_preserves_wilson_directions():
    b_matrix = np.diag([2.0e8, 2.0, 0.5])
    cartesian_from_q = cartesian_from_internal_jacobian(b_matrix, rcond=1.0e-8)

    assert np.linalg.matrix_rank(cartesian_from_q, tol=1.0e-15) == 3
    assert b_matrix @ cartesian_from_q == pytest.approx(np.eye(3), abs=1.0e-10)


def test_scalar_sonic_progress_corrects_only_the_reaction_constraint():
    start = np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=float)
    end = np.asarray([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=float)
    primitive = GICPrimitive(
        identifier="P001",
        name="Str0001",
        family="STRETCH",
        function="R",
        atoms=(1, 2),
    )
    definition = GICDefinition(
        backend="test",
        point_group="C1",
        symmetrize=False,
        target_rank=1,
        rank=1,
        candidate_count=1,
        reference_coordinates_angstrom=tuple(tuple(row) for row in start),
        primitives=(primitive,),
        gics=(
            FrozenGIC(
                identifier="GIC001",
                name="Str0001",
                family="STRETCH",
                irrep="A",
                primitive_id="P001",
                gaussian_expression="R(1,2)",
                coefficients=(("P001", 1.0),),
            ),
        ),
    )

    realized = realize_sonic_endpoint_scalar_progress_from_seed(
        definition,
        ("H", "H"),
        start,
        end,
        np.asarray([[0.2, 0.3, 0.0], [1.6, 0.3, 0.0]], dtype=float),
        0.5,
    )

    values = evaluate_gic_values(
        definition,
        coordinates_angstrom=realized.coordinates_angstrom,
    )
    assert values[0] == pytest.approx(1.5, abs=1.0e-8)
    assert realized.residual_norm <= 1.0e-8


def test_block_sonic_progress_preserves_common_and_reactive_blocks():
    start = np.asarray(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=float,
    )
    end = np.asarray(
        [[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [0.0, 2.0, 0.0]],
        dtype=float,
    )
    primitives = tuple(
        GICPrimitive(
            identifier=f"P{index + 1:03d}",
            name=f"Str{index + 1:04d}",
            family="STRETCH",
            function="R",
            atoms=(1, index + 2),
        )
        for index in range(2)
    )
    definition = GICDefinition(
        backend="test",
        point_group="C1",
        symmetrize=False,
        target_rank=2,
        rank=2,
        candidate_count=2,
        reference_coordinates_angstrom=tuple(tuple(row) for row in start),
        primitives=primitives,
        gics=tuple(
            FrozenGIC(
                identifier=f"GIC{index + 1:03d}",
                name=primitive.name,
                family="STRETCH",
                irrep="A",
                primitive_id=primitive.identifier,
                gaussian_expression=primitive.gaussian_expression(),
                coefficients=((primitive.identifier, 1.0),),
            )
            for index, primitive in enumerate(primitives)
        ),
    )
    seed = np.asarray(
        [[0.2, 0.1, 0.0], [1.7, 0.1, 0.0], [0.2, 1.4, 0.0]],
        dtype=float,
    )
    realized = realize_sonic_endpoint_block_progress_from_seed(
        definition,
        ("H", "H", "H"),
        start,
        end,
        seed,
        0.5,
        common_coordinate_count=1,
    )
    values = evaluate_gic_values(
        definition,
        coordinates_angstrom=realized.coordinates_angstrom,
    )
    assert values == pytest.approx((1.1, 1.5), abs=1.0e-8)
    constraints = endpoint_path_block_constraint_matrix(
        definition,
        evaluate_gic_values(definition, coordinates_angstrom=start),
        evaluate_gic_values(definition, coordinates_angstrom=end),
        1,
    )
    assert constraints == pytest.approx(np.eye(2), abs=1.0e-12)
    with pytest.raises(ValueError, match="leave a complement"):
        endpoint_path_constraint_orthogonal_basis(constraints)


def _water_dimer_pose_definition() -> GICDefinition:
    coordinates = (
        (0.00, 0.00, 0.00),
        (0.96, 0.00, 0.00),
        (-0.24, 0.93, 0.00),
        (0.15, -0.10, 3.20),
        (1.11, -0.10, 3.20),
        (-0.09, 0.83, 3.20),
    )
    primitives = tuple(
        GICPrimitive(
            identifier=f"P{index + 1:03d}",
            name=f"{'FTrn' if index < 3 else 'FRot'}{index % 3 + 1:04d}",
            family=("FRAG_TRANSLATION" if index < 3 else "FRAG_ORIENTATION"),
            function="FTRANS" if index < 3 else "FROT",
            atoms=(4, 5, 6),
            mode=index % 3,
            ref_atoms=(1, 2, 3),
            refs=("F002", "F001"),
            frame_atoms=(6, 4),
            ref_frame_atoms=(3, 1),
        )
        for index in range(6)
    )
    gics = tuple(
        FrozenGIC(
            identifier=f"GIC{index + 1:03d}",
            name=primitive.name,
            family=primitive.family,
            irrep="UNASSIGNED",
            primitive_id=primitive.identifier,
            gaussian_expression=primitive.gaussian_expression(),
            coefficients=((primitive.identifier, 1.0),),
        )
        for index, primitive in enumerate(primitives)
    )
    return GICDefinition(
        backend="oracle-native-primitive.v1",
        point_group="C1",
        symmetrize=False,
        target_rank=6,
        rank=6,
        candidate_count=6,
        reference_coordinates_angstrom=coordinates,
        primitives=primitives,
        gics=gics,
    )


def _two_partner_pose_definition() -> GICDefinition:
    base = _water_dimer_pose_definition()
    extra_coordinates = (
        (4.15, -0.10, 2.80),
        (5.11, -0.10, 2.80),
        (3.91, 0.83, 2.80),
    )
    extra_primitives = tuple(
        GICPrimitive(
            identifier=f"P{index + 7:03d}",
            name=f"{'FTrn' if index < 3 else 'FRot'}{index % 3 + 4:04d}",
            family=("FRAG_TRANSLATION" if index < 3 else "FRAG_ORIENTATION"),
            function="FTRANS" if index < 3 else "FROT",
            atoms=(7, 8, 9),
            mode=index % 3,
            ref_atoms=(1, 2, 3),
            refs=("F003", "F001"),
            frame_atoms=(9, 7),
            ref_frame_atoms=(3, 1),
        )
        for index in range(6)
    )
    extra_gics = tuple(
        FrozenGIC(
            identifier=f"GIC{index + 7:03d}",
            name=primitive.name,
            family=primitive.family,
            irrep="UNASSIGNED",
            primitive_id=primitive.identifier,
            gaussian_expression=primitive.gaussian_expression(),
            coefficients=((primitive.identifier, 1.0),),
        )
        for index, primitive in enumerate(extra_primitives)
    )
    return replace(
        base,
        target_rank=12,
        rank=12,
        candidate_count=12,
        reference_coordinates_angstrom=(
            *base.reference_coordinates_angstrom,
            *extra_coordinates,
        ),
        primitives=(*base.primitives, *extra_primitives),
        gics=(*base.gics, *extra_gics),
    )


def _torsion_and_partner_pose_definition() -> GICDefinition:
    coordinates = (
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 0.0),
        (1.5, 0.0, 0.0),
        (1.5, 0.8, 0.8),
        (0.15, -0.10, 3.20),
        (1.11, -0.10, 3.20),
        (-0.09, 0.83, 3.20),
    )
    ordinary_specs = (
        ("R12", "STRETCH", "R", (1, 2)),
        ("R23", "STRETCH", "R", (2, 3)),
        ("R34", "STRETCH", "R", (3, 4)),
        ("A123", "BEND", "A", (1, 2, 3)),
        ("A234", "BEND", "A", (2, 3, 4)),
        ("D1234", "TORSION", "D", (1, 2, 3, 4)),
    )
    ordinary = tuple(
        GICPrimitive(
            identifier=identifier,
            name=identifier,
            family=family,
            function=function,
            atoms=atoms,
        )
        for identifier, family, function, atoms in ordinary_specs
    )
    fragment = tuple(
        GICPrimitive(
            identifier=f"FP{index + 1:03d}",
            name=f"{'FTrn' if index < 3 else 'FRot'}{index % 3 + 1:04d}",
            family=("FRAG_TRANSLATION" if index < 3 else "FRAG_ORIENTATION"),
            function="FTRANS" if index < 3 else "FROT",
            atoms=(5, 6, 7),
            mode=index % 3,
            ref_atoms=(1, 2, 3, 4),
            refs=("F002", "F001"),
            frame_atoms=(7, 5),
            ref_frame_atoms=(4, 2),
        )
        for index in range(6)
    )
    primitives = (*ordinary, *fragment)
    gics = tuple(
        FrozenGIC(
            identifier=f"GIC{index + 1:03d}",
            name=primitive.name,
            family=primitive.family,
            irrep="UNASSIGNED",
            primitive_id=primitive.identifier,
            gaussian_expression=primitive.gaussian_expression(),
            coefficients=((primitive.identifier, 1.0),),
        )
        for index, primitive in enumerate(primitives)
    )
    return GICDefinition(
        backend="oracle-native-primitive.v1",
        point_group="C1",
        symmetrize=False,
        target_rank=len(gics),
        rank=len(gics),
        candidate_count=len(gics),
        reference_coordinates_angstrom=coordinates,
        primitives=primitives,
        gics=gics,
    )


def test_rigid_pose_realizes_smith_fragment_coordinates_without_b_matrix():
    definition = _water_dimer_pose_definition()
    model = RigidComplexModel.from_definition(definition)
    reference = np.asarray(definition.reference_coordinates_angstrom)
    target = evaluate_gic_values(definition, coordinates_angstrom=reference)
    target[:3] += np.asarray([0.25, -0.15, 0.40])
    target[3:] += np.asarray([0.35, -0.20, 0.10])

    coordinates = model.realize_sonic(target)
    realized = evaluate_gic_values(definition, coordinates_angstrom=coordinates)
    population = np.repeat(target[None, :], 256, axis=0)
    population[:, 0] += np.linspace(-0.2, 0.2, len(population))
    serial_batch = model.realize_sonic_batch(population)
    batch = model.realize_sonic_batch(population, workers=2)

    assert realized == pytest.approx(target, abs=2.0e-12)
    assert coordinates[:3] == pytest.approx(reference[:3], abs=1.0e-14)
    assert batch == pytest.approx(serial_batch, abs=1.0e-14)


def test_rigid_pose_analytic_tangent_matches_direct_realization():
    definition = _water_dimer_pose_definition()
    model = RigidComplexModel.from_definition(definition)
    values = evaluate_gic_values(definition)
    values += np.asarray([0.11, -0.07, 0.18, 0.23, -0.17, 0.09])
    analytic = model.sonic_tangent(values)
    epsilon = 1.0e-6

    for index in model.coordinate_indices:
        plus = values.copy()
        minus = values.copy()
        plus[index] += epsilon
        minus[index] -= epsilon
        realized = (
            model.realize_sonic(plus) - model.realize_sonic(minus)
        ).reshape(-1) / (2.0 * epsilon)
        assert analytic[:, index] == pytest.approx(realized, abs=1.0e-8)


def test_rigid_pose_roundtrip_batch_and_local_mutation():
    definition = _water_dimer_pose_definition()
    model = RigidComplexModel.from_definition(definition)
    reference_poses = model.reference_poses()
    mutated = model.mutate_pose(
        reference_poses,
        0,
        translation_increment_angstrom=(0.1, 0.2, -0.1),
        rotation_increment_radian=(0.2, 0.1, -0.3),
    )
    coordinates = model.realize(mutated)
    extracted = model.extract_poses(coordinates)

    assert model.realize(extracted) == pytest.approx(coordinates, abs=2.0e-12)
    batch = model.realize_batch((reference_poses, mutated), workers=2)
    assert batch.shape == (2, 6, 3)
    assert batch[0] == pytest.approx(
        np.asarray(definition.reference_coordinates_angstrom), abs=1.0e-14
    )
    assert batch[1] == pytest.approx(coordinates, abs=1.0e-14)


def test_rigid_pose_endpoint_path_uses_shortest_quaternion_arc():
    definition = _water_dimer_pose_definition()
    model = RigidComplexModel.from_definition(definition)
    start = np.asarray(definition.reference_coordinates_angstrom)
    end_poses = model.mutate_pose(
        model.reference_poses(),
        0,
        translation_increment_angstrom=(0.4, -0.2, 0.1),
        rotation_increment_radian=(0.0, 0.0, 2.0 * np.pi / 3.0),
    )
    end = model.realize(end_poses)

    path = realize_rigid_pose_endpoint_path(definition, start, end, images=7)

    assert path.maximum_rotation_arc_radian == pytest.approx(2.0 * np.pi / 3.0)
    assert path.start_reproduction_rms_angstrom < 1.0e-12
    assert path.end_reproduction_rms_angstrom < 1.0e-12
    assert np.asarray(path.images[0].coordinates_angstrom) == pytest.approx(start, abs=1.0e-12)
    assert np.asarray(path.images[-1].coordinates_angstrom) == pytest.approx(end, abs=1.0e-12)
    central = np.asarray(path.central_image.coordinates_angstrom)
    np.testing.assert_allclose(
        np.linalg.norm(central[4] - central[3]),
        np.linalg.norm(start[4] - start[3]),
        atol=1.0e-12,
    )


def test_pose_jsonl_service_keeps_running_after_bad_request():
    definition = _water_dimer_pose_definition()
    model = RigidComplexModel.from_definition(definition)
    values = model.sonic_values_from_poses(model.reference_poses()).tolist()
    constrained_target = (np.asarray(values[:3]) + np.asarray([0.1, 0.0, 0.0])).tolist()
    requests = StringIO(
        "\n".join(
            (
                json.dumps({"id": "describe", "op": "describe"}),
                json.dumps({"id": "bad", "op": "unknown"}),
                json.dumps({"id": "geometry", "op": "realize_sonic", "values": values}),
                json.dumps(
                    {
                        "id": "constraints",
                        "op": "realize_constraints",
                        "coordinate_indices": [0, 1, 2],
                        "target_values": constrained_target,
                    }
                ),
                json.dumps(
                    {
                        "id": "constraint-batch",
                        "op": "realize_constraints_batch",
                        "coordinate_indices": [0, 1, 2],
                        "target_values": [constrained_target, values[:3]],
                    }
                ),
            )
        )
        + "\n"
    )
    responses = StringIO()

    serve_pose_requests(
        model,
        requests,
        responses,
        definition=definition,
        parallel_workers=2,
    )
    payloads = [json.loads(line) for line in responses.getvalue().splitlines()]

    assert payloads[0]["ok"] is True
    assert payloads[0]["fragment_count"] == 1
    assert payloads[0]["parallel_workers"] == 2
    assert payloads[1]["ok"] is False
    assert payloads[2]["ok"] is True
    assert np.asarray(payloads[2]["coordinates_angstrom"]).shape == (6, 3)
    assert payloads[3]["ok"] is True
    assert payloads[3]["converged"] is True
    assert payloads[4]["ok"] is True
    assert all(result["converged"] for result in payloads[4]["results"])


def test_pose_space_constraint_solver_uses_selected_smith_rows():
    definition = _water_dimer_pose_definition()
    model = RigidComplexModel.from_definition(definition)
    reference = np.asarray(definition.reference_coordinates_angstrom)
    values = evaluate_gic_values(definition, coordinates_angstrom=reference)
    target = values[:3] + np.asarray([0.3, -0.2, 0.1])

    result = model.realize_sonic_constraints(definition, (0, 1, 2), target)

    assert result.converged
    assert result.values == pytest.approx(target, abs=1.0e-10)
    assert result.coordinates_angstrom[:3] == pytest.approx(reference[:3], abs=1.0e-14)

    targets = np.vstack((target, values[:3]))
    serial = model.realize_sonic_constraints_batch(definition, (0, 1, 2), targets, workers=1)
    parallel = model.realize_sonic_constraints_batch(definition, (0, 1, 2), targets, workers=2)

    assert all(item.converged for item in parallel)
    for serial_item, parallel_item in zip(serial, parallel, strict=True):
        assert parallel_item.values == pytest.approx(serial_item.values, abs=1.0e-12)
        assert parallel_item.coordinates_angstrom == pytest.approx(
            serial_item.coordinates_angstrom, abs=1.0e-12
        )


def test_many_partner_mutation_updates_only_selected_fragment():
    definition = _two_partner_pose_definition()
    model = RigidComplexModel.from_definition(definition)
    reference = np.asarray(definition.reference_coordinates_angstrom)
    poses = model.mutate_pose(
        model.reference_poses(),
        1,
        translation_increment_angstrom=(0.2, -0.1, 0.3),
        rotation_increment_radian=(-0.1, 0.3, 0.2),
    )

    coordinates = model.realize(poses)

    assert len(model.blocks) == 2
    assert coordinates[:6] == pytest.approx(reference[:6], abs=1.0e-14)
    assert np.max(np.abs(coordinates[6:] - reference[6:])) > 0.1


def test_link_service_pose_fast_path_does_not_build_b_per_candidate(tmp_path, monkeypatch):
    definition = _water_dimer_pose_definition()
    xyz = tmp_path / "dimer.xyz"
    xyz.write_text(
        "6\nrigid water dimer\n"
        + "\n".join(
            f"{atom} {x:.12f} {y:.12f} {z:.12f}"
            for atom, (x, y, z) in zip(
                ("O", "H", "H", "O", "H", "H"),
                definition.reference_coordinates_angstrom,
                strict=True,
            )
        )
        + "\n",
        encoding="utf-8",
    )
    labels = tuple(gic.identifier for gic in definition.gics)
    coordinate_model = OptimizerCoordinateModel(
        kind="sonic",
        labels=labels,
        sonic_labels=labels,
        directions_angstrom=np.zeros((6, 18)),
        metric_diagonal=np.ones(6),
        sonic_definition=definition,
    )
    service = GeometryEvaluationService(
        xyzin_path=xyz,
        run_dir=tmp_path / "run",
        coordinate_model=coordinate_model,
        settings=OptimizerSettings(resume=False),
    )
    origin = np.zeros(6)
    service.initialize_coordinate_projector(origin, service.reference_coordinates)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("pose-only candidate must not construct a B matrix")

    monkeypatch.setattr("matrix_smith.build_gic_b_matrix", forbidden)
    monkeypatch.setattr("matrix_smith.build_sparse_gic_b_matrix", forbidden)
    displacement = origin.copy()
    displacement[3:] = (0.2, -0.1, 0.05)

    coordinates = service.coordinates_from_q(displacement)
    realized = evaluate_gic_values(definition, coordinates_angstrom=coordinates)

    assert realized == pytest.approx(service.sonic_reference_values() + displacement, abs=2.0e-12)
    assert service._last_backtransform_diagnostics["method"] == ("DIRECT_RIGID_FRAGMENT_POSE")


def test_link_service_combines_rigid_torsion_and_fragment_pose_without_b(
    tmp_path, monkeypatch
):
    definition = _torsion_and_partner_pose_definition()
    xyz = tmp_path / "torsion-water.xyz"
    xyz.write_text(
        "7\nrigid torsion plus water pose\n"
        + "\n".join(
            f"{atom} {x:.12f} {y:.12f} {z:.12f}"
            for atom, (x, y, z) in zip(
                ("C", "C", "C", "C", "O", "H", "H"),
                definition.reference_coordinates_angstrom,
                strict=True,
            )
        )
        + "\n",
        encoding="utf-8",
    )
    active = (5, 6, 7, 8, 9, 10, 11)
    labels = tuple(definition.gics[index].identifier for index in active)
    coordinate_model = OptimizerCoordinateModel(
        kind="sonic",
        labels=labels,
        sonic_labels=labels,
        directions_angstrom=np.zeros((len(active), 21)),
        metric_diagonal=np.ones(len(active)),
        sonic_definition=definition,
    )
    service = GeometryEvaluationService(
        xyzin_path=xyz,
        run_dir=tmp_path / "run-mixed",
        coordinate_model=coordinate_model,
        settings=OptimizerSettings(resume=False),
    )
    origin = np.zeros(len(active))
    service.initialize_coordinate_projector(origin, service.reference_coordinates)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("rigid-soft candidate must not construct a B matrix")

    monkeypatch.setattr("matrix_smith.build_gic_b_matrix", forbidden)
    monkeypatch.setattr("matrix_smith.build_sparse_gic_b_matrix", forbidden)
    displacement = np.asarray([1.1, 0.2, -0.1, 0.3, 0.25, -0.15, 0.1])
    coordinates = service.coordinates_from_q(displacement)
    realized = evaluate_gic_values(definition, coordinates_angstrom=coordinates)
    target = service._sonic_full_reference_values.copy()
    target[list(active)] = service.sonic_reference_values() + displacement

    assert realized == pytest.approx(target, abs=2.0e-9)
    assert service._last_backtransform_diagnostics["method"] == (
        "DIRECT_RIGID_SOFT_COORDINATES"
    )
    assert service._last_backtransform_diagnostics["finite_torsion_count"] == 1
    assert service._last_backtransform_diagnostics["finite_fragment_count"] == 6


def test_mixed_rigid_soft_jacobian_matches_random_finite_directions(tmp_path):
    """Freeze the mixed torsion/fragment derivative-backtransform contract."""

    definition = _torsion_and_partner_pose_definition()
    xyz = tmp_path / "mixed-derivative.xyz"
    xyz.write_text(
        "7\nmixed rigid-soft derivative audit\n"
        + "\n".join(
            f"{atom} {x:.12f} {y:.12f} {z:.12f}"
            for atom, (x, y, z) in zip(
                ("C", "C", "C", "C", "O", "H", "H"),
                definition.reference_coordinates_angstrom,
                strict=True,
            )
        )
        + "\n",
        encoding="utf-8",
    )
    active = (5, 6, 7, 8, 9, 10, 11)
    labels = tuple(definition.gics[index].identifier for index in active)
    service = GeometryEvaluationService(
        xyzin_path=xyz,
        run_dir=tmp_path / "mixed-derivative-run",
        coordinate_model=OptimizerCoordinateModel(
            kind="sonic",
            labels=labels,
            sonic_labels=labels,
            directions_angstrom=np.zeros((len(active), 21)),
            metric_diagonal=np.ones(len(active)),
            sonic_definition=definition,
        ),
        settings=OptimizerSettings(resume=False),
    )
    origin = np.zeros(len(active))
    service.initialize_coordinate_projector(origin, service.reference_coordinates)
    cartesian_from_q = service.coordinate_directions(
        service.reference_coordinates
    ).T
    generator = np.random.default_rng(20260816)
    epsilon = 1.0e-6
    for _sample in range(24):
        direction = generator.normal(size=len(active))
        direction /= np.linalg.norm(direction)
        finite = (
            service.coordinates_from_q(origin + epsilon * direction)
            - service.coordinates_from_q(origin - epsilon * direction)
        ).reshape(-1) / (2.0 * epsilon)
        analytic = cartesian_from_q @ direction
        assert analytic == pytest.approx(finite, abs=2.0e-8)


def test_link_service_vectorizes_rigid_pose_population(tmp_path):
    definition = _water_dimer_pose_definition()
    xyz = tmp_path / "batch-dimer.xyz"
    xyz.write_text(
        "6\nrigid water dimer\n"
        + "\n".join(
            f"{atom} {x:.12f} {y:.12f} {z:.12f}"
            for atom, (x, y, z) in zip(
                ("O", "H", "H", "O", "H", "H"),
                definition.reference_coordinates_angstrom,
                strict=True,
            )
        )
        + "\n",
        encoding="utf-8",
    )
    labels = tuple(gic.identifier for gic in definition.gics)
    service = GeometryEvaluationService(
        xyzin_path=xyz,
        run_dir=tmp_path / "run-batch",
        coordinate_model=OptimizerCoordinateModel(
            kind="sonic",
            labels=labels,
            sonic_labels=labels,
            directions_angstrom=np.zeros((6, 18)),
            metric_diagonal=np.ones(6),
            sonic_definition=definition,
        ),
        settings=OptimizerSettings(resume=False),
    )
    origin = np.zeros(6)
    service.initialize_coordinate_projector(origin, service.reference_coordinates)
    population = np.zeros((256, 6))
    population[:, 0] = np.linspace(-0.3, 0.3, len(population))
    population[:, 3] = np.linspace(-0.4, 0.4, len(population))

    batch = service.coordinates_from_q_batch(population)

    assert batch.shape == (256, 6, 3)
    for index in (0, 57, 255):
        assert batch[index] == pytest.approx(
            service.coordinates_from_q(population[index]), abs=2.0e-12
        )


def test_sparse_and_value_only_subset_match_legacy_dense_evaluation():
    definition = _water_dimer_pose_definition()
    coordinates = np.asarray(definition.reference_coordinates_angstrom)
    coordinates[3:] += np.asarray([0.1, -0.2, 0.3])
    indices = (0, 2, 3, 5)

    dense = np.asarray(build_gic_b_matrix(definition, coordinates_angstrom=coordinates).rows)
    sparse = build_sparse_gic_b_matrix(
        definition,
        coordinates_angstrom=coordinates,
        coordinate_indices=indices,
    )
    subset_values, subset_rows = evaluate_gic_subset(
        definition,
        indices,
        coordinates_angstrom=coordinates,
        parallel_workers=2,
    )
    value_only = evaluate_gic_values_subset(definition, indices, coordinates_angstrom=coordinates)

    assert sparse.to_dense() == pytest.approx(dense[list(indices), :], abs=1.0e-12)
    assert subset_rows == pytest.approx(dense[list(indices), :], abs=1.0e-12)
    assert value_only == pytest.approx(subset_values, abs=1.0e-12)
def test_multicontact_docking_fits_one_rigid_pose_without_geometry_change():
    water = np.asarray(
        [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]
    )
    before = np.linalg.norm(water[:, None, :] - water[None, :, :], axis=2)
    pose = fit_rigid_docking_contacts(
        water,
        (
            DockingContact(0, (2.0, 0.0, 0.0), fixed_accessibility=0.8),
            DockingContact(1, (2.0, 0.96, 0.0), moving_accessibility=0.9),
        ),
    )

    after = np.linalg.norm(
        pose.coordinates_angstrom[:, None, :]
        - pose.coordinates_angstrom[None, :, :],
        axis=2,
    )
    assert pose.contact_count == 2
    assert pose.guidance_score > 0.0
    assert np.allclose(before, after)


def test_two_contact_closure_directions_satisfy_both_rigid_distances():
    fixed_acceptor = np.asarray((0.0, 0.0, 0.0))
    first_target = np.asarray((2.5, 0.0, 0.0))
    directions = two_contact_closure_directions(
        fixed_acceptor,
        first_target,
        hydrogen_bond_length_angstrom=1.9,
        moving_site_separation_angstrom=0.96,
        azimuth_samples=12,
    )

    assert directions.shape == (12, 3)
    second_targets = fixed_acceptor + 1.9 * directions
    assert np.linalg.norm(directions, axis=1) == pytest.approx(1.0)
    assert np.linalg.norm(second_targets - first_target, axis=1) == pytest.approx(
        0.96
    )
    assert not len(
        two_contact_closure_directions(
            fixed_acceptor,
            (5.0, 0.0, 0.0),
            hydrogen_bond_length_angstrom=1.9,
            moving_site_separation_angstrom=0.96,
        )
    )
