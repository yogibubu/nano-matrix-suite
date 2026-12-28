from __future__ import annotations

import numpy as np

from matrix_chem.symmetry import MolecularSymmetry, SymmetryOperation
from matrix_link.internal_coordinates import (
    CertifiedSparseInverseOperator,
    nonlinear_sparse_internal_coordinate_step,
)
from matrix_link.optimizer import (
    GeometryEvaluationService,
    OptimizerSettings,
    coordinate_model_from_xyzin,
    coordinate_model_from_typed_onic,
)
from matrix_link.typed_onic import TypedOnicRuntime
from matrix_smith import (
    SparseBMatrix,
    SparseBRow,
    build_audited_composite_onic_definition,
    build_natural_internal_block,
    certify_sparse_b_direct_sum,
    evaluate_natural_internal_block,
)
from matrix_smith.models import FrozenGIC, GICDefinition, GICPrimitive
from matrix_smith.symmetrization import _select_ranked_primitives_with_diagnostics


def _large_chain_runtime(atom_count: int = 200) -> tuple[np.ndarray, TypedOnicRuntime]:
    atom = np.arange(atom_count, dtype=float)
    coordinates = np.column_stack(
        (1.3 * atom, 0.4 * np.sin(0.8 * atom), 0.4 * np.cos(0.8 * atom))
    )
    candidates = []
    for index in range(atom_count - 1):
        candidates.append(
            GICPrimitive(
                identifier=f"R{index}",
                name=f"R{index}",
                family="STRETCH",
                function="R",
                atoms=(index + 1, index + 2),
                provenance="ORACLE",
            )
        )
    for index in range(atom_count - 2):
        candidates.append(
            GICPrimitive(
                identifier=f"A{index}",
                name=f"A{index}",
                family="BEND",
                function="A",
                atoms=(index + 1, index + 2, index + 3),
                provenance="ORACLE",
            )
        )
    for index in range(atom_count - 3):
        candidates.append(
            GICPrimitive(
                identifier=f"D{index}",
                name=f"D{index}",
                family="TORSION",
                function="D",
                atoms=(index + 1, index + 2, index + 3, index + 4),
                provenance="ORACLE",
            )
        )
    target_rank = 3 * atom_count - 6
    selected, rank, diagnostics = _select_ranked_primitives_with_diagnostics(
        tuple(candidates),
        coordinates,
        target_rank=target_rank,
        rank_tolerance=1.0e-10,
        condition_ordinary=False,
    )
    assert diagnostics.rank_method == "SPARSE_GAUGE_MATCHING_SUPERLU_CERTIFIED"
    gics = tuple(
        FrozenGIC(
            identifier=f"G{index}",
            name=primitive.name,
            family=primitive.family,
            irrep="A",
            primitive_id=primitive.identifier,
            gaussian_expression=primitive.gaussian_expression(),
        )
        for index, primitive in enumerate(selected)
    )
    definition = GICDefinition(
        backend="matrix-smith-native.v1",
        point_group="C1",
        symmetrize=False,
        target_rank=rank,
        rank=rank,
        candidate_count=len(candidates),
        reference_coordinates_angstrom=tuple(map(tuple, coordinates)),
        primitives=selected,
        gics=gics,
    )
    block = build_natural_internal_block(
        definition,
        atom_indices_one_based=tuple(range(1, atom_count + 1)),
    )
    block_evaluation = evaluate_natural_internal_block(block, definition, coordinates)
    identity = SymmetryOperation(
        "E",
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        tuple(range(1, atom_count + 1)),
        0.0,
    )
    symmetry = MolecularSymmetry(
        "C1",
        (identity,),
        tuple((index,) for index in range(1, atom_count + 1)),
        0.0,
        0.0,
    )
    composite = build_audited_composite_onic_definition(
        tuple("C" for _ in range(atom_count)),
        coordinates,
        blocks=(block,),
        block_b_matrices=(block_evaluation.b_matrix,),
        symmetry=symmetry,
    )
    return coordinates, TypedOnicRuntime(composite, payloads={"MOL1": definition})


def test_large_onic_pipeline_is_sparse_from_smith_rank_gate_through_link_metric() -> None:
    coordinates, runtime = _large_chain_runtime()
    evaluation = runtime.evaluate(coordinates)
    certificate = evaluation.direct_sum_certificate
    operator = CertifiedSparseInverseOperator(
        evaluation.b_matrix,
        certificate,
        coordinates_angstrom=coordinates,
    )
    model = coordinate_model_from_typed_onic(runtime)
    vector = np.linspace(-1.0e-5, 1.0e-5, runtime.coordinate_count)

    cartesian = operator.matvec(vector)
    metric_vector = operator.metric_matvec(vector)
    cartesian_covector = np.linspace(-0.2, 0.3, coordinates.size)
    transpose = operator.rmatvec(cartesian_covector)

    assert model.directions_angstrom.shape == (runtime.coordinate_count, 0)
    assert certificate.component_count >= 3
    assert certificate.separator_row_count < runtime.coordinate_count // 10
    assert certificate.largest_row_block <= 3 * 64
    assert operator.solver_method == "SPARSE_RIGID_GAUGE_SUPERLU_MINIMUM_NORM"
    assert operator.stored_value_count < 110 * coordinates.shape[0]
    assert cartesian.shape == (coordinates.size,)
    assert metric_vector.shape == vector.shape
    assert np.all(np.isfinite(cartesian))
    assert np.all(np.isfinite(metric_vector))
    np.testing.assert_allclose(operator.b_matvec(cartesian), vector, atol=2.0e-10)
    np.testing.assert_allclose(
        np.dot(cartesian_covector, cartesian),
        np.dot(transpose, vector),
        atol=2.0e-10,
    )


def test_large_typed_onic_backtransform_uses_matrix_free_corrector() -> None:
    _coordinates, runtime = _large_chain_runtime()
    target = runtime.reference_values.copy()
    target[0] += 1.0e-4

    result = runtime.realize(
        target,
        matrix_free=True,
        tolerance=1.0e-8,
        max_iterations_per_substep=30,
    )

    assert result.converged
    assert float(np.linalg.norm(result.residual)) < 2.0e-8


def test_large_typed_onic_fails_closed_before_any_dense_map_or_metric(tmp_path) -> None:
    coordinates, runtime = _large_chain_runtime()
    model = coordinate_model_from_typed_onic(runtime)
    xyzin = tmp_path / "large-chain.xyzin"
    xyzin.write_text(
        f"{len(coordinates)}\nlarge typed ONIC matrix-free gate\n"
        + "".join(
            f"C {x:.16g} {y:.16g} {z:.16g}\n" for x, y, z in coordinates
        ),
        encoding="utf-8",
    )
    service = GeometryEvaluationService(
        xyzin_path=xyzin,
        run_dir=tmp_path / "run",
        coordinate_model=model,
        engine_command="unused",
        settings=OptimizerSettings(step_model="dense_rfo"),
    )

    assert service._matrix_free_typed_onic is True
    with np.testing.assert_raises_regex(RuntimeError, "no materialized Cartesian"):
        service.coordinate_directions(coordinates)
    with np.testing.assert_raises_regex(RuntimeError, "dense metric"):
        service.optimizer_metric(coordinates)

def test_large_legacy_sonic_is_end_to_end_matrix_free(tmp_path, monkeypatch) -> None:
    import matrix_smith
    import matrix_link.optimizer as optimizer_module

    coordinates, runtime = _large_chain_runtime()
    definition = runtime._payload_by_id["MOL1"]
    xyzin = tmp_path / "large-chain.xyzin"
    xyzin.write_text(
        f"{len(coordinates)}\nlarge legacy SONIC matrix-free gate\n"
        + "".join(
            f"C {x:.16g} {y:.16g} {z:.16g}\n" for x, y, z in coordinates
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        matrix_smith,
        "read_gic_definition_from_xyzin",
        lambda _path, **_kwargs: definition,
    )

    def forbidden_direction_construction(*_args, **_kwargs):
        raise AssertionError("large SONIC constructed a dense Cartesian map")

    monkeypatch.setattr(
        optimizer_module,
        "coordinate_directions_from_gics",
        forbidden_direction_construction,
    )
    for solver_name in ("pinv", "svd", "matrix_rank", "eigh", "eigvalsh"):
        original_solver = getattr(np.linalg, solver_name)

        def guarded_solver(*args, _solver=original_solver, _name=solver_name, **kwargs):
            matrix = np.asarray(args[0])
            if matrix.ndim == 2 and min(matrix.shape) > 6:
                raise AssertionError(f"large SONIC entered dense {_name}")
            return _solver(*args, **kwargs)

        monkeypatch.setattr(np.linalg, solver_name, guarded_solver)
    model = coordinate_model_from_xyzin(
        xyzin,
        kind="sonic",
        task_regime="MINIMUM",
        matrix_free=True,
    )
    service = GeometryEvaluationService(
        xyzin_path=xyzin,
        run_dir=tmp_path / "run",
        coordinate_model=model,
        engine_command="unused",
        settings=OptimizerSettings(step_model="dense_rfo"),
    )

    def forbidden_dense_materialization(_matrix):
        raise AssertionError("large SONIC materialized a sparse matrix")

    monkeypatch.setattr(SparseBMatrix, "to_dense", forbidden_dense_materialization)
    step = np.linspace(-1.0e-6, 1.0e-6, len(model.labels))
    cartesian = service.cartesian_step_from_optimizer(step, coordinates)
    metric_step = service.optimizer_metric_action(step, coordinates)
    realized = service.coordinates_from_q(step)
    status = service.coordinate_realization_status(coordinates, service.settings)

    assert model.directions_angstrom.shape == (len(model.labels), 0)
    assert service._matrix_free_sonic is True
    assert cartesian.shape == (coordinates.size,)
    assert metric_step.shape == step.shape
    assert realized.shape == coordinates.shape
    np.testing.assert_allclose(service.actual_q(realized), step, atol=2.0e-8)
    assert status.endswith(":sparse")
    with np.testing.assert_raises_regex(RuntimeError, "no materialized Cartesian"):
        service.coordinate_directions(coordinates)
    with np.testing.assert_raises_regex(RuntimeError, "dense metric"):
        service.optimizer_metric(coordinates)

    from matrix_link import PointEvaluationResult, QMScanBackend, optimize_geometry

    def stationary_backend(self, point, **_kwargs):
        return PointEvaluationResult(
            point_index=point.index,
            displacement=point.displacement,
            energy_hartree=0.0,
            gradient_hartree_per_bohr=np.zeros(point.coordinates_angstrom.size),
            backend_coordinates_angstrom=point.coordinates_angstrom,
            source="stationary matrix-free test surface",
            execution={"energy_evaluations": 1, "gradient_evaluations": 1},
        )

    monkeypatch.setattr(
        GeometryEvaluationService,
        "_evaluate_builtin_backend_with_state_following",
        stationary_backend,
    )
    monkeypatch.setattr(
        optimizer_module,
        "_sonic_family_diagonal_seed",
        lambda model, **_kwargs: (
            np.ones(len(model.labels)),
            {"schema": "test", "construction": "DIRECT_LOCAL_FAMILY_DIAGONAL"},
        ),
    )
    monkeypatch.setattr(
        optimizer_module,
        "_sonic_hessian_compliance_action",
        lambda model, **_kwargs: (
            lambda vector: np.asarray(vector, dtype=float),
            {"schema": "test", "dense_matrix_materialized": False},
        ),
    )
    # Keep the existing primitive-SH test reference. Conditioning of ORACLE's
    # newer model has its own controls and is not this routing/memory fixture.
    from matrix_smith.primitive_hessian import build_primitive_sh
    def retained_sh(path, *, coordinates_angstrom, pair_error_tolerance=None):
        return build_primitive_sh(path, coordinates_angstrom=coordinates_angstrom)
    monkeypatch.setattr("matrix_smith.sonic_hessian.build_sonic_hessian", retained_sh)
    result = optimize_geometry(
        xyzin,
        run_dir=tmp_path / "optimization",
        coordinate_model=model,
        backend=QMScanBackend(name="gaussian", route="#p hf/sto-3g force"),
        settings=OptimizerSettings(max_steps=1, step_model="dense_rfo"),
    )
    assert result.converged
    assert result.selected_step_model == "lbfgs"
    assert result.step_model_selection_reason == "matrix_free_sonic_sh_lbfgs"


def test_sparse_corrector_reuses_wilson_operator_between_adaptive_refreshes() -> None:
    evaluations = 0

    def evaluate(point: np.ndarray):
        nonlocal evaluations
        evaluations += 1
        x = float(np.asarray(point, dtype=float)[0, 0])
        matrix = SparseBMatrix(
            rows=(SparseBRow(size=3, entries=((0, 2.0 * x),)),),
            column_count=3,
            row_labels=("Q",),
        )
        return np.asarray((x * x,)), matrix, certify_sparse_b_direct_sum(matrix)

    def values(point: np.ndarray) -> np.ndarray:
        x = float(np.asarray(point, dtype=float)[0, 0])
        return np.asarray((x * x,))

    result = nonlinear_sparse_internal_coordinate_step(
        np.asarray(((1.0, 0.0, 0.0),)),
        np.asarray((2.25,)),
        evaluate,
        evaluate_values=values,
        tolerance=1.0e-10,
        max_iterations=40,
        maximum_operator_age=4,
        maximum_linearization_error=10.0,
    )

    assert result.converged
    assert evaluations < result.iterations
    np.testing.assert_allclose(result.coordinates_angstrom[0, 0], 1.5, atol=1.0e-9)


def test_sparse_corrector_reuses_known_initial_coordinate_values() -> None:
    matrix = SparseBMatrix(
        rows=(SparseBRow(size=3, entries=((0, 1.0),)),),
        column_count=3,
        row_labels=("Q",),
    )
    operator = CertifiedSparseInverseOperator(
        matrix,
        certify_sparse_b_direct_sum(matrix),
        fixed_cartesian_columns=(1, 2),
    )

    def unexpected_value_evaluation(_point: np.ndarray) -> np.ndarray:
        raise AssertionError("the known initial SONIC values must be reused")

    result = nonlinear_sparse_internal_coordinate_step(
        np.asarray(((1.0, 0.0, 0.0),)),
        np.asarray((1.0,)),
        lambda _point: (_ for _ in ()).throw(AssertionError("B must be reused")),
        evaluate_values=unexpected_value_evaluation,
        initial_operator=operator,
        initial_values=np.asarray((1.0,)),
    )

    assert result.converged
    assert result.iterations == 0
